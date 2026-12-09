"""Validate the published trajectory pipeline on real slippery FrozenLake episodes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

from datatrove.pipeline.filters import trajectory_ablation, trajectory_quality_filter
from datatrove.pipeline.filters.trajectory_ablation import compare_layer
from datatrove.pipeline.filters.trajectory_quality_filter import TrajectoryQualityFilter
from datatrove.pipeline.readers.jsonl import JsonlReader
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils import minhash


def slippery_env(*args, **kwargs):
    kwargs["is_slippery"] = True
    return gym.make(*args, **kwargs)


def read_documents(root, filename):
    return JsonlReader(str(root), glob_pattern=filename, add_file_path=False).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fork", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fork = args.fork.resolve()
    output = args.output.resolve()
    output.mkdir()
    sys.path.insert(0, str(fork / "benchmarks/trajectory_quality"))
    import generate
    import train_eval

    head = subprocess.check_output(["git", "-C", str(fork), "rev-parse", "HEAD"], text=True).strip()
    modules = (generate, train_eval, trajectory_quality_filter, trajectory_ablation, minhash)
    paths = [Path(module.__file__).resolve() for module in modules]
    paths.append(fork / "benchmarks/trajectory_quality/trajectory_policy.yaml")
    source_hashes = {}
    for source in paths:
        relative = source.relative_to(fork).as_posix()
        git_source = subprocess.check_output(["git", "-C", str(fork), "show", f"{head}:{relative}"])
        assert source.read_bytes().replace(b"\r\n", b"\n") == git_source, relative
        source_hashes[relative] = hashlib.sha256(git_source).hexdigest()
    assert gym.__version__ == "1.2.2"
    proxy = SimpleNamespace(make=slippery_env)
    generate.gym = proxy
    train_eval.gym = proxy
    maps = generate.map_records(train_count=24, test_count=40)
    lookup = {item["group_id"]: item for item in maps}
    assert len(lookup) == 64
    counts = Counter()
    with (output / "raw.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for item in maps:
            if item["split"] != "train":
                continue
            for behavior, repeats in [
                ("expert", 2),
                ("noops_then_expert", 4),
                ("invalid_then_expert", 3),
                ("epsilon_expert", 5),
                ("random", 5),
                ("hole_first", 2),
            ]:
                for repeat in range(repeats):
                    trace = generate.execute(item, behavior, repeat)
                    counts[trace["termination"]] += 1
                    counts["positive"] += trace["reward"] > 0
                    counts["environment_observations"] += trace["native_calls"]
                    counts["stochastic_transitions"] += sum(
                        step["observation"].get("prob", 1.0) < 1.0 for step in trace["steps"]
                    )
                    doc = {
                        "id": f"{item['group_id']}:{behavior}:{repeat}",
                        "text": "FrozenLake-v1 rollout",
                        "metadata": {"rollout_results": [trace], "split": "train"},
                    }
                    stream.write(json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n")
    assert counts["stochastic_transitions"] > 0
    policy = TrajectoryQualityFilter.from_yaml(fork / "benchmarks/trajectory_quality/trajectory_policy.yaml")
    paired = {
        layer: compare_layer(list(read_documents(output, "raw.jsonl")), policy, layer)
        for layer in policy.enabled_layers
    }
    arms = {"raw": ()}
    for size in range(1, len(policy.enabled_layers) + 1):
        layers = policy.enabled_layers[:size]
        name = "_".join(layers)
        arms[name] = layers
        config = dict(policy.policy, enabled_layers=layers)
        writer = JsonlWriter(str(output), output_filename=f"{name}.jsonl", compression=None)
        with writer:
            for document in TrajectoryQualityFilter(**config).run(read_documents(output, "raw.jsonl")):
                writer.write(document, 0)
    evaluation_seeds = list(range(20))
    evaluation = {}
    for name in arms:
        path = output / f"{name}.jsonl"
        rows, evidence = train_eval.load_dataset(path, lookup)
        assert evidence["jsonl_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        coefficients, fit = train_eval.fit(rows, lookup, gamma=0.99)
        assert np.isfinite(coefficients).all()
        maps_success = {}
        for item in maps:
            if item["split"] != "test":
                continue
            outcomes = [
                train_eval.play(item["desc"], "learned_greedy", coefficients, seed, 0.0, generate.MAX_STEPS)
                for seed in evaluation_seeds
            ]
            maps_success[item["group_id"]] = sum(outcome["success"] for outcome in outcomes)
        evaluation[name] = {
            "dataset": evidence,
            "fit": fit,
            "successes": sum(maps_success.values()),
            "per_map_successes": maps_success,
        }
    result = {
        "source_commit": head,
        "source_file_sha256": source_hashes,
        "gymnasium": gym.__version__,
        "environment_id": "FrozenLake-v1",
        "is_slippery": True,
        "numpy": np.__version__,
        "training": {**counts, "total_episodes": 504, "maps": 24},
        "held_out_maps": 40,
        "eval_seeds": evaluation_seeds,
        "episodes_per_arm": 800,
        "paired_screening": paired,
        "evaluated_arms": evaluation,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                name: {"retained": row["dataset"]["trajectories"], "successes": row["successes"]}
                for name, row in evaluation.items()
            }
        )
    )


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
