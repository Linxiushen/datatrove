"""Run real FrozenLake callbacks through DataTrove and train on the emitted JSONL."""

import argparse
import asyncio
import hashlib
import json
import platform
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import generate
import gymnasium
import numpy
import train_eval
from loguru import logger

from datatrove.data import Document
from datatrove.pipeline.filters.trajectory_ablation import compare_layer
from datatrove.pipeline.filters.trajectory_quality_filter import TrajectoryQualityFilter
from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner
from datatrove.pipeline.inference.servers.dummy_server import DummyHandler
from datatrove.pipeline.inference.types import GenerateFunction, InferenceError
from datatrove.pipeline.readers.jsonl import JsonlReader
from datatrove.pipeline.writers.jsonl import JsonlWriter


CHUNK_SIZE = 8
INTERRUPT_INDEX = 11
BEHAVIORS = (
    ("expert", 2),
    ("noops_then_expert", 4),
    ("invalid_then_expert", 3),
    ("epsilon_expert", 5),
    ("random", 5),
    ("hole_first", 2),
)
GAMMA = 0.95
ARMS = {
    "full": (),
    "hard": ("hard",),
    "hard_efficiency": ("hard", "efficiency"),
    "hard_efficiency_dedup": ("hard", "efficiency", "dedup"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def chunks(folder: Path) -> list[Path]:
    return sorted(folder.glob("*_chunk_*.jsonl"), key=lambda path: int(path.stem.split("_")[-1]))


def files(paths: list[Path], root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): sha(path) for path in paths}


def prompts(folder: Path, maps: list[dict]) -> list[str]:
    folder.mkdir()
    ids = []
    with (folder / "prompts.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for record in maps:
            if record["split"] != "train":
                continue
            for behavior, repeats in BEHAVIORS:
                for copy_index in range(repeats):
                    identifier = f"{record['group_id']}:{behavior}:{copy_index:02d}"
                    ids.append(identifier)
                    row = {
                        "id": identifier,
                        "text": f"Collect FrozenLake transitions on {'/'.join(record['desc'])}.",
                        "metadata": {
                            "group_id": record["group_id"],
                            "behavior": behavior,
                            "copy_index": copy_index,
                        },
                    }
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return ids


def read_docs(folder: Path) -> Iterator[Document]:
    reader = JsonlReader(str(folder), compression=None, add_file_path=False)
    for path in chunks(folder):
        yield from reader.read_file(path.name)


def run_collection(root: Path, maps: dict[str, dict], ids: list[str], inject_fault: bool) -> dict:
    root.mkdir()
    raw = root / "raw"
    checkpoints = root / "checkpoints"
    attempts = []
    completed = []
    posts = []
    original_post = DummyHandler.do_POST
    fault_id = ids[INTERRUPT_INDEX]
    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="dummy-model",
        model_max_context=2048,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
        rollouts_per_document=1,
    )

    def count_post(handler: DummyHandler) -> None:
        posts.append(handler.path)
        original_post(handler)

    def run_once(fail: bool = False) -> None:
        async def rollout(document: Document, request: GenerateFunction) -> dict:
            attempts.append(document.id)
            result = await request(
                {"messages": [{"role": "user", "content": f"{document.text} Episode {document.id}."}]}
            )
            assert result.finish_reason == "stop" and result.usage["completion_tokens"] == 100
            if fail and document.id == fault_id:
                raise RuntimeError("injected interruption after the response was cached")
            metadata = document.metadata
            trajectory = generate.execute(maps[metadata["group_id"]], metadata["behavior"], metadata["copy_index"])
            completed.append(document.id)
            return trajectory

        runner = InferenceRunner(
            rollout_fn=rollout,
            config=config,
            output_writer=JsonlWriter(
                str(raw), output_filename="${rank}_chunk_${chunk_index}.jsonl", compression=None
            ),
            checkpoints_local_dir=str(checkpoints),
            records_per_chunk=CHUNK_SIZE,
        )
        reader = JsonlReader(str(root.parent / "input"), compression=None, add_file_path=False)
        asyncio.run(runner.run_async(reader.run(), rank=0))

    with patch.object(DummyHandler, "do_POST", count_post):
        first = {}
        if inject_fault:
            try:
                run_once(fail=True)
            except InferenceError as error:
                assert isinstance(error.__cause__, RuntimeError)
                assert str(error.__cause__) == "injected interruption after the response was cached"
            else:
                raise AssertionError("Expected controlled interruption")
            marker = checkpoints / "last_chunk" / "00000.txt"
            partial = checkpoints / "00000" / "chunk_00001.jsonl"
            assert marker.read_text(encoding="utf-8") == "0"
            partial_ids = [row["id"] for row in train_eval.read_jsonl(partial)]
            assert partial_ids == ids[CHUNK_SIZE:INTERRUPT_INDEX]
            assert completed == ids[:INTERRUPT_INDEX]
            assert len(posts) == INTERRUPT_INDEX + 1
            sealed = chunks(raw)[0]
            first = {
                "completed_rollouts": len(completed),
                "callback_attempts": len(attempts),
                "http_posts": len(posts),
                "last_completed_chunk": int(marker.read_text(encoding="utf-8")),
                "partial_chunk_ids": partial_ids,
                "fault_document_id": fault_id,
                "sealed_chunk_sha256": sha(sealed),
                "checkpoint_files_sha256": files(sorted(p for p in checkpoints.rglob("*") if p.is_file()), root),
            }
            sealed_digest = sha(sealed)
        first_attempts, first_posts = len(attempts), len(posts)
        run_once()
        assert completed == ids
        if inject_fault:
            assert attempts[first_attempts:] == ids[INTERRUPT_INDEX:]
            assert len(posts) - first_posts == len(ids) - INTERRUPT_INDEX - 1
            assert sha(sealed) == sealed_digest
        assert posts == ["/v1/chat/completions"] * len(ids)
        assert [row.id for row in read_docs(raw)] == ids
        marker = checkpoints / "last_chunk" / "00000.txt"
        raw_before = files(chunks(raw), root)
        marker_before = sha(marker)
        finished_counts = len(attempts), len(posts)
        if inject_fault:
            run_once()
            assert (len(attempts), len(posts)) == finished_counts
            assert files(chunks(raw), root) == raw_before and sha(marker) == marker_before
        return {
            "interruption": first or None,
            "successful_run_callback_attempts": finished_counts[0] - first_attempts,
            "successful_run_http_posts": finished_counts[1] - first_posts,
            "completed_rollouts": len(completed),
            "total_http_posts": len(posts),
            "last_completed_chunk": int(marker.read_text(encoding="utf-8")),
            "checkpoint_marker_sha256": marker_before,
            "raw_jsonl_sha256": raw_before,
            "completed_replay_unchanged": inject_fault,
        }


def screen_and_train(root: Path, maps: dict[str, dict]) -> tuple[dict, dict]:
    raw = root / "interrupted" / "raw"
    docs = list(read_docs(raw))
    raw_rollouts = {row.id: row.metadata["rollout_results"][0] for row in docs}
    dataset_dir = root / "datasets"
    dataset_dir.mkdir()
    evaluations = []
    results = {}
    yaml_policy = Path(__file__).with_name("trajectory_policy.yaml")
    complete_policy = TrajectoryQualityFilter.from_yaml(yaml_policy)
    for arm, layers in ARMS.items():
        train_dir = dataset_dir / arm
        excluded_dir = dataset_dir / (arm + "-excluded")
        data = read_docs(raw)
        if layers:
            filter_policy = {**complete_policy.policy, "enabled_layers": layers}
            filter_step = TrajectoryQualityFilter(
                **filter_policy, exclusion_writer=JsonlWriter(str(excluded_dir), compression=None)
            )
            data = filter_step.run(data)
        list(JsonlWriter(str(train_dir), compression=None).run(data))
        train_path = train_dir / "00000.jsonl"
        excluded_path = excluded_dir / "00000.jsonl"
        retained = train_eval.read_jsonl(train_path)
        retained_ids = {row["id"] for row in retained}
        excluded = train_eval.read_jsonl(excluded_path) if excluded_path.exists() else []
        excluded_ids = {row["id"] for row in excluded}
        assert retained_ids.isdisjoint(excluded_ids)
        assert retained_ids | excluded_ids == set(raw_rollouts)
        for row in retained + excluded:
            assert row["metadata"]["rollout_results"] == [raw_rollouts[row["id"]]]
        reasons = Counter()
        if layers:
            for row in retained:
                provenance = row["metadata"]["filter_provenance"]
                decisions = row["metadata"]["trajectory_quality"]["decisions"]
                assert provenance["policy"] == filter_step.policy
                assert len(decisions) == 1 and decisions[0]["source_index"] == 0 and decisions[0]["keep"]
                assert provenance["retained"] == decisions
            for row in excluded:
                (decision,) = row["metadata"]["trajectory_quality"]["decisions"]
                assert not decision["keep"] and decision["source_index"] == 0
                (reason,) = [decision[layer]["reason"] for layer in layers if decision[layer]["status"] == "dropped"]
                reasons[reason] += 1
        input_digest = sha(train_path)
        traces, dataset = train_eval.load_dataset(train_path, maps)
        assert dataset["jsonl_sha256"] == input_digest
        coefficients, model = train_eval.fit(traces, maps, GAMMA)
        assert model["train_examples"] == dataset["counts"]["native_calls"]
        write_json(train_dir / "coefficients.json", coefficients.tolist())
        outcomes = []
        for group, map_record in maps.items():
            if map_record["split"] != "test":
                continue
            for seed in range(train_eval.EVAL_SEEDS):
                result = train_eval.play(
                    map_record["desc"], "learned", coefficients, seed, train_eval.EPSILON, generate.MAX_STEPS
                )
                outcomes.append({"arm": arm, "group_id": group, "seed": seed, **result})
        evaluations.extend(outcomes)
        assert sha(train_path) == input_digest
        results[arm] = {
            "dataset": dataset,
            "train_jsonl": train_path.relative_to(root).as_posix(),
            "exclusion_jsonl": files([excluded_path], root) if excluded else {},
            "coefficients_sha256": sha(train_dir / "coefficients.json"),
            "excluded_trajectories": len(excluded),
            "reason_counts": dict(sorted(reasons.items())),
            "model": model,
            "evaluation": {
                "episodes": len(outcomes),
                "successes": sum(row["success"] for row in outcomes),
                "success_rate": sum(row["success"] for row in outcomes) / len(outcomes),
            },
        }
    comparisons = {layer: compare_layer(docs, complete_policy, layer) for layer in complete_policy.enabled_layers}
    for comparison in comparisons.values():
        assert (
            comparison["enabled"]["retained_trajectories"]
            == results["hard_efficiency_dedup"]["dataset"]["trajectories"]
        )
    write_json(root / "ablation.json", comparisons)
    with (root / "evaluation.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in evaluations:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return results, comparisons


def main(root: Path) -> None:
    root.mkdir()
    fixture = generate.map_records()
    maps = {row["group_id"]: row for row in fixture}
    assert len(maps) == len(fixture)
    ids = prompts(root / "input", fixture)
    write_json(root / "maps.json", fixture)
    interruption = run_collection(root / "interrupted", maps, ids, inject_fault=True)
    control = run_collection(root / "uninterrupted", maps, ids, inject_fault=False)
    interrupted_hashes = list(interruption["raw_jsonl_sha256"].values())
    uninterrupted_hashes = list(control["raw_jsonl_sha256"].values())
    assert interrupted_hashes == uninterrupted_hashes
    results, comparisons = screen_and_train(root, maps)
    repo_root = Path(__file__).resolve().parents[2]
    source_modules = (InferenceRunner, TrajectoryQualityFilter, compare_layer)
    sources = {}
    for item in source_modules:
        source_path = Path(sys.modules[item.__module__].__file__).resolve()
        sources[source_path.relative_to(repo_root).as_posix()] = sha(source_path)
    receipt = {
        "passed": True,
        "source": {"files_sha256": sources},
        "runtime": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "gymnasium": gymnasium.__version__,
        },
        "experiment": {
            "environment": "FrozenLake-v1",
            "slippery": False,
            "train_maps": sum(row["split"] == "train" for row in fixture),
            "test_maps": sum(row["split"] == "test" for row in fixture),
            "train_test_map_overlap": 0,
            "episodes": len(ids),
            "gamma": GAMMA,
            "evaluation_epsilon": train_eval.EPSILON,
            "action_policy": "Fixed FrozenLake exploration and scripted behaviors generate transitions. Local DummyServer exercises the transport and cache.",
            "learner": "CPU ridge regression on Monte Carlo returns with shared local state-action features",
        },
        "generation": {"interrupted": interruption, "uninterrupted": control, "raw_files_byte_identical": True},
        "results": results,
        "ablations": {
            layer: {arm: report[arm]["retained_trajectories"] for arm in ("enabled", "disabled")}
            for layer, report in comparisons.items()
        },
        "inputs_sha256": files([root / "maps.json", root / "input/prompts.jsonl"], root),
        "artifacts_sha256": files([root / "ablation.json", root / "evaluation.jsonl"], root),
        "scripts_sha256": {
            Path(module.__file__).name: sha(Path(module.__file__)) for module in (generate, train_eval)
        },
        "validator_sha256": sha(Path(__file__)),
        "policy_sha256": sha(Path(__file__).with_name("trajectory_policy.yaml")),
    }
    write_json(root / "receipt.json", receipt)
    assert json.loads((root / "receipt.json").read_text(encoding="utf-8")) == receipt
    logger.info("Validation complete. See receipt.json in the output directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    main(parser.parse_args().output)
