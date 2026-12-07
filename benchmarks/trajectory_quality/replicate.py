"""Run the already fitted FrozenLake policies on 40 newly generated held-out maps.

No training, feature choice, regularization, or policy selection happens here.
Maps are the first 40 unique solvable maps from Gymnasium seeds >=200000.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from generate import shortest_path
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
from train_eval import ARM_NAMES, EPSILON, EVAL_SEEDS, GAMMAS, HERE, play, replay_oracle, save_json, sha, summary


START_SEED = 200000
N_MAPS = 40


def new_maps() -> list[dict]:
    old = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))["maps"]
    used_ids = {record["group_id"] for record in old}
    records = []
    seed = START_SEED
    while len(records) < N_MAPS:
        desc = [str(row) for row in generate_random_map(size=4, p=0.85, seed=seed)]
        group = hashlib.sha256("/".join(desc).encode()).hexdigest()[:16]
        path = shortest_path(desc, 0)
        if group not in used_ids and path:
            used_ids.add(group)
            records.append(
                {"group_id": group, "split": "replication", "map_seed": seed, "desc": desc, "shortest_path": path}
            )
        seed += 1
        if seed >= START_SEED + 10000:
            raise RuntimeError("Could not generate enough distinct solvable maps")
    return records


def main() -> None:
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    train_file = HERE / "learning/learning-results.json"
    trained = json.loads(train_file.read_text(encoding="utf-8"))
    if trained["gammas"] != list(GAMMAS) or trained["evaluation_epsilon"] != EPSILON:
        raise ValueError("Training result differs from the frozen protocol")
    if trained["sources"]["filter_results_sha256"] != sha(HERE / "filtered/filter-results.json"):
        raise ValueError("Training source changed")
    maps = new_maps()
    output = HERE / "replication"
    output.mkdir(exist_ok=False)
    save_json(
        output / "replication-fixture.json",
        {
            "schema_version": 1,
            "start_seed": START_SEED,
            "requested_maps": N_MAPS,
            "generation_rule": "first unique solvable Gymnasium 4x4 maps, p=0.85, sequential seeds",
            "maps": maps,
        },
    )
    episodes = []
    summaries = {}
    greedy_summaries = {}
    for gamma in GAMMAS:
        gamma_key = str(gamma)
        summaries[gamma_key] = {}
        greedy_summaries[gamma_key] = {}
        for arm in ARM_NAMES:
            model = np.asarray(trained["models"][gamma_key][arm]["coefficients"], dtype=np.float64)
            stochastic = []
            greedy = []
            for record in maps:
                group = record["group_id"]
                for repeat in range(EVAL_SEEDS):
                    seed = (int(group[:8], 16) ^ (70000 + repeat)) & 0xFFFFFFFF
                    outcome = play(record["desc"], arm, model, seed, EPSILON, 32)
                    row = {
                        "gamma": gamma,
                        "arm": arm,
                        "group_id": group,
                        "map_seed": record["map_seed"],
                        "episode_seed": seed,
                        "epsilon": EPSILON,
                        **outcome,
                    }
                    stochastic.append(row)
                    episodes.append(row)
                seed = int(group[:8], 16) ^ 999999
                outcome = play(record["desc"], arm, model, seed, 0.0, 32)
                row = {
                    "gamma": gamma,
                    "arm": arm,
                    "group_id": group,
                    "map_seed": record["map_seed"],
                    "episode_seed": seed,
                    "epsilon": 0.0,
                    **outcome,
                }
                greedy.append(row)
                episodes.append(row)
            summaries[gamma_key][arm] = summary(stochastic, maps)
            greedy_summaries[gamma_key][arm] = summary(greedy, maps)
    controls = {}
    for policy in ("random", "local_greedy", "oracle"):
        rows = []
        for record in maps:
            group = record["group_id"]
            for repeat in range(EVAL_SEEDS if policy != "oracle" else 1):
                seed = (int(group[:8], 16) ^ (70000 + repeat)) & 0xFFFFFFFF
                outcome = (
                    play(record["desc"], policy, None, seed, 1.0 if policy == "random" else EPSILON, 32)
                    if policy != "oracle"
                    else replay_oracle(record["desc"], record["shortest_path"], seed, 32)
                )
                row = {
                    "gamma": None,
                    "arm": policy,
                    "group_id": group,
                    "map_seed": record["map_seed"],
                    "episode_seed": seed,
                    "epsilon": 1.0 if policy == "random" else (EPSILON if policy == "local_greedy" else 0.0),
                    **outcome,
                }
                rows.append(row)
                episodes.append(row)
        controls[policy] = summary(rows, maps)
    if controls["oracle"]["successes"] != N_MAPS:
        raise ValueError("A generated supposedly solvable map failed the oracle replay")
    result = {
        "schema_version": 1,
        "started_at_utc": started_at,
        "method": "evaluate unchanged prefit models on sequentially seeded replication maps",
        "learning_results_sha256": sha(train_file),
        "replication_fixture_sha256": sha(output / "replication-fixture.json"),
        "script_sha256": sha(Path(__file__)),
        "map_count": N_MAPS,
        "evaluation_seeds_per_map": EVAL_SEEDS,
        "epsilon": EPSILON,
        "gammas": GAMMAS,
        "summaries": summaries,
        "greedy_summaries": greedy_summaries,
        "controls": controls,
        "evaluation_seconds": time.perf_counter() - started,
        "note": "The environment is deterministic. Epsilon action sampling produces repeated policy runs within each map; map is the unit of generalization.",
    }
    save_json(output / "replication-results.json", result)
    with (output / "replication-episodes.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in episodes:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "maps": N_MAPS,
                "greedy_successes": {
                    gamma: {arm: greedy_summaries[gamma][arm]["successes"] for arm in ARM_NAMES}
                    for gamma in greedy_summaries
                },
                "epsilon_success_rates": {
                    gamma: {arm: round(summaries[gamma][arm]["equal_map_success_rate"], 4) for arm in ARM_NAMES}
                    for gamma in summaries
                },
                "controls": {name: round(value["equal_map_success_rate"], 4) for name, value in controls.items()},
                "seconds": result["evaluation_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
