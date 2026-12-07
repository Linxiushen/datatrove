"""Compare filtered FrozenLake trajectories with one fixed offline value learner.

The trainer reads only the actual JSONL written by filter_current_fork.py.  Its
features use the current native observation and tiles immediately around a
candidate next state.  Held-out evaluation calls Gymnasium env.step afresh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np


HERE = Path.cwd()


ACTION_DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))
ARM_NAMES = ("full", "hard", "hard_efficiency", "hard_efficiency_dedup")
GAMMAS = (0.9, 0.95, 1.0)
EVAL_SEEDS = 50
EPSILON = 0.10
RIDGE_PER_SAMPLE = 0.02


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def tile(desc: list[str], row: int, col: int) -> str:
    return desc[row][col] if 0 <= row < 4 and 0 <= col < 4 else "B"


def features(desc: list[str], state: int, action: int) -> np.ndarray:
    """Shared local features, followed by action-specific copies of them."""
    row, col = divmod(state, 4)
    dr, dc = ACTION_DELTAS[action]
    proposed_row, proposed_col = row + dr, col + dc
    next_tile = tile(desc, proposed_row, proposed_col)
    if next_tile == "B":
        proposed_row, proposed_col = row, col
    neighboring = [tile(desc, proposed_row + r, proposed_col + c) for r, c in ACTION_DELTAS]
    distances = (3 - row) + (3 - col), (3 - proposed_row) + (3 - proposed_col)
    basic = [
        1.0,
        row / 3,
        col / 3,
        distances[0] / 6,
        proposed_row / 3,
        proposed_col / 3,
        distances[1] / 6,
        (distances[0] - distances[1]) / 2,
        *[float(next_tile == kind) for kind in ("B", "F", "H", "G")],
        *[neighboring.count(kind) / 4 for kind in ("B", "F", "H", "G")],
    ]
    out = np.zeros(len(basic) * 5, dtype=np.float64)
    out[: len(basic)] = basic
    offset = len(basic) * (action + 1)
    out[offset : offset + len(basic)] = basic
    return out


def load_dataset(path: Path, maps: dict[str, dict]) -> tuple[list[dict], dict]:
    rows = read_jsonl(path)
    seen_ids = set()
    trajectories = []
    counts = Counter()
    groups = Counter()
    for row in rows:
        row_id = row["id"]
        if row_id in seen_ids:
            raise ValueError(f"Repeated document ID in {path.name}: {row_id}")
        seen_ids.add(row_id)
        for rollout in row["metadata"]["rollout_results"]:
            group = rollout["group_id"]
            if group not in maps or maps[group]["split"] != "train":
                raise ValueError(f"Test or unknown group in training data: {group}")
            if rollout["map_desc"] != maps[group]["desc"]:
                raise ValueError(f"Map mismatch in {row_id}")
            calls = []
            for event in rollout["steps"]:
                if event["native_called"]:
                    if event["action_id"] not in range(4):
                        raise ValueError(f"Bad native action in {row_id}")
                    if event["observation"]["next_observation"] != event["next_state"]:
                        raise ValueError(f"Native observation mismatch in {row_id}")
                    calls.append(event)
                else:
                    counts["wrapper_rejections"] += 1
            if len(calls) != rollout["native_calls"]:
                raise ValueError(f"Native call count mismatch in {row_id}")
            success = bool(rollout["reward"] > 0)
            trajectories.append({"id": row_id, "group_id": group, "calls": calls, "success": success})
            groups[group] += 1
            counts["positive" if success else "nonpositive"] += 1
            counts["native_calls"] += len(calls)
    expected_train = {key for key, value in maps.items() if value["split"] == "train"}
    if set(groups) != expected_train:
        raise ValueError(f"Incomplete training map coverage: {path.name}")
    return trajectories, {
        "documents": len(rows),
        "trajectories": len(trajectories),
        "counts": dict(counts),
        "per_map_count": dict(sorted(groups.items())),
        "document_id_sha256": hashlib.sha256("\n".join(sorted(seen_ids)).encode()).hexdigest(),
        "jsonl_sha256": sha(path),
    }


def fit(trajectories: list[dict], maps: dict[str, dict], gamma: float) -> tuple[np.ndarray, dict]:
    x_rows = []
    targets = []
    for trajectory in trajectories:
        desc = maps[trajectory["group_id"]]["desc"]
        calls = trajectory["calls"]
        for index, call in enumerate(calls):
            x_rows.append(features(desc, call["state"], call["action_id"]))
            targets.append(gamma ** (len(calls) - 1 - index) if trajectory["success"] else 0.0)
    matrix = np.vstack(x_rows)
    target = np.asarray(targets, dtype=np.float64)
    n = len(target)
    gram = matrix.T @ matrix / n + RIDGE_PER_SAMPLE * np.eye(matrix.shape[1])
    coefficients = np.linalg.solve(gram, matrix.T @ target / n)
    predicted = matrix @ coefficients
    return coefficients, {
        "train_examples": n,
        "feature_count": matrix.shape[1],
        "training_mse": float(np.mean((predicted - target) ** 2)),
        "coefficient_l2": float(np.linalg.norm(coefficients)),
    }


def play(
    desc: list[str], policy: str, coefficients: np.ndarray | None, seed: int, epsilon: float, max_steps: int
) -> dict:
    env = gym.make("FrozenLake-v1", desc=desc, is_slippery=False)
    observation, _ = env.reset(seed=seed)
    rng = random.Random(seed)
    actions = []
    reward = 0.0
    terminal = "benchmark_step_limit"
    for _ in range(max_steps):
        if policy == "random" or rng.random() < epsilon:
            action = rng.randrange(4)
        elif policy == "local_greedy":
            row, col = divmod(int(observation), 4)
            candidates = []
            for candidate in (1, 2, 0, 3):
                dr, dc = ACTION_DELTAS[candidate]
                nr, nc = row + dr, col + dc
                if tile(desc, nr, nc) not in ("B", "H"):
                    candidates.append(((3 - nr) + (3 - nc), candidate))
            action = min(candidates)[1] if candidates else 1
        else:
            assert coefficients is not None
            values = [float(features(desc, int(observation), action) @ coefficients) for action in range(4)]
            # Fixed tie rule; never consult the held-out shortest path.
            action = sorted((1, 2, 0, 3), key=lambda candidate: -values[candidate])[0]
        next_observation, step_reward, terminated, truncated, _ = env.step(action)
        actions.append(action)
        reward += float(step_reward)
        observation = next_observation
        if terminated or truncated:
            terminal = "goal" if step_reward > 0 else "hole_or_limit"
            break
    env.close()
    return {
        "success": reward > 0,
        "reward": reward,
        "steps": len(actions),
        "terminal": terminal,
        "actions": actions,
        "final_observation": int(observation),
    }


def replay_oracle(desc: list[str], actions: list[int], seed: int, max_steps: int) -> dict:
    if len(actions) > max_steps:
        raise ValueError("Oracle path exceeds step limit")
    env = gym.make("FrozenLake-v1", desc=desc, is_slippery=False)
    observation, _ = env.reset(seed=seed)
    reward = 0.0
    terminal = "path_exhausted"
    for action in actions:
        observation, step_reward, terminated, truncated, _ = env.step(action)
        reward += float(step_reward)
        if terminated or truncated:
            terminal = "goal" if step_reward > 0 else "hole_or_limit"
            break
    env.close()
    return {
        "success": reward > 0,
        "reward": reward,
        "steps": len(actions),
        "terminal": terminal,
        "actions": actions,
        "final_observation": int(observation),
    }


def summary(records: list[dict], maps: list[dict]) -> dict:
    by_map = defaultdict(list)
    for record in records:
        by_map[record["group_id"]].append(record)
    per_map = {}
    for map_record in maps:
        group = map_record["group_id"]
        group_rows = by_map[group]
        if not group_rows:
            raise ValueError(f"No evaluation for {group}")
        successes = sum(row["success"] for row in group_rows)
        per_map[group] = {
            "map_seed": map_record["map_seed"],
            "successes": successes,
            "episodes": len(group_rows),
            "rate": successes / len(group_rows),
            "mean_steps": sum(row["steps"] for row in group_rows) / len(group_rows),
        }
    return {
        "successes": sum(row["success"] for row in records),
        "episodes": len(records),
        "equal_map_success_rate": sum(item["rate"] for item in per_map.values()) / len(per_map),
        "mean_steps": sum(row["steps"] for row in records) / len(records),
        "per_map": per_map,
    }


def save_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "learning")
    args = parser.parse_args()
    started = time.perf_counter()
    fixture = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))
    filter_result = json.loads((HERE / "filtered/filter-results.json").read_text(encoding="utf-8"))
    maps = {record["group_id"]: record for record in fixture["maps"]}
    train_maps = [record for record in fixture["maps"] if record["split"] == "train"]
    test_maps = [record for record in fixture["maps"] if record["split"] == "test"]
    if {x["group_id"] for x in train_maps} & {x["group_id"] for x in test_maps}:
        raise ValueError("Map split leakage")
    data = {}
    datasets = {}
    for arm in ARM_NAMES:
        data[arm], datasets[arm] = load_dataset(HERE / f"filtered/{arm}.jsonl", maps)
        if datasets[arm]["trajectories"] != filter_result["arms"][arm]["trajectories"]:
            raise ValueError(f"Filter summary differs from JSONL for {arm}")
        if datasets[arm]["jsonl_sha256"] != filter_result["arms"][arm]["jsonl_sha256"]:
            raise ValueError(f"Filter JSONL hash differs for {arm}")
    args.output.mkdir(exist_ok=False)
    evaluations = []
    models = {}
    summaries = {}
    training_seconds = 0.0
    evaluation_seconds = 0.0
    for gamma in GAMMAS:
        gamma_key = str(gamma)
        models[gamma_key] = {}
        summaries[gamma_key] = {}
        for arm in ARM_NAMES:
            then = time.perf_counter()
            coefficients, fit_info = fit(data[arm], maps, gamma)
            training_seconds += time.perf_counter() - then
            models[gamma_key][arm] = {**fit_info, "coefficients": coefficients.tolist()}
            then = time.perf_counter()
            per_arm = []
            for record in test_maps:
                group = record["group_id"]
                for repeat in range(EVAL_SEEDS):
                    seed = (int(group[:8], 16) ^ (70000 + repeat)) & 0xFFFFFFFF
                    outcome = play(record["desc"], arm, coefficients, seed, EPSILON, fixture["max_steps"])
                    row = {
                        "gamma": gamma,
                        "arm": arm,
                        "group_id": group,
                        "map_seed": record["map_seed"],
                        "episode_seed": seed,
                        "epsilon": EPSILON,
                        **outcome,
                    }
                    evaluations.append(row)
                    per_arm.append(row)
                greedy_seed = int(group[:8], 16) ^ 999999
                greedy = play(record["desc"], arm, coefficients, greedy_seed, 0.0, fixture["max_steps"])
                evaluations.append(
                    {
                        "gamma": gamma,
                        "arm": arm,
                        "group_id": group,
                        "map_seed": record["map_seed"],
                        "episode_seed": greedy_seed,
                        "epsilon": 0.0,
                        **greedy,
                    }
                )
            summaries[gamma_key][arm] = summary(per_arm, test_maps)
            evaluation_seconds += time.perf_counter() - then
    controls = {}
    for policy in ("random", "local_greedy", "oracle"):
        then = time.perf_counter()
        control_rows = []
        for record in test_maps:
            group = record["group_id"]
            for repeat in range(EVAL_SEEDS if policy != "oracle" else 1):
                seed = (int(group[:8], 16) ^ (70000 + repeat)) & 0xFFFFFFFF
                outcome = (
                    play(
                        record["desc"],
                        policy,
                        None,
                        seed,
                        1.0 if policy == "random" else EPSILON,
                        fixture["max_steps"],
                    )
                    if policy != "oracle"
                    else replay_oracle(record["desc"], record["shortest_path"], seed, fixture["max_steps"])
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
                evaluations.append(row)
                control_rows.append(row)
        controls[policy] = summary(control_rows, test_maps)
        evaluation_seconds += time.perf_counter() - then
    if controls["oracle"]["successes"] != len(test_maps):
        raise ValueError("Held-out oracle failed on a supposedly solvable map")
    save_json(
        args.output / "learning-results.json",
        {
            "schema_version": 1,
            "method": "offline discounted Monte Carlo return regression with L2 linear fit",
            "feature_scope": "native integer observation; candidate move; map tiles at candidate cell and its four neighbors",
            "selection_rule": "argmax predicted return, fixed ties down/right/left/up",
            "ridge_per_sample": RIDGE_PER_SAMPLE,
            "gammas": GAMMAS,
            "evaluation_epsilon": EPSILON,
            "evaluation_seeds_per_map": EVAL_SEEDS,
            "training_map_count": len(train_maps),
            "held_out_map_count": len(test_maps),
            "environment_id": fixture["environment_id"],
            "gymnasium_version": gym.__version__,
            "is_slippery": fixture["is_slippery"],
            "max_steps": fixture["max_steps"],
            "sources": {
                "fixture_sha256": sha(HERE / "fixture.json"),
                "filter_results_sha256": sha(HERE / "filtered/filter-results.json"),
                "script_sha256": sha(Path(__file__)),
                "current_fork_head_at_filter": filter_result["current_fork_head"],
            },
            "datasets": datasets,
            "models": models,
            "summaries": summaries,
            "controls": controls,
            "timing_seconds": {
                "train": training_seconds,
                "evaluation": evaluation_seconds,
                "total": time.perf_counter() - started,
            },
            "note": "FrozenLake is deterministic here. Evaluation variation comes from epsilon=0.10 action exploration, not environment transitions. The oracle uses fixture shortest paths only as a control and never trains the learner.",
        },
    )
    with (args.output / "eval-episodes.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in evaluations:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "datasets": {arm: datasets[arm]["trajectories"] for arm in ARM_NAMES},
                "success_rates": {
                    gamma: {arm: round(summaries[gamma][arm]["equal_map_success_rate"], 4) for arm in ARM_NAMES}
                    for gamma in summaries
                },
                "controls": {name: round(value["equal_map_success_rate"], 4) for name, value in controls.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
