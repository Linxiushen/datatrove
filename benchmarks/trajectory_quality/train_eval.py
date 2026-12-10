"""Fit a fixed offline value learner on recorded FrozenLake transitions.

The learner reads the JSONL produced by the DataTrove writer. Its
features use the current native observation and tiles immediately around a
candidate next state.  Held-out evaluation calls Gymnasium env.step afresh.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np


ACTION_DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))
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
