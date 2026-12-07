"""Generate actual Gymnasium FrozenLake-v1 tool trajectories on disjoint maps."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, deque
from pathlib import Path

import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map


HERE = Path.cwd()


SIZE = 4
MAX_STEPS = 32
ACTIONS = {0: "left", 1: "down", 2: "right", 3: "up"}
DELTAS = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}


def shortest_path(desc: list[str], start: int) -> list[int] | None:
    goal = SIZE * SIZE - 1
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        state, path = queue.popleft()
        if state == goal:
            return path
        row, col = divmod(state, SIZE)
        for action in (1, 2, 0, 3):
            dr, dc = DELTAS[action]
            nr, nc = row + dr, col + dc
            if not 0 <= nr < SIZE or not 0 <= nc < SIZE or desc[nr][nc] == "H":
                continue
            next_state = nr * SIZE + nc
            if next_state not in seen:
                seen.add(next_state)
                queue.append((next_state, path + [action]))
    return None


def map_records(train_count: int = 24, test_count: int = 8) -> list[dict]:
    maps = []
    hashes = set()
    for split, count, initial_seed in (("train", train_count, 1000), ("test", test_count, 100000)):
        candidate_seed = initial_seed
        while len([record for record in maps if record["split"] == split]) < count:
            desc = generate_random_map(size=SIZE, p=0.85, seed=candidate_seed)
            desc = [str(row) for row in desc]
            digest = hashlib.sha256("/".join(desc).encode()).hexdigest()[:16]
            if digest not in hashes and shortest_path(desc, 0):
                hashes.add(digest)
                maps.append(
                    {
                        "group_id": digest,
                        "split": split,
                        "map_seed": candidate_seed,
                        "desc": desc,
                        "shortest_path": shortest_path(desc, 0),
                    }
                )
            candidate_seed += 1
            if candidate_seed - initial_seed > 10000:
                raise RuntimeError("Could not generate enough distinct solvable maps")
    return maps


def choose_action(
    behavior: str, state: int, desc: list[str], rng: random.Random, planned: list[int], step_index: int
) -> int:
    if behavior in {"expert", "noops_then_expert", "invalid_then_expert"}:
        return planned[step_index] if step_index < len(planned) else 3
    if behavior == "epsilon_expert":
        path = shortest_path(desc, state)
        return rng.randrange(4) if rng.random() < 0.35 or not path else path[0]
    if behavior == "random":
        return rng.randrange(4)
    if behavior == "hole_first":
        row, col = divmod(state, SIZE)
        for action, (dr, dc) in DELTAS.items():
            nr, nc = row + dr, col + dc
            if 0 <= nr < SIZE and 0 <= nc < SIZE and desc[nr][nc] == "H":
                return action
        return rng.randrange(4)
    raise ValueError(behavior)


def execute(record: dict, behavior: str, copy_index: int) -> dict:
    desc = record["desc"]
    episode_seed = record["map_seed"] * 100 + copy_index + sum(map(ord, behavior))
    rng = random.Random(episode_seed)
    env = gym.make("FrozenLake-v1", desc=desc, is_slippery=False)
    observation, reset_info = env.reset(seed=episode_seed)
    initial_observation = int(observation)
    steps = []
    total_reward = 0.0
    termination = None
    native_calls = 0
    native_terminal = None
    prefix = []
    if behavior == "noops_then_expert":
        prefix = [3, 0]  # Up and left at S are real no-progress FrozenLake calls.
    elif behavior == "invalid_then_expert":
        prefix = [-1]  # Wrapper rejects an unsupported direction before env.step.
    planned = prefix + (
        record["shortest_path"] if behavior in {"expert", "noops_then_expert", "invalid_then_expert"} else []
    )
    for step_index in range(MAX_STEPS):
        action = choose_action(behavior, observation, desc, rng, planned, step_index)
        before = int(observation)
        if action == -1:
            event = {
                "tool": "move",
                "arguments": {"direction": "diagonal"},
                "status": "invalid_arguments",
                "action_id": -1,
                "state": before,
                "observation": {"next_observation": before, "native_called": False},
                "next_state": before,
                "native_called": False,
            }
            steps.append(event)
            continue
        observation, reward, terminated, truncated, info = env.step(action)
        native_calls += 1
        total_reward += float(reward)
        status = "ineffective" if observation == before and not terminated and not truncated else "ok"
        event = {
            "tool": "move",
            "arguments": {"direction": ACTIONS[action]},
            "status": status,
            "action_id": action,
            "state": before,
            "next_state": int(observation),
            "observation": {
                "next_observation": int(observation),
                "native_reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "prob": float(info.get("prob", 1.0)),
            },
            "native_called": True,
        }
        steps.append(event)
        if terminated:
            termination = "completed"
            native_terminal = "goal" if reward > 0 else "hole"
            break
        if truncated:
            termination = "timeout"
            native_terminal = "gymnasium_time_limit"
            break
    env.close()
    if termination is None:
        termination = "timeout"
        native_terminal = "benchmark_step_limit"
    return {
        "group_id": record["group_id"],
        "map_desc": desc,
        "map_seed": record["map_seed"],
        "episode_seed": episode_seed,
        "behavior": behavior,
        "reward": total_reward,
        "termination": termination,
        "steps": steps,
        "native_calls": native_calls,
        "native_terminal": native_terminal,
        "reset_observation": initial_observation,
        "final_observation": int(observation),
        "success": termination == "completed" and total_reward > 0,
    }


def write_json(file: Path, value) -> None:
    with file.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main() -> None:
    records = map_records()
    write_json(
        HERE / "fixture.json",
        {
            "schema_version": 1,
            "gymnasium_version": gym.__version__,
            "environment_id": "FrozenLake-v1",
            "is_slippery": False,
            "size": SIZE,
            "max_steps": MAX_STEPS,
            "maps": records,
        },
    )
    counts = Counter()
    group_counts = {}
    with (HERE / "raw-train.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            if record["split"] != "train":
                continue
            group_counts[record["group_id"]] = Counter()
            variants = (
                ("expert", 2),
                ("noops_then_expert", 4),
                ("invalid_then_expert", 3),
                ("epsilon_expert", 5),
                ("random", 5),
                ("hole_first", 2),
            )
            for behavior, repeats in variants:
                for copy_index in range(repeats):
                    rollout = execute(record, behavior, copy_index)
                    doc = {
                        "id": f"{record['group_id']}:{behavior}:{copy_index:02d}",
                        "text": f"FrozenLake-v1 map {'/'.join(record['desc'])}; "
                        f"actions {'>'.join(str(step['action_id']) for step in rollout['steps'])}; "
                        f"reward {rollout['reward']}",
                        "metadata": {"rollout_results": [rollout], "split": "train"},
                    }
                    stream.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts[(behavior, rollout["termination"], rollout["reward"])] += 1
                    group_counts[record["group_id"]]["episodes"] += 1
                    group_counts[record["group_id"]]["successes"] += int(rollout["success"])

    def digest(file: str) -> str:
        return hashlib.sha256((HERE / file).read_bytes()).hexdigest()

    write_json(
        HERE / "generation-manifest.json",
        {
            "environment_id": "FrozenLake-v1",
            "gymnasium_version": gym.__version__,
            "is_slippery": False,
            "size": SIZE,
            "max_steps": MAX_STEPS,
            "map_split": {
                "train": [x["group_id"] for x in records if x["split"] == "train"],
                "test": [x["group_id"] for x in records if x["split"] == "test"],
            },
            "map_overlap": 0,
            "train_episode_count": sum(x["episodes"] for x in group_counts.values()),
            "train_native_calls": sum(
                json.loads(line)["metadata"]["rollout_results"][0]["native_calls"]
                for line in (HERE / "raw-train.jsonl").read_text(encoding="utf-8").splitlines()
            ),
            "per_group_outcomes": {key: dict(value) for key, value in group_counts.items()},
            "behavior_termination_reward_counts": [
                {"behavior": behavior, "termination": termination, "reward": reward, "count": count}
                for (behavior, termination, reward), count in sorted(counts.items())
            ],
            "files_sha256": {name: digest(name) for name in ("fixture.json", "raw-train.jsonl")},
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "note": "Only valid move calls use Gymnasium env.step; invalid_argument events are wrapper validation and are marked native_called=false.",
        },
    )
    print(
        json.dumps(
            {
                "gymnasium": gym.__version__,
                "train_maps": 24,
                "test_maps": 8,
                "episodes": sum(x["episodes"] for x in group_counts.values()),
                "counts": [list(key) + [value] for key, value in counts.items()],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
