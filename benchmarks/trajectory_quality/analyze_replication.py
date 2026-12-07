"""Map-level audit of the frozen-model 40-map replication."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


HERE = Path.cwd()
REPLICATION = HERE / "replication"
ARMS = ("hard", "hard_efficiency", "hard_efficiency_dedup")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(candidate: dict, baseline: dict, map_ids: list[str]) -> dict:
    deltas = {group: candidate["per_map"][group]["rate"] - baseline["per_map"][group]["rate"] for group in map_ids}
    values = list(deltas.values())
    rng = random.Random(5208)
    samples = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(20000))
    return {
        "mean_success_rate_difference": sum(values) / len(values),
        "improved_maps": sum(value > 0 for value in values),
        "unchanged_maps": sum(value == 0 for value in values),
        "worsened_maps": sum(value < 0 for value in values),
        "map_bootstrap_95_percent_interval": [samples[500], samples[19500]],
        "per_map_success_rate_difference": deltas,
    }


def main() -> None:
    result_file = REPLICATION / "replication-results.json"
    episodes_file = REPLICATION / "replication-episodes.jsonl"
    results = json.loads(result_file.read_text(encoding="utf-8"))
    episodes = [json.loads(line) for line in episodes_file.read_text(encoding="utf-8").splitlines()]
    maps = json.loads((REPLICATION / "replication-fixture.json").read_text(encoding="utf-8"))["maps"]
    map_ids = [record["group_id"] for record in maps]
    if len(map_ids) != 40 or len(set(map_ids)) != 40:
        raise ValueError("Replication fixture count mismatch")
    expected_count = 3 * 4 * 40 * 51 + (50 + 50 + 1) * 40
    if len(episodes) != expected_count:
        raise ValueError("Replicated episode count mismatch")
    if any(
        row["group_id"] not in map_ids or (row["reward"] > 0) != row["success"] or not 1 <= row["steps"] <= 32
        for row in episodes
    ):
        raise ValueError("Replicated episode validity mismatch")
    by_arm_gamma = defaultdict(list)
    for episode in episodes:
        if episode["arm"] in ("full", *ARMS) and episode["epsilon"] == 0.10:
            by_arm_gamma[(str(episode["gamma"]), episode["arm"])].append(episode)
    comparisons = {}
    for gamma, summary in results["summaries"].items():
        comparisons[gamma] = {"exploratory": {}, "greedy": {}}
        for arm in ARMS:
            comparisons[gamma]["exploratory"][arm] = compare(summary[arm], summary["full"], map_ids)
            comparisons[gamma]["greedy"][arm] = compare(
                results["greedy_summaries"][gamma][arm], results["greedy_summaries"][gamma]["full"], map_ids
            )
    successful_steps = {}
    for key, rows in by_arm_gamma.items():
        successful = [row["steps"] for row in rows if row["success"]]
        successful_steps[f"{key[0]}/{key[1]}"] = {
            "successes": len(successful),
            "mean_steps_given_success": sum(successful) / len(successful),
        }
    output = {
        "schema_version": 1,
        "result_sha256": sha(result_file),
        "episodes_sha256": sha(episodes_file),
        "unit_of_generalization": "40 unseen maps; policy seeds only vary epsilon exploration",
        "comparisons": comparisons,
        "successful_steps": successful_steps,
    }
    with (REPLICATION / "replication-analysis.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "comparisons": {
                    gamma: {
                        kind: {
                            arm: {
                                field: value[field]
                                for field in (
                                    "mean_success_rate_difference",
                                    "improved_maps",
                                    "unchanged_maps",
                                    "worsened_maps",
                                    "map_bootstrap_95_percent_interval",
                                )
                            }
                            for arm, value in arms.items()
                        }
                        for kind, arms in groups.items()
                    }
                    for gamma, groups in comparisons.items()
                },
                "successful_steps": successful_steps,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
