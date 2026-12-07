"""Describe paired held-out map differences without treating policy seeds as maps."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


HERE = Path.cwd()
LEARNING = HERE / "learning"
ARMS = ("hard", "hard_efficiency", "hard_efficiency_dedup")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = LEARNING / "learning-results.json"
    results = json.loads(source.read_text(encoding="utf-8"))
    records = [
        json.loads(line) for line in (LEARNING / "eval-episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    test_maps = [
        record
        for record in json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))["maps"]
        if record["split"] == "test"
    ]
    test_ids = {record["group_id"] for record in test_maps}
    expected = 3 * 4 * len(test_maps) * 51 + 50 * len(test_maps) * 2 + len(test_maps)
    if len(records) != expected or {row["group_id"] for row in records} != test_ids:
        raise ValueError("Episode count or map set differs from protocol")
    if any(
        row["reward"] not in (0.0, 1.0) or (row["reward"] > 0) != row["success"] or not 1 <= row["steps"] <= 32
        for row in records
    ):
        raise ValueError("Invalid evaluation outcome")
    output = {
        "schema_version": 1,
        "source_sha256": sha(source),
        "eval_episodes_sha256": sha(LEARNING / "eval-episodes.jsonl"),
        "paired_map_count": len(test_maps),
        "policy_seed_count_per_map": 50,
        "caution": "Bootstrap resamples eight held-out maps; the 50 epsilon-policy seeds within each map are repeated algorithm randomness on a deterministic environment.",
        "gamma_comparisons": {},
        "greedy_success_by_arm": {},
    }
    for gamma, arm_results in results["summaries"].items():
        baseline = arm_results["full"]
        comparisons = {}
        for arm in ARMS:
            deltas = {
                group: arm_results[arm]["per_map"][group]["rate"] - baseline["per_map"][group]["rate"]
                for group in sorted(test_ids)
            }
            values = list(deltas.values())
            rng = random.Random(4491)
            samples = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(20000))
            comparisons[arm] = {
                "mean_success_rate_difference": sum(values) / len(values),
                "improved_maps": sum(value > 0 for value in values),
                "unchanged_maps": sum(value == 0 for value in values),
                "worsened_maps": sum(value < 0 for value in values),
                "map_bootstrap_95_percent_interval": [samples[500], samples[19500]],
                "per_map_success_rate_difference": deltas,
            }
        output["gamma_comparisons"][gamma] = comparisons
        output["greedy_success_by_arm"][gamma] = {}
        for arm in ("full", *ARMS):
            greedy = [
                row for row in records if row["arm"] == arm and str(row["gamma"]) == gamma and row["epsilon"] == 0.0
            ]
            if len(greedy) != len(test_maps):
                raise ValueError(f"Missing greedy episode for {gamma}/{arm}")
            output["greedy_success_by_arm"][gamma][arm] = sum(row["success"] for row in greedy)
    file = LEARNING / "paired-analysis.json"
    with file.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "comparisons": {
                    gamma: {
                        arm: {
                            key: data[key]
                            for key in (
                                "mean_success_rate_difference",
                                "improved_maps",
                                "unchanged_maps",
                                "worsened_maps",
                                "map_bootstrap_95_percent_interval",
                            )
                        }
                        for arm, data in comparisons.items()
                    }
                    for gamma, comparisons in output["gamma_comparisons"].items()
                },
                "greedy_success_by_arm": output["greedy_success_by_arm"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
