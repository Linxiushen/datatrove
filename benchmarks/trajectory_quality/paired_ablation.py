"""Compare each policy layer on the original ordered batch."""

import json
from pathlib import Path

from filter_current_fork import HERE, RAW, documents, save_json, sha

from datatrove.pipeline.filters.trajectory_ablation import compare_layer
from datatrove.pipeline.filters.trajectory_quality_filter import TrajectoryQualityFilter


POLICY_PATH = Path(__file__).with_name("trajectory_policy.yaml")


def main() -> None:
    policy = TrajectoryQualityFilter.from_yaml(POLICY_PATH)
    rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines()]
    input_documents = documents(rows)
    comparisons = {layer: compare_layer(input_documents, policy, layer) for layer in policy.enabled_layers}
    if any(doc.metadata != row["metadata"] for doc, row in zip(input_documents, rows, strict=True)):
        raise ValueError("Ablation changed the raw input metadata")

    save_json(
        HERE / "filtered" / "paired-ablation.json",
        {
            "schema_version": 1,
            "policy_sha256": sha(POLICY_PATH),
            "script_sha256": sha(Path(__file__)),
            "raw_input_sha256": sha(RAW),
            "filter_results_sha256": sha(HERE / "filtered" / "filter-results.json"),
            "policy": policy.policy,
            "comparisons": comparisons,
        },
    )


if __name__ == "__main__":
    main()
