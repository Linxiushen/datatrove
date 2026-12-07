from pathlib import Path

import pytest

from datatrove.data import Document
from datatrove.pipeline.filters.trajectory_ablation import compare_layer
from datatrove.pipeline.filters.trajectory_quality_filter import TrajectoryQualityFilter


def _document(doc_id: str) -> Document:
    return Document(
        "Find the target.",
        doc_id,
        metadata={
            "rollout_results": [
                {
                    "group_id": "catalog/one",
                    "reward": 1,
                    "termination": "completed",
                    "steps": [{"tool": "lookup", "arguments": {"key": "A"}, "status": "ok"}],
                }
            ]
        },
    )


def test_yaml_policy_and_retained_provenance(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    path = tmp_path / "policy.yaml"
    path.write_text("max_ineffective_ratio: 0.25\nenabled_layers: [hard, efficiency]\n", encoding="utf-8")
    step = TrajectoryQualityFilter.from_yaml(path)
    doc = next(step.run(iter([_document("first")])))
    provenance = doc.metadata["filter_provenance"]
    assert provenance["policy"] == step.policy
    assert provenance["policy"]["max_ineffective_ratio"] == 0.25
    assert provenance["retained"][0]["source_index"] == 0
    assert provenance["retained"][0]["dedup"]["reason"] == "disabled"


def test_dedup_ablation_uses_the_same_batch_and_does_not_mutate_inputs() -> None:
    first, duplicate = _document("first"), _document("duplicate")
    comparison = compare_layer([first, duplicate], TrajectoryQualityFilter(dedup_similarity=0.85), "dedup")
    assert comparison["enabled"]["retained_trajectories"] == 1
    assert comparison["disabled"]["retained_trajectories"] == 2
    assert comparison["retained_fraction_delta"] == -0.5
    assert comparison["only_disabled"] == 1
    assert comparison["retained_histogram_delta"]["efficiency"][0] == -1
    assert comparison["enabled"]["missing_score_counts"]["dedup"] == {"no_candidate": 1}
    assert comparison["enabled"]["score_histograms_all"]["dedup"][0] == 0
    assert "trajectory_quality" not in first.metadata
    assert "filter_provenance" not in duplicate.metadata


def test_hard_layer_ablation_reports_unscorable_rows() -> None:
    example = _document("partial")
    example.metadata["rollout_results"].append({"termination": "timeout"})
    comparison = compare_layer([example], TrajectoryQualityFilter(), "hard")
    assert comparison["enabled"]["retained_fraction"] == 0.5
    assert comparison["disabled"]["retained_fraction"] == 1
    assert comparison["disabled"]["layer_status_counts"]["efficiency"]["skipped"] == 1
