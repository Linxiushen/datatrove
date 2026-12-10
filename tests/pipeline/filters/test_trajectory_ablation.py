from pathlib import Path

import numpy as np
import pytest

from datatrove.data import Document
from datatrove.pipeline.filters.trajectory_ablation import compare_layer
from datatrove.pipeline.filters.trajectory_quality_filter import TrajectoryQualityFilter
from datatrove.pipeline.readers.jsonl import JsonlReader
from datatrove.pipeline.writers.jsonl import JsonlWriter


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


def test_yaml_rejects_duplicate_policy_key(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    path = tmp_path / "policy.yaml"
    path.write_text("enabled_layers: [hard, efficiency]\nenabled_layers: [efficiency]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate trajectory policy key: enabled_layers"):
        TrajectoryQualityFilter.from_yaml(path)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_policy_thresholds_round_trip(dtype: type[np.floating], tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    efficiency = np.linspace(0.125, 0.375, 3, dtype=dtype)[1]
    similarity = np.linspace(0.5, 1, 3, dtype=dtype)[1]
    step = TrajectoryQualityFilter(max_ineffective_ratio=efficiency, dedup_similarity=similarity)
    assert type(step.policy["max_ineffective_ratio"]) is float
    assert type(step.policy["dedup_similarity"]) is float
    assert step.policy["max_ineffective_ratio"] == 0.25
    assert step.policy["dedup_similarity"] == 0.75

    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(yaml.safe_dump(step.policy), encoding="utf-8")
    assert TrajectoryQualityFilter.from_yaml(policy_file).policy == step.policy

    export = tmp_path / "export"
    batch = [_document("first"), _document("duplicate")]
    comparison = compare_layer(batch, step, "dedup")
    assert comparison["enabled"]["retained_trajectories"] == 1
    assert comparison["disabled"]["retained_trajectories"] == 2
    list(JsonlWriter(str(export), compression=None).run(step.run(iter(batch))))
    (record,) = JsonlReader(str(export), compression=None).run()
    assert record.metadata["filter_provenance"]["policy"] == step.policy


@pytest.mark.parametrize("key", ["max_ineffective_ratio", "dedup_similarity"])
@pytest.mark.parametrize("value", [True, np.bool_(True), "0.5", 0.5 + 0j, np.nan, np.inf, -0.25, 1.25])
def test_policy_thresholds_reject_invalid_values(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"^{key} must be in"):
        TrajectoryQualityFilter(**{key: value})


def test_dedup_policy_rejects_zero_threshold() -> None:
    with pytest.raises(ValueError, match="^dedup_similarity must be in"):
        TrajectoryQualityFilter(dedup_similarity=0)


@pytest.mark.parametrize("keep_sibling", [False, True])
def test_rescreening_clears_prior_retained_provenance_from_exclusions(tmp_path: Path, keep_sibling: bool) -> None:
    document = _document("rescreened")
    (ineffective,) = document.metadata["rollout_results"]
    ineffective["steps"][0]["status"] = "ineffective"
    if keep_sibling:
        document.metadata["rollout_results"].append(_document("sibling").metadata["rollout_results"][0])
    document.metadata["dataset"] = "catalog"
    (first_pass,) = TrajectoryQualityFilter(max_ineffective_ratio=1).run(iter([document]))
    assert first_pass.metadata["filter_provenance"]["retained"][0]["keep"] is True

    step = TrajectoryQualityFilter(max_ineffective_ratio=0, exclusion_writer=JsonlWriter(str(tmp_path)))
    retained = list(step.run(iter([first_pass])))
    (excluded,) = JsonlReader(str(tmp_path)).run()
    assert excluded.metadata["rollout_results"] == [ineffective]
    assert excluded.metadata["dataset"] == "catalog"
    (decision,) = excluded.metadata["trajectory_quality"]["decisions"]
    assert decision["source_index"] == 0
    assert decision["keep"] is False
    assert "filter_provenance" not in excluded.metadata
    if keep_sibling:
        (kept,) = retained
        assert kept.metadata["filter_provenance"]["policy"] == step.policy
        (kept_decision,) = kept.metadata["filter_provenance"]["retained"]
        assert kept_decision["source_index"] == 1
    else:
        assert retained == []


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
