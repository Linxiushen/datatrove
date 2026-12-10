from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

from datatrove.data import Document
from datatrove.pipeline.filters.trajectory_quality_filter import _LAYERS, TrajectoryQualityFilter


def _measure(documents: Sequence[Document], policy: dict) -> tuple[dict, set[tuple[int, int]]]:
    copies = [replace(doc, metadata=dict(doc.metadata)) for doc in documents]
    count = sum(1 for _ in TrajectoryQualityFilter(**policy).run(iter(copies)))
    all_scores = {layer: Counter() for layer in _LAYERS}
    retained_scores = {layer: Counter() for layer in _LAYERS}
    layer_statuses = {layer: Counter() for layer in _LAYERS}
    missing_scores = {layer: Counter() for layer in _LAYERS}
    retained = set()
    total = 0
    for document_index, doc in enumerate(copies):
        for decision in doc.metadata["trajectory_quality"]["decisions"]:
            total += 1
            if decision["keep"]:
                retained.add((document_index, decision["source_index"]))
            for layer in _LAYERS:
                layer_statuses[layer][decision[layer]["status"]] += 1
                score = decision[layer]["score"]
                if score is not None:
                    # Score 1 occupies the final bucket with scores from .9 to 1.
                    bucket = min(9, int(score * 10))
                    all_scores[layer][bucket] += 1
                    if decision["keep"]:
                        retained_scores[layer][bucket] += 1
                else:
                    missing_scores[layer][decision[layer]["reason"] or "not_scored"] += 1
    summary = {
        "policy": policy,
        "input_documents": len(copies),
        "retained_documents": count,
        "input_trajectories": total,
        "retained_trajectories": len(retained),
        "retained_fraction": len(retained) / total if total else None,
        "layer_status_counts": {layer: dict(counts) for layer, counts in layer_statuses.items()},
        "missing_score_counts": {layer: dict(counts) for layer, counts in missing_scores.items()},
        "score_histograms_all": {layer: [counts[i] for i in range(10)] for layer, counts in all_scores.items()},
        "score_histograms_retained": {
            layer: [counts[i] for i in range(10)] for layer, counts in retained_scores.items()
        },
    }
    return summary, retained


def compare_layer(documents: Sequence[Document], quality_filter: TrajectoryQualityFilter, layer: str) -> dict:
    """Replay one fixed batch with the named layer enabled and disabled.

    Each run starts with an empty duplicate index. Scores are binned in ten
    intervals along [0, 1]. Dedup scores use the best observed candidate and
    a row without candidates contributes to missing_score_counts. A disabled hard layer can admit unscorable rows in
    the comparison and should be used with isolated offline data.
    """
    if layer not in quality_filter.enabled_layers:
        raise ValueError("The comparison layer must be active in the supplied policy")
    enabled, retained_enabled = _measure(documents, quality_filter.policy)
    disabled_policy = quality_filter.policy
    disabled_policy["enabled_layers"].remove(layer)
    disabled, retained_disabled = _measure(documents, disabled_policy)
    fraction_delta = None
    if enabled["retained_fraction"] is not None:
        fraction_delta = enabled["retained_fraction"] - disabled["retained_fraction"]
    return {
        "version": 1,
        "layer": layer,
        "enabled": enabled,
        "disabled": disabled,
        "retained_fraction_delta": fraction_delta,
        "only_enabled": len(retained_enabled - retained_disabled),
        "only_disabled": len(retained_disabled - retained_enabled),
        "retained_histogram_delta": {
            key: [
                left - right
                for left, right in zip(
                    enabled["score_histograms_retained"][key], disabled["score_histograms_retained"][key], strict=True
                )
            ]
            for key in _LAYERS
        },
    }
