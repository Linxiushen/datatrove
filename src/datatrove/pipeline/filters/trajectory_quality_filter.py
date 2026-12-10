import contextlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.writers.disk_base import DiskWriter
from datatrove.utils.hashing import HashConfig, create_hash_func
from datatrove.utils.minhash import MinhashSignature
from datatrove.utils.typeshelper import StatHints


_VALID_STEP_STATUSES = {"ok", "ineffective"}
_FAILURE_TERMINATIONS = {"timeout", "format_error", "environment_error"}
_LAYERS = ("hard", "efficiency", "dedup")


@dataclass(frozen=True)
class LayerDecision:
    status: Literal["passed", "dropped", "skipped"]
    reason: str | None = None
    score: float | None = None


@dataclass(frozen=True)
class TrajectoryDecision:
    source_index: int
    hard: LayerDecision
    efficiency: LayerDecision
    dedup: LayerDecision
    duplicate_of: tuple[str, int] | None = None

    @property
    def keep(self) -> bool:
        return all(layer.status != "dropped" for layer in (self.hard, self.efficiency, self.dedup))


@dataclass(frozen=True)
class _Trace:
    group: str
    reward: int | float
    actions: tuple[str, ...]
    ineffective_ratio: float


def _parse_trace(result: object) -> tuple[_Trace | None, str | None]:
    if not isinstance(result, dict):
        return None, "missing_trace_structure"
    termination = result.get("termination")
    if not isinstance(termination, str):
        return None, "missing_termination"
    if termination in _FAILURE_TERMINATIONS:
        return None, termination
    if termination != "completed":
        return None, "unknown_termination"
    group = result.get("group_id")
    reward = result.get("reward")
    if not isinstance(group, str) or not group.strip():
        return None, "missing_group"
    if type(reward) not in (float, int) or (isinstance(reward, float) and not math.isfinite(reward)):
        return None, "invalid_reward"
    steps = result.get("steps")
    if not isinstance(steps, list) or not steps:
        return None, "empty_steps"

    actions = []
    ineffective = 0
    for step in steps:
        if not isinstance(step, dict):
            return None, "invalid_step"
        tool = step.get("tool")
        arguments = step.get("arguments")
        status = step.get("status")
        if status == "environment_error":
            return None, "environment_error"
        if status == "invalid_arguments" or not isinstance(arguments, dict):
            return None, "invalid_arguments"
        if not isinstance(tool, str) or not tool.strip():
            return None, "invalid_tool"
        if not isinstance(status, str) or status not in _VALID_STEP_STATUSES:
            return None, "unknown_step_status"
        try:
            action = [tool, arguments, status]
            if "observation" in step:
                action.append(step["observation"])
            actions.append(json.dumps(action, sort_keys=True, separators=(",", ":"), allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            return None, "invalid_arguments"
        ineffective += status == "ineffective"
    return _Trace(group, reward, tuple(actions), ineffective / len(steps)), None


def _shingles(actions: tuple[str, ...]) -> frozenset[str]:
    # Number occurrences so repeated loops do not collapse to one shingle.
    counts = Counter(pairwise(("<start>", *actions, "<end>")))
    return frozenset(json.dumps([*pair, occurrence]) for pair, count in counts.items() for occurrence in range(count))


class _TrajectoryIndex:
    def __init__(self, threshold: float) -> None:
        hash_config = HashConfig(hash_fc="sha1")
        self.hash_shingle = create_hash_func(hash_config)
        self.signer = MinhashSignature(num_buckets=24, hashes_per_bucket=4, seed=1, hash_config=hash_config)
        self.threshold = threshold
        self.exact = {}
        self.bands = defaultdict(list)
        self.representatives = []

    def add(self, trace: _Trace, source: tuple[str, int]) -> tuple[float | None, tuple[str, int] | None]:
        # A group identifies equivalent tasks in the same environment and split.
        # Keep different outcomes and different final actions distinct.
        scope = (trace.group, trace.reward, trace.actions[-1])
        exact_key = (scope, trace.actions)
        if exact_key in self.exact:
            return 1.0, self.exact[exact_key]

        shingles = _shingles(trace.actions)
        hashes = np.fromiter(map(self.hash_shingle, shingles), dtype=np.uint64).reshape((-1, 1))
        signature = self.signer.get_signature(hashes)
        band_keys = [(scope, band, tuple(values)) for band, values in enumerate(signature)]
        candidates = {candidate for key in band_keys for candidate in self.bands.get(key, ())}
        best_score, best_source = 0.0, None
        for candidate in sorted(candidates):
            other, other_source = self.representatives[candidate]
            similarity = len(shingles & other) / len(shingles | other)
            if similarity > best_score:
                best_score, best_source = similarity, other_source
        if best_score >= self.threshold:
            return best_score, best_source

        self.exact[exact_key] = source
        index = len(self.representatives)
        self.representatives.append((shingles, source))
        for key in band_keys:
            self.bands[key].append(index)
        return (best_score if candidates else None), None


class TrajectoryQualityFilter(PipelineStep):
    """Filter structured rollouts and emit a decision for each original list entry.

    Rollout producers supply group_id, reward, termination, and ordered steps.
    Each step supplies tool, JSON arguments, and a producer-assigned status.
    Include a stable JSON observation for transitions where the result matters.
    The step preserves valid nonpositive outcomes for training.
    Near-duplicate filtering is optional and uses first-kept representatives.
    Use a separate run per split and a stable, unique document ID for provenance.
    An exclusion writer receives the rejected entries, with their original
    rollout indices, even when other entries from the same document pass.
    """

    name = "Trajectory quality"
    type = "🔻 - FILTER"

    def __init__(
        self,
        metadata_key: str = "rollout_results",
        max_ineffective_ratio: float = 0.5,
        dedup_similarity: float | None = None,
        exclusion_writer: DiskWriter | None = None,
        enabled_layers: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if (
            not isinstance(max_ineffective_ratio, Real)
            or isinstance(max_ineffective_ratio, bool)
            or not 0 <= max_ineffective_ratio <= 1
        ):
            raise ValueError("max_ineffective_ratio must be in [0, 1]")
        if dedup_similarity is not None:
            if (
                not isinstance(dedup_similarity, Real)
                or isinstance(dedup_similarity, bool)
                or not 0 < dedup_similarity <= 1
            ):
                raise ValueError("dedup_similarity must be in (0, 1]")
            dedup_similarity = float(dedup_similarity)
            if dedup_similarity == 0:
                raise ValueError("dedup_similarity must be in (0, 1]")
        if (
            not isinstance(metadata_key, str)
            or not metadata_key
            or metadata_key
            in (
                "trajectory_quality",
                "filter_provenance",
            )
        ):
            raise ValueError("metadata_key must be nonempty and distinct from output metadata keys")
        if enabled_layers is None:
            enabled_layers = _LAYERS if dedup_similarity is not None else _LAYERS[:2]
        if (
            not isinstance(enabled_layers, Sequence)
            or isinstance(enabled_layers, str)
            or any(layer not in _LAYERS for layer in enabled_layers)
        ):
            raise ValueError("enabled_layers must contain known trajectory layer names")
        if "dedup" in enabled_layers and dedup_similarity is None:
            raise ValueError("Enabling the dedup layer requires dedup_similarity")
        self.metadata_key = metadata_key
        self.enabled_layers = tuple(layer for layer in _LAYERS if layer in enabled_layers)
        self.max_ineffective_ratio = float(max_ineffective_ratio)
        self.dedup_similarity = dedup_similarity
        self.exclusion_writer = exclusion_writer

    @classmethod
    def from_yaml(cls, path: str | Path, exclusion_writer: DiskWriter | None = None) -> "TrajectoryQualityFilter":
        """Load trajectory policy parameters from a local YAML mapping."""
        from datatrove.utils._import_utils import check_required_dependencies

        check_required_dependencies(cls.__name__, [("yaml", "pyyaml")])
        import yaml

        contents = Path(path).read_text(encoding="utf-8")
        mapping = yaml.compose(contents, Loader=yaml.SafeLoader)
        if isinstance(mapping, yaml.MappingNode):
            seen = set()
            for key, _ in mapping.value:
                if isinstance(key, yaml.ScalarNode):
                    if key.value in seen:
                        raise ValueError(f"Duplicate trajectory policy key: {key.value}")
                    seen.add(key.value)
        values = yaml.safe_load(contents)
        allowed = {"metadata_key", "max_ineffective_ratio", "dedup_similarity", "enabled_layers"}
        if not isinstance(values, dict) or values.keys() - allowed:
            raise ValueError("Expected a mapping of trajectory filter policy parameters")
        return cls(**values, exclusion_writer=exclusion_writer)

    @property
    def policy(self) -> dict:
        """Return the JSON-serializable policy recorded in provenance."""
        return {
            "metadata_key": self.metadata_key,
            "enabled_layers": list(self.enabled_layers),
            "max_ineffective_ratio": self.max_ineffective_ratio,
            "dedup_similarity": self.dedup_similarity,
        }

    def _decide(self, result: object, source: tuple[str, int], index: _TrajectoryIndex | None) -> TrajectoryDecision:
        trace, error = _parse_trace(result)
        skipped = LayerDecision("skipped", "rejected_earlier")
        hard_enabled = "hard" in self.enabled_layers
        if trace is None and hard_enabled:
            return TrajectoryDecision(source[1], LayerDecision("dropped", error), skipped, skipped)
        if trace is None:
            unscorable = LayerDecision("skipped", "unscorable")
            return TrajectoryDecision(source[1], LayerDecision("skipped", error), unscorable, unscorable)
        hard = LayerDecision("passed") if hard_enabled else LayerDecision("skipped", "disabled")
        if "efficiency" not in self.enabled_layers:
            efficiency = LayerDecision("skipped", "disabled", trace.ineffective_ratio)
        elif trace.reward <= 0:
            efficiency = LayerDecision("skipped", "nonpositive_reward", trace.ineffective_ratio)
        elif trace.ineffective_ratio > self.max_ineffective_ratio:
            efficiency = LayerDecision("dropped", "ineffective_ratio", trace.ineffective_ratio)
            return TrajectoryDecision(source[1], hard, efficiency, skipped)
        else:
            efficiency = LayerDecision("passed", score=trace.ineffective_ratio)
        if index is None:
            return TrajectoryDecision(source[1], hard, efficiency, LayerDecision("skipped", "disabled"))
        similarity, duplicate = index.add(trace, source)
        dedup = (
            LayerDecision("dropped", "near_duplicate", similarity)
            if duplicate is not None
            else LayerDecision("passed", "no_candidate" if similarity is None else None, similarity)
        )
        return TrajectoryDecision(source[1], hard, efficiency, dedup, duplicate)

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        dedup_enabled = "dedup" in self.enabled_layers
        if dedup_enabled and world_size != 1:
            raise ValueError("Trajectory near-duplicate filtering requires one task per input split")
        index = _TrajectoryIndex(self.dedup_similarity) if dedup_enabled else None
        with self.exclusion_writer if self.exclusion_writer else contextlib.nullcontext() as writer:
            for doc in data:
                self.stat_update(StatHints.total)
                rollouts = doc.metadata.get(self.metadata_key)
                decisions = []
                retained = []
                with self.track_time():
                    if isinstance(rollouts, list):
                        for position, result in enumerate(rollouts):
                            decision = self._decide(result, (str(doc.id), position), index)
                            decisions.append({"keep": decision.keep, **asdict(decision)})
                            if decision.keep:
                                retained.append(result)
                doc.metadata.pop("filter_provenance", None)
                doc.metadata["trajectory_quality"] = {
                    "version": 1,
                    "decisions": decisions,
                    "reason": None if isinstance(rollouts, list) and rollouts else "missing_or_empty_rollouts",
                }
                self.stat_update("retained_trajectories", value=len(retained), unit="document")
                self.stat_update("dropped_trajectories", value=len(decisions) - len(retained), unit="document")
                if retained:
                    if writer and len(retained) < len(decisions):
                        rejected = []
                        rejected_decisions = []
                        for result, decision in zip(rollouts, decisions, strict=True):
                            if not decision["keep"]:
                                rejected.append(result)
                                rejected_decisions.append(decision)
                        metadata = {
                            **doc.metadata,
                            self.metadata_key: rejected,
                            "trajectory_quality": {
                                **doc.metadata["trajectory_quality"],
                                "decisions": rejected_decisions,
                            },
                        }
                        writer.write(replace(doc, metadata=metadata), rank)
                    self.stat_update(StatHints.forwarded)
                    doc.metadata[self.metadata_key] = retained
                    doc.metadata["filter_provenance"] = {
                        "version": 1,
                        "policy": self.policy,
                        "retained": [decision for decision in decisions if decision["keep"]],
                    }
                    self.update_doc_stats(doc)
                    yield doc
                else:
                    self.stat_update(StatHints.dropped)
                    if writer:
                        writer.write(doc, rank)
