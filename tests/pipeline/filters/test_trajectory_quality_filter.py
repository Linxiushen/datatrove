import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest

from datatrove.data import Document
from datatrove.pipeline.filters import TrajectoryQualityFilter
from datatrove.pipeline.inference.types import GenerateFunction
from datatrove.pipeline.readers.jsonl import JsonlReader
from datatrove.pipeline.writers.jsonl import JsonlWriter


def _step(tool: str, *, status: str = "ok", value: int = 1) -> dict:
    return {"tool": tool, "arguments": {"value": value}, "status": status}


def _trace(steps: list[dict], *, group: str = "grid/train", reward: float = 1, termination: str = "completed") -> dict:
    return {"group_id": group, "reward": reward, "termination": termination, "steps": steps}


def _document(document_id: str, *rollouts: object) -> Document:
    return Document(
        text="Find the target in a toy grid.", id=document_id, metadata={"rollout_results": list(rollouts)}
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_rejects_malformed_and_timed_out_rollouts_without_losing_valid_siblings() -> None:
    first = _trace([_step("move")])
    second = _trace([_step("stop")])
    malformed = _trace([{"tool": "move", "arguments": "not a mapping", "status": "ok"}])
    doc = _document("mixed", malformed, first, _trace([], termination="timeout"), second)

    assert list(TrajectoryQualityFilter().run(iter([doc]))) == [doc]
    assert doc.metadata["rollout_results"] == [first, second]
    decisions = doc.metadata["trajectory_quality"]["decisions"]
    assert [decision["source_index"] for decision in decisions] == [0, 1, 2, 3]
    assert [decision["keep"] for decision in decisions] == [False, True, False, True]
    assert [decision["hard"]["reason"] for decision in decisions] == ["invalid_arguments", None, "timeout", None]
    assert decisions[0]["efficiency"]["status"] == "skipped"
    assert decisions[2]["dedup"]["status"] == "skipped"


def test_efficiency_drops_unproductive_positive_trace_and_retains_nonpositive_outcomes() -> None:
    steps = [_step("move", status="ineffective"), _step("move", status="ineffective"), _step("stop")]
    zero = _trace(steps, reward=0)
    negative = _trace(steps, reward=-1)
    boundary = _trace([_step("move", status="ineffective"), _step("stop")])
    doc = _document("rewards", _trace(steps), zero, negative, boundary)
    filter_step = TrajectoryQualityFilter(max_ineffective_ratio=0.5)

    assert list(filter_step.run(iter([doc]))) == [doc]
    assert doc.metadata["rollout_results"] == [zero, negative, boundary]
    decisions = doc.metadata["trajectory_quality"]["decisions"]
    efficiency = [decision["efficiency"] for decision in decisions]
    assert [layer["status"] for layer in efficiency] == ["dropped", "skipped", "skipped", "passed"]
    assert [layer["reason"] for layer in efficiency] == [
        "ineffective_ratio",
        "nonpositive_reward",
        "nonpositive_reward",
        None,
    ]
    assert [layer["score"] for layer in efficiency] == [2 / 3, 2 / 3, 2 / 3, 0.5]


def test_keeps_first_exact_and_near_duplicate_representative_per_scope() -> None:
    actions = [_step("move", value=i) for i in range(18)] + [_step("stop")]
    original = _document("original", _trace(actions))
    exact = _document("exact", _trace(deepcopy(actions)))
    near_actions = [*actions[:4], _step("look"), *actions[4:]]
    near = _document("near", _trace(near_actions))
    other_group = _document("other-group", _trace(actions, group="grid/test"))
    other_reward = _document("other-reward", _trace(actions, reward=0))
    other_final_action = _document("other-final-action", _trace([*actions[:-1], _step("wait")]))
    docs = [original, exact, near, other_group, other_reward, other_final_action]

    result = list(TrajectoryQualityFilter(dedup_similarity=0.8).run(iter(docs)))

    assert [doc.id for doc in result] == ["original", "other-group", "other-reward", "other-final-action"]
    exact_decision = exact.metadata["trajectory_quality"]["decisions"][0]
    near_decision = near.metadata["trajectory_quality"]["decisions"][0]
    assert exact_decision["duplicate_of"] == ("original", 0)
    assert exact_decision["dedup"]["score"] == 1
    assert near_decision["duplicate_of"] == ("original", 0)
    assert near_decision["dedup"]["score"] == pytest.approx(19 / 22)


def test_dedup_resets_between_runs_and_rejects_parallel_tasks() -> None:
    filter_step = TrajectoryQualityFilter(dedup_similarity=1.0)
    trace = _trace([_step("stop")])

    for _ in range(2):
        first = _document("first", trace)
        duplicate = _document("duplicate", trace)
        assert list(filter_step.run(iter([first, duplicate]))) == [first]
    with pytest.raises(ValueError, match="requires one task"):
        list(filter_step.run(iter([_document("parallel", trace)]), rank=0, world_size=2))

    parallel = _document("parallel", trace)
    assert list(TrajectoryQualityFilter().run(iter([parallel]), rank=1, world_size=2)) == [parallel]


def test_dedup_uses_supplied_environment_observations() -> None:
    first = _document("original", _trace([{**_step("move"), "observation": {"cell": 1}}, _step("stop")]))
    different = _document("other", _trace([{**_step("move"), "observation": {"cell": 2}}, _step("stop")]))
    duplicate = _document("duplicate", deepcopy(first.metadata["rollout_results"][0]))

    rows = list(TrajectoryQualityFilter(dedup_similarity=0.8).run(iter([first, different, duplicate])))
    assert rows == [first, different]
    assert duplicate.metadata["trajectory_quality"]["decisions"][0]["duplicate_of"] == ("original", 0)


def test_exclusion_writes_raw_rollouts_for_fully_dropped_document(tmp_path: Path) -> None:
    raw = [_trace([], termination="timeout"), {"raw": "unstructured"}]
    rejected = _document("reject", *raw)
    kept = _document("keep", _trace([_step("stop")]))
    writer = JsonlWriter(str(tmp_path), output_filename="excluded-${rank}.jsonl", compression=None)
    filter_step = TrajectoryQualityFilter(exclusion_writer=writer)

    assert list(filter_step.run(iter([rejected, kept]))) == [kept]
    rows = _read_jsonl(tmp_path / "excluded-00000.jsonl")
    assert [row["id"] for row in rows] == ["reject"]
    assert rows[0]["metadata"]["rollout_results"] == raw
    decisions = rows[0]["metadata"]["trajectory_quality"]["decisions"]
    assert [decision["hard"]["reason"] for decision in decisions] == ["timeout", "missing_termination"]


def test_exclusion_writes_rejected_rollouts_from_partially_retained_documents(tmp_path: Path) -> None:
    first = _trace([_step("lookup")])
    timeout = {**_trace([], termination="timeout"), "attempt_id": "attempt-1"}
    last = _trace([_step("stop")])
    doc = _document("mixed", first, timeout, last)
    writer = JsonlWriter(str(tmp_path), output_filename="excluded-${rank}.jsonl", compression=None)

    assert list(TrajectoryQualityFilter(exclusion_writer=writer).run(iter([doc]))) == [doc]
    assert doc.metadata["rollout_results"] == [first, last]
    assert len(doc.metadata["trajectory_quality"]["decisions"]) == 3
    (excluded,) = _read_jsonl(tmp_path / "excluded-00000.jsonl")
    assert excluded["id"] == doc.id
    assert excluded["metadata"]["rollout_results"] == [timeout]
    (decision,) = excluded["metadata"]["trajectory_quality"]["decisions"]
    assert decision["source_index"] == 1
    assert decision["hard"]["reason"] == "timeout"


def test_dedup_records_missing_candidates_without_imputing_similarity() -> None:
    doc = _document("first", _trace([_step("lookup")]))
    assert list(TrajectoryQualityFilter(dedup_similarity=0.85).run(iter([doc]))) == [doc]
    (decision,) = doc.metadata["trajectory_quality"]["decisions"]
    assert decision["dedup"] == {"status": "passed", "reason": "no_candidate", "score": None}


def test_dummy_inference_checkpoint_jsonl_can_feed_trajectory_filter(tmp_path: Path) -> None:
    pytest.importorskip("fcntl", reason="InferenceRunner imports the POSIX vLLM compilation lock")
    from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner

    output_dir = tmp_path / "generated"
    checkpoint_dir = tmp_path / "checkpoints"
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "prompts.jsonl").write_text(
        '{"id":"keep","text":"Stop on the target square."}\n{"id":"timeout","text":"Move until time runs out."}\n',
        encoding="utf-8",
    )
    generated_ids = []

    async def rollout(document: Document, generate: GenerateFunction) -> dict:
        result = await generate({"messages": [{"role": "user", "content": document.text}]})
        assert result.finish_reason == "stop"
        assert "dummy text content" in result.text
        assert result.usage["completion_tokens"] == 100
        generated_ids.append(document.id)
        termination = "completed" if document.id == "keep" else "timeout"
        return _trace([_step("stop")], termination=termination)

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="dummy-model",
        model_max_context=2048,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    def make_runner() -> InferenceRunner:
        return InferenceRunner(
            rollout_fn=rollout,
            config=config,
            output_writer=JsonlWriter(
                str(output_dir),
                output_filename="${rank}_chunk_${chunk_index}.jsonl",
                compression=None,
            ),
            records_per_chunk=1,
            checkpoints_local_dir=str(checkpoint_dir),
        )

    asyncio.run(make_runner().run_async(JsonlReader(str(input_dir)).run(), rank=0))
    assert generated_ids == ["keep", "timeout"]
    assert (checkpoint_dir / "last_chunk" / "00000.txt").read_text().strip() == "1"
    raw_files = sorted(output_dir.glob("*.jsonl"))
    assert [row["id"] for file in raw_files for row in _read_jsonl(file)] == ["keep", "timeout"]
    original_output = [file.read_bytes() for file in raw_files]

    asyncio.run(make_runner().run_async(JsonlReader(str(input_dir)).run(), rank=0))
    assert generated_ids == ["keep", "timeout"]
    assert [file.read_bytes() for file in raw_files] == original_output

    training_dir = tmp_path / "training"
    rejected_dir = tmp_path / "rejected"
    exclusion_writer = JsonlWriter(str(rejected_dir))
    reader = JsonlReader(str(output_dir))
    screening = TrajectoryQualityFilter(exclusion_writer=exclusion_writer)
    (written,) = JsonlWriter(str(training_dir)).run(screening.run(reader.run()))

    (retained,) = JsonlReader(str(training_dir)).run()
    assert written.id == retained.id == "keep"
    assert retained.metadata["rollout_results"] == [_trace([_step("stop")])]
    assert retained.metadata["trajectory_quality"]["decisions"][0]["keep"] is True

    (rejected,) = JsonlReader(str(rejected_dir)).run()
    assert rejected.id == "timeout"
    assert rejected.metadata["rollout_results"] == [_trace([_step("stop")], termination="timeout")]
    assert rejected.metadata["trajectory_quality"]["decisions"][0]["hard"]["reason"] == "timeout"
