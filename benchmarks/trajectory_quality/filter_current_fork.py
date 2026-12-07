"""Apply the exact current local DataTrove fork filter and retain provenance."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from datatrove.data import Document
from datatrove.pipeline.filters import trajectory_ablation, trajectory_quality_filter
from datatrove.pipeline.filters.trajectory_quality_filter import TrajectoryQualityFilter
from datatrove.utils import hashing, minhash
from datatrove.utils.hashes import sha1


HERE = Path.cwd()
FORK = Path(__file__).resolve().parents[2]
RAW = HERE / "raw-train.jsonl"
OUTPUT = HERE / "filtered"
POLICIES = {
    "hard": ("hard",),
    "hard_efficiency": ("hard", "efficiency"),
    "hard_efficiency_dedup": ("hard", "efficiency", "dedup"),
}
MAX_INEFFECTIVE_RATIO = 0.15
DEDUP_SIMILARITY = 0.85


def sha(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def documents(rows: list[dict]) -> list[Document]:
    return [Document(row["text"], row["id"], metadata=copy.deepcopy(row["metadata"])) for row in rows]


def group_counts(rows: list[dict]) -> dict[str, dict]:
    groups = defaultdict(Counter)
    for row in rows:
        for rollout in row["metadata"]["rollout_results"]:
            group = groups[rollout["group_id"]]
            group["trajectories"] += 1
            group["success"] += int(rollout["reward"] > 0)
            group["completed_zero"] += int(rollout["termination"] == "completed" and rollout["reward"] == 0)
            group["timeout"] += int(rollout["termination"] == "timeout")
            group["native_calls"] += rollout["native_calls"]
            group["steps"] += len(rollout["steps"])
    return {key: dict(value) for key, value in sorted(groups.items())}


def save_json(file: Path, value) -> None:
    with file.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def save_jsonl(file: Path, rows: list[dict]) -> None:
    with file.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def main() -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=FORK, text=True).strip()
    modules = {
        "src/datatrove/pipeline/filters/trajectory_quality_filter.py": trajectory_quality_filter,
        "src/datatrove/pipeline/filters/trajectory_ablation.py": trajectory_ablation,
        "src/datatrove/utils/hashing.py": hashing,
        "src/datatrove/utils/hashes/sha1.py": sha1,
        "src/datatrove/utils/minhash.py": minhash,
    }
    source_hashes = {}
    for relative, module in modules.items():
        source_file = Path(module.__file__).resolve()
        if source_file != FORK / relative:
            raise RuntimeError("Install DataTrove from this checkout using python -m pip install -e .")
        source_hashes[relative] = sha(source_file)

    OUTPUT.mkdir(exist_ok=False)
    raw_rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines()]
    shutil.copyfile(RAW, OUTPUT / "full.jsonl")
    arms = {
        "full": {
            "documents": len(raw_rows),
            "trajectories": len(raw_rows),
            "per_group_outcomes": group_counts(raw_rows),
            "jsonl_sha256": sha(OUTPUT / "full.jsonl"),
            "provenance": None,
        }
    }
    for name, layers in POLICIES.items():
        source = documents(raw_rows)
        policy = TrajectoryQualityFilter(
            max_ineffective_ratio=MAX_INEFFECTIVE_RATIO, dedup_similarity=DEDUP_SIMILARITY, enabled_layers=layers
        )
        retained = list(policy.run(iter(source)))
        retained_ids = {doc.id for doc in retained}
        rows = [{"id": doc.id, "text": doc.text, "metadata": doc.metadata} for doc in retained]
        decisions = [
            {
                "id": doc.id,
                "retained": doc.id in retained_ids,
                "trajectory_quality": doc.metadata.get("trajectory_quality"),
                "filter_provenance": doc.metadata.get("filter_provenance"),
            }
            for doc in source
        ]
        if any(not row["metadata"].get("filter_provenance") for row in rows):
            raise RuntimeError(f"Missing fork provenance in {name}")
        save_jsonl(OUTPUT / f"{name}.jsonl", rows)
        save_jsonl(OUTPUT / f"{name}.decisions.jsonl", decisions)
        status_counts = {
            layer: dict(
                Counter(decision["trajectory_quality"]["decisions"][0][layer]["status"] for decision in decisions)
            )
            for layer in ("hard", "efficiency", "dedup")
        }
        arms[name] = {
            "documents": len(rows),
            "trajectories": sum(len(row["metadata"]["rollout_results"]) for row in rows),
            "positive": sum(row["metadata"]["rollout_results"][0]["reward"] > 0 for row in rows),
            "nonpositive": sum(row["metadata"]["rollout_results"][0]["reward"] <= 0 for row in rows),
            "groups": len(group_counts(rows)),
            "per_group_outcomes": group_counts(rows),
            "status_counts": status_counts,
            "policy": policy.policy,
            "jsonl_sha256": sha(OUTPUT / f"{name}.jsonl"),
            "decisions_sha256": sha(OUTPUT / f"{name}.decisions.jsonl"),
        }
    fixture = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))
    train_groups = {record["group_id"] for record in fixture["maps"] if record["split"] == "train"}
    test_groups = {record["group_id"] for record in fixture["maps"] if record["split"] == "test"}
    if train_groups & test_groups or any(set(value["per_group_outcomes"]) != train_groups for value in arms.values()):
        raise RuntimeError("Group leakage or coverage loss")
    summary = {
        "schema_version": 2,
        "current_fork_head": head,
        "datatrove_sources_sha256": source_hashes,
        "script_sha256": sha(Path(__file__)),
        "raw_input_sha256": sha(RAW),
        "fixture_sha256": sha(HERE / "fixture.json"),
        "parameters": {"max_ineffective_ratio": MAX_INEFFECTIVE_RATIO, "dedup_similarity": DEDUP_SIMILARITY},
        "train_group_count": len(train_groups),
        "test_group_count": len(test_groups),
        "group_overlap": 0,
        "arms": arms,
    }
    save_json(OUTPUT / "filter-results.json", summary)
    print(
        json.dumps(
            {
                "fork_head": head,
                "raw": len(raw_rows),
                "arms": {
                    name: {key: value.get(key) for key in ("trajectories", "positive", "nonpositive", "groups")}
                    for name, value in arms.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
