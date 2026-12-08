"""Independently cross-check frozen FrozenLake evidence and source bindings."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


HERE = Path.cwd()
SCRIPTS = Path(__file__).resolve().parent
FORK = SCRIPTS.parents[1]
ARMS = ("full", "hard", "hard_efficiency", "hard_efficiency_dedup")
DATATROVE_SOURCES = (
    "src/datatrove/pipeline/filters/trajectory_quality_filter.py",
    "src/datatrove/pipeline/filters/trajectory_ablation.py",
    "src/datatrove/pipeline/readers/base.py",
    "src/datatrove/pipeline/readers/jsonl.py",
    "src/datatrove/pipeline/writers/disk_base.py",
    "src/datatrove/pipeline/writers/jsonl.py",
    "src/datatrove/utils/hashing.py",
    "src/datatrove/utils/hashes/sha1.py",
    "src/datatrove/utils/minhash.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_value(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def require(name: str, condition: bool, checks: dict) -> None:
    checks[name] = bool(condition)
    if not condition:
        raise ValueError(name)


def main() -> None:
    generation = json_value(HERE / "generation-manifest.json")
    filtering = json_value(HERE / "filtered/filter-results.json")
    ablation = json_value(HERE / "filtered/paired-ablation.json")
    learning = json_value(HERE / "learning/learning-results.json")
    replication = json_value(HERE / "replication/replication-results.json")
    initial_analysis = json_value(HERE / "learning/paired-analysis.json")
    replication_analysis = json_value(HERE / "replication/replication-analysis.json")
    checks = {}
    require(
        "raw_matches_generation",
        sha(HERE / "raw-train.jsonl") == generation["files_sha256"]["raw-train.jsonl"],
        checks,
    )
    require(
        "fixture_matches_generation", sha(HERE / "fixture.json") == generation["files_sha256"]["fixture.json"], checks
    )
    require("generation_script_hash", generation["script_sha256"] == sha(SCRIPTS / "generate.py"), checks)
    require("raw_matches_filter", sha(HERE / "raw-train.jsonl") == filtering["raw_input_sha256"], checks)
    require("fixture_matches_filter", sha(HERE / "fixture.json") == filtering["fixture_sha256"], checks)
    require("filter_script_hash", filtering["script_sha256"] == sha(SCRIPTS / "filter_current_fork.py"), checks)
    fork_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=FORK, text=True).strip()
    require("fork_head_matches_filter", fork_head == filtering["current_fork_head"], checks)
    require(
        "datatrove_source_hashes",
        filtering["datatrove_sources_sha256"] == {source: sha(FORK / source) for source in DATATROVE_SOURCES},
        checks,
    )
    raw = jsonl(HERE / "raw-train.jsonl")
    raw_ids = {row["id"] for row in raw}
    require("raw_count_and_unique_ids", len(raw) == 504 and len(raw_ids) == 504, checks)
    require(
        "paired_ablation_source_hashes",
        ablation["raw_input_sha256"] == filtering["raw_input_sha256"]
        and ablation["filter_results_sha256"] == sha(HERE / "filtered/filter-results.json")
        and ablation["policy_sha256"] == sha(SCRIPTS / "trajectory_policy.yaml")
        and ablation["script_sha256"] == sha(SCRIPTS / "paired_ablation.py"),
        checks,
    )
    full_policy_arm = filtering["arms"]["hard_efficiency_dedup"]
    require("paired_ablation_yaml_matches_filter_policy", ablation["policy"] == full_policy_arm["policy"], checks)
    comparisons = ablation["comparisons"]
    require(
        "paired_ablation_same_input_and_enabled_result",
        set(comparisons) == {"hard", "efficiency", "dedup"}
        and all(
            result["enabled"]["input_trajectories"] == result["disabled"]["input_trajectories"] == len(raw)
            and result["enabled"]["retained_trajectories"] == full_policy_arm["trajectories"]
            and result["enabled"]["retained_trajectories"] - result["disabled"]["retained_trajectories"]
            == result["only_enabled"] - result["only_disabled"]
            for result in comparisons.values()
        ),
        checks,
    )
    require(
        "paired_ablation_dedup_off_matches_learner_arm",
        comparisons["dedup"]["disabled"]["retained_trajectories"]
        == learning["datasets"]["hard_efficiency"]["trajectories"],
        checks,
    )
    for arm in ARMS:
        path = HERE / "filtered" / f"{arm}.jsonl"
        rows = jsonl(path)
        ids = {row["id"] for row in rows}
        require(f"{arm}_file_hash", sha(path) == filtering["arms"][arm]["jsonl_sha256"], checks)
        require(
            f"{arm}_row_count_and_unique_ids",
            len(rows) == filtering["arms"][arm]["trajectories"] and len(ids) == len(rows) and ids <= raw_ids,
            checks,
        )
        require(f"{arm}_learner_input_hash", sha(path) == learning["datasets"][arm]["jsonl_sha256"], checks)
        if arm != "full":
            require(f"{arm}_native_jsonl_roundtrip", filtering["arms"][arm]["native_jsonl_roundtrip_verified"], checks)
            decisions_file = HERE / "filtered" / f"{arm}.decisions.jsonl"
            decisions = jsonl(decisions_file)
            retained_decisions = {row["id"]: row for row in decisions if row["retained"]}
            require(f"{arm}_decisions_hash", sha(decisions_file) == filtering["arms"][arm]["decisions_sha256"], checks)
            require(
                f"{arm}_decisions_reconstruct_output",
                len(decisions) == len(raw)
                and {row["id"] for row in decisions} == raw_ids
                and retained_decisions.keys() == ids
                and all(row["retained"] == row["trajectory_quality"]["decisions"][0]["keep"] for row in decisions),
                checks,
            )
            require(
                f"{arm}_retained_provenance_matches_decisions",
                all(
                    row["metadata"][key] == retained_decisions[row["id"]][key]
                    for row in rows
                    for key in ("trajectory_quality", "filter_provenance")
                ),
                checks,
            )
    require("learner_fixture_hash", learning["sources"]["fixture_sha256"] == sha(HERE / "fixture.json"), checks)
    require(
        "learner_filter_hash",
        learning["sources"]["filter_results_sha256"] == sha(HERE / "filtered/filter-results.json"),
        checks,
    )
    require("learner_script_hash", learning["sources"]["script_sha256"] == sha(SCRIPTS / "train_eval.py"), checks)
    require(
        "replication_model_hash",
        replication["learning_results_sha256"] == sha(HERE / "learning/learning-results.json"),
        checks,
    )
    require(
        "replication_fixture_hash",
        replication["replication_fixture_sha256"] == sha(HERE / "replication/replication-fixture.json"),
        checks,
    )
    require("replication_script_hash", replication["script_sha256"] == sha(SCRIPTS / "replicate.py"), checks)
    old_map_ids = {record["group_id"] for record in json_value(HERE / "fixture.json")["maps"]}
    new_maps = json_value(HERE / "replication/replication-fixture.json")["maps"]
    new_map_ids = {record["group_id"] for record in new_maps}
    require(
        "replication_map_disjointness",
        len(new_maps) == 40 and len(new_map_ids) == 40 and old_map_ids.isdisjoint(new_map_ids),
        checks,
    )
    require(
        "initial_analysis_source_hashes",
        initial_analysis["source_sha256"] == sha(HERE / "learning/learning-results.json")
        and initial_analysis["eval_episodes_sha256"] == sha(HERE / "learning/eval-episodes.jsonl"),
        checks,
    )
    require(
        "replication_analysis_source_hashes",
        replication_analysis["result_sha256"] == sha(HERE / "replication/replication-results.json")
        and replication_analysis["episodes_sha256"] == sha(HERE / "replication/replication-episodes.jsonl"),
        checks,
    )
    receipt = {
        "schema_version": 1,
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "fork_head": fork_head,
        "checks": checks,
        "passed": sum(checks.values()),
        "failed": len(checks) - sum(checks.values()),
    }
    with (HERE / "artifact-audit.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({"passed": receipt["passed"], "failed": receipt["failed"], "fork_head": fork_head}, indent=2))


if __name__ == "__main__":
    main()
