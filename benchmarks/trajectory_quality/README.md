# Reproduce the trajectory quality benchmark

Run the benchmark from a clean checkout of this branch. The run needs Python 3.12, Git, and enough local storage for the generated JSONL and audit reports.

```sh
python -m venv .venv
.venv/bin/python -m pip install -e . gymnasium==1.2.2 numpy==2.5.5 regex==2026.12.6 PyYAML==6.0.3 orjson==3.11.5
.venv/bin/python benchmarks/trajectory_quality/run.py --output ../frozenlake-results
```

On Windows, use `.\.venv\Scripts\python.exe` in the last two commands. The output directory must be new. The run generates 504 training episodes locally. DataTrove reads the generated JSONL, screens the traces, and writes and reads back each of the three screened datasets using its JSONL pipeline blocks. The same offline return learner consumes the exported files and the raw baseline and evaluates the fitted policies on separate FrozenLake maps.

Inspect `filtered/filter-results.json` for retention and per-map counts, `learning/learning-results.json` for the first holdout, and `replication/replication-results.json` for the 40-map replication. The final `artifact-audit.json` checks source bindings, input and output hashes, decision alignment, and map disjointness.

`filtered/paired-ablation.json` uses `TrajectoryQualityFilter.from_yaml` to load `trajectory_policy.yaml`. It compares each layer on the same raw input, with the other two layers active. All three layers together retain 220 episodes. Disabling hard screening, efficiency screening, or deduplication retains 309, 272, or 291 episodes, respectively. The report includes retention changes, status counts, score histograms, and reasons for missing scores. The learner runs on the four cumulative training inputs described above.

The experiment uses deterministic 4×4 maps and supplies local tile features alongside the native state. The initial eight-map greedy result was 4 of 8 for every arm. On 40 new maps, the efficiency-filtered arms reached 30 of 40, compared with 27 of 40 for the raw and hard-filtered arms. The paired test gave a two-sided p value of 0.25. Deduplication reduced the fitted transitions from 2,329 to 2,010 after efficiency filtering.
