# Reproduce the trajectory quality benchmark

Run the benchmark from a clean checkout of this branch. The run needs Python 3.12, Git, and enough local storage for the generated JSONL and audit reports.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e . gymnasium==1.2.2 numpy==2.5.5
python benchmarks/trajectory_quality/run.py --output ../frozenlake-results
```

On Windows, use `\.venv\Scripts\python.exe` for installation and execution after creating the virtual environment. The output directory must be new. The run generates the 504 training episodes locally, writes the four filtered training inputs and their decisions, trains the same offline return learner for each input, and evaluates the fitted policies on separate FrozenLake maps.

Inspect `filtered/filter-results.json` for retention and per-map counts, `learning/learning-results.json` for the first holdout, and `replication/replication-results.json` for the 40-map replication. The final `artifact-audit.json` checks source bindings, input and output hashes, decision alignment, and map disjointness.

The experiment uses deterministic 4×4 maps and supplies local tile features alongside the native state. The initial eight-map greedy result was 4 of 8 for every arm. On 40 new maps, the efficiency-filtered arms reached 30 of 40, compared with 27 of 40 for the raw and hard-filtered arms. The paired test gave a two-sided p value of 0.25. Deduplication reduced the fitted transitions from 2,329 to 2,010 after efficiency filtering.
