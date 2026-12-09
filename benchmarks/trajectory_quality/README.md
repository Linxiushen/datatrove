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

## Slippery transition sensitivity

From the benchmark checkout, run the same corpus-generation and learner logic with Gymnasium's slippery transitions enabled. Use the Python environment from the commands above and set the number of BLAS threads to one.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python benchmarks/trajectory_quality/slippery.py --fork . --output ../frozenlake-slippery-results
```

On Windows, set `$env:OPENBLAS_NUM_THREADS = '1'` and `$env:OMP_NUM_THREADS = '1'` in PowerShell and use `.\.venv\Scripts\python.exe` with the same script and arguments.

The run uses one ordered corpus of 504 Gymnasium episodes across 24 maps. Each fitted policy uses the same 40 disjoint maps and the same 20 seeds per map. The original generator includes intentional invalid tool arguments, and the learner fits returns using native environment calls. A move that leaves the state unchanged is counted as ineffective, including when a stochastic transition produces it.

| Training input | Trajectories | Fitted transitions | Successful episodes out of 800 |
| --- | ---: | ---: | ---: |
| Raw | 504 | 6,487 | 136 |
| Hard screening | 380 | 3,734 | 166 |
| Hard and efficiency screening | 344 | 3,029 | 162 |
| All three layers | 320 | 2,994 | 162 |

The map-aware linear learner uses a 0.99 discount. The descriptive comparison depends on the behavior policies, maps and transition dynamics. Two runs reproduced the exported files byte-for-byte. The receipt includes the implementation file hashes, consumed JSONL hashes and map-level outcomes. [Recorded run](slippery-result.json)
