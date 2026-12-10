# FrozenLake trajectory quality replay

Run a CPU benchmark from DataTrove's `InferenceRunner` through trajectory screening and offline learning. The rollouts execute Gymnasium FrozenLake-v1 transitions on 24 training maps and use fixed behavior policies. DataTrove's local DummyServer exercises the HTTP and SQLite request-cache paths. The experiment evaluates fitted policies on eight separate maps with 50 matching evaluation seeds per map.

## Run on Linux

Use Python 3.12 and uv from the checkout root. The runtime uses loopback HTTP and a CPU learner.

```sh
uv venv --python 3.12
uv pip install -e . -r benchmarks/trajectory_quality/requirements.txt
uv pip check
OPENBLAS_NUM_THREADS=1 .venv/bin/python benchmarks/trajectory_quality/validate.py replay-output
```

Give each run a fresh output directory. The command writes `receipt.json`, the input maps and prompts, raw checkpointed shards, retained and excluded JSONL, layer ablations, fitted coefficients, and per-episode evaluation results. The receipt records the exact JSONL SHA-256 read by each fit.

## Reference run

The reference run used Python 3.12.16, Gymnasium 1.2.2 and NumPy 2.2.6. An injected callback failure occurred after the 12th response had been cached. At that point one chunk was complete and three episodes were checkpointed in the next chunk. The resumed run performed 493 callbacks and made 492 HTTP requests. It produced 63 shards that matched the uninterrupted run byte for byte. Replaying the completed checkpoint added zero callbacks and HTTP requests.

| Policy | Retained trajectories | Native training transitions | Held-out successes |
| --- | ---: | ---: | ---: |
| Unfiltered | 504 | 4,466 | 202/400 |
| Hard checks | 415 | 3,490 | 202/400 |
| Hard checks and efficiency | 291 | 2,329 | 202/400 |
| Hard checks, efficiency and deduplication | 220 | 2,010 | 230/400 |

In a same-batch ablation of the full policy, disabling hard checks, efficiency, or deduplication retained 309, 272, or 291 trajectories, respectively. The CPU learner fits ridge regression to discounted Monte Carlo returns with fixed `gamma=0.95`. The 28 extra successful evaluations for the full policy came from two of the eight held-out maps. The result characterizes these maps, scripted behavior policies, filtering thresholds, and this learner.
