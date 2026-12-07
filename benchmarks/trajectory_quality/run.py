"""Run the FrozenLake benchmark and validate the resulting artifacts."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


STAGES = (
    "generate.py",
    "filter_current_fork.py",
    "paired_ablation.py",
    "train_eval.py",
    "analyze_results.py",
    "replicate.py",
    "analyze_replication.py",
    "audit_artifacts.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory for benchmark artifacts")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True)
    scripts = Path(__file__).resolve().parent
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for stage in STAGES:
        subprocess.run([sys.executable, str(scripts / stage)], cwd=output, env=environment, check=True)


if __name__ == "__main__":
    main()
