"""Sequential process-isolated launcher for the MORL benchmark."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.config import (
    ALGORITHMS,
    DEFAULT_SEEDS,
    ENVIRONMENTS,
    EVAL_INTERVAL,
    MAX_CANDIDATES,
    PERIODIC_EPISODES,
    PROJECT_ROOT,
    TOTAL_TIMESTEPS,
)


TRAIN_SCRIPTS = {
    "capql": PROJECT_ROOT / "training" / "train_capql.py",
    "pgmorl": PROJECT_ROOT / "training" / "train_pgmorl.py",
    "morld": PROJECT_ROOT / "training" / "train_morld.py",
}


def build_command(algo: str, seed: int, env_id: str, args: argparse.Namespace) -> list[str]:
    """Build one child command using this interpreter."""

    command = [
        sys.executable,
        str(TRAIN_SCRIPTS[algo]),
        "--seed",
        str(seed),
        "--env",
        env_id,
        "--total-timesteps",
        str(args.total_timesteps),
        "--eval-interval",
        str(args.eval_interval),
        "--eval-episodes",
        str(args.eval_episodes),
        "--max-candidates",
        str(args.max_candidates),
        "--device",
        args.device,
    ]
    if args.overwrite:
        command.append("--overwrite")
    return command


def run_pipeline(args: argparse.Namespace) -> int:
    algorithms = ALGORITHMS if args.algo == "all" else (args.algo,)
    failures: list[tuple[str, int, str, int]] = []
    total = len(algorithms) * len(args.seeds) * len(args.env)
    run_number = 0
    for algo in algorithms:
        for seed in args.seeds:
            for env_id in args.env:
                run_number += 1
                print(f"[{run_number}/{total}] {algo}, seed={seed}, env={env_id}", flush=True)
                completed = subprocess.run(
                    build_command(algo, seed, env_id, args),
                    cwd=PROJECT_ROOT,
                    check=False,
                )
                if completed.returncode != 0:
                    failures.append((algo, seed, env_id, completed.returncode))

    if failures:
        print("Failed runs:", file=sys.stderr)
        for algo, seed, env_id, returncode in failures:
            print(
                f"  {algo}, seed={seed}, env={env_id}: exit code {returncode}",
                file=sys.stderr,
            )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=(*ALGORITHMS, "all"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--env", nargs="+", choices=ENVIRONMENTS, default=ENVIRONMENTS)
    parser.add_argument("--total-timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--eval-episodes", type=int, default=PERIODIC_EPISODES)
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(run_pipeline(build_parser().parse_args()))
