"""Train one MORL/D run with MOSAC, weighted-sum scalarisation and SER."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morl_baselines.multi_policy.morld.morld import MORLD

from helpers.environment import make_env, seed_everything
from helpers.io import artifact_stem, prepare_output, save_checkpoint
from training.checkpointing import morld_checkpoint
from training.config import (
    ALGORITHM_REFERENCE_POINTS,
    ENVIRONMENTS,
    EVAL_INTERVAL,
    LOG_DIR,
    MAX_CANDIDATES,
    MODEL_DIR,
    PERIODIC_EPISODES,
    PERIODIC_SEEDS,
    TOTAL_TIMESTEPS,
)
from training.policy_adapters import morld_candidates
from training.runtime import PeriodicEvaluator


def train(args: argparse.Namespace) -> tuple[Path, Path]:
    """Execute one isolated MORL/D run."""

    if args.total_timesteps <= 0 or args.eval_interval <= 0:
        raise ValueError("training budget and evaluation interval must be positive")
    if not 1 <= args.eval_episodes <= len(PERIODIC_SEEDS):
        raise ValueError(f"periodic episodes must be in [1, {len(PERIODIC_SEEDS)}]")
    if not 1 <= args.max_candidates <= MAX_CANDIDATES:
        raise ValueError(f"candidate count must be in [1, {MAX_CANDIDATES}]")
    seed_everything(args.seed)
    stem = artifact_stem("morld", args.seed, args.env)
    csv_path = LOG_DIR / f"{stem}.csv"
    model_path = MODEL_DIR / f"{stem}.pt"
    prepare_output(csv_path, args.overwrite)
    prepare_output(model_path, args.overwrite)

    train_env = make_env(args.env, seed=args.seed, count_steps=True)
    internal_env = make_env(args.env, seed=args.seed + 10_000, count_steps=True)
    benchmark_env = make_env(args.env, seed=PERIODIC_SEEDS[0])
    try:
        agent = MORLD(
            train_env,
            scalarization_method="ws",
            evaluation_mode="ser",
            policy_name="MOSAC",
            gamma=args.gamma,
            pop_size=args.pop_size,
            exchange_every=args.exchange_every,
            update_passes=args.update_passes,
            seed=args.seed,
            log=False,
            device=args.device,
            policy_args={
                "device": args.device,
                "learning_starts": args.learning_starts,
                "batch_size": args.batch_size,
                "buffer_size": args.buffer_size,
            },
        )
        print(
            f"[READY] MORL/D: environments and model initialized | "
            f"seed={args.seed} | env={args.env} | device={agent.device}",
            flush=True,
        )
        evaluator = PeriodicEvaluator(
            benchmark_env,
            csv_path,
            args.eval_interval,
            args.total_timesteps,
            PERIODIC_SEEDS[: args.eval_episodes],
        )
        start_time = time.time()
        with open(os.devnull, "w", encoding="utf-8") as quiet_output:
            with contextlib.redirect_stdout(quiet_output):
                agent._MORLD__eval_all_policies(
                    internal_env,
                    args.internal_eval_episodes,
                    args.max_candidates,
                    ALGORITHM_REFERENCE_POINTS[args.env],
                )

            while agent.global_step < args.total_timesteps:
                policy = agent._MORLD__select_candidate()
                remaining = args.total_timesteps - agent.global_step
                training_chunk = min(args.exchange_every, remaining)
                policy.wrapped.train(training_chunk, eval_env=None, start_time=start_time)
                agent.global_step += training_chunk
                for population_policy in agent.population:
                    population_policy.wrapped.global_step = agent.global_step
                with contextlib.redirect_stdout(quiet_output):
                    agent._MORLD__update_others(policy)
                    evaluations = agent._MORLD__eval_all_policies(
                        internal_env,
                        args.internal_eval_episodes,
                        args.max_candidates,
                        ALGORITHM_REFERENCE_POINTS[args.env],
                    )
                    agent._MORLD__share(policy)
                    agent._MORLD__adapt_weights(evaluations)
                    agent._MORLD__adapt_ref_point()
                evaluator.maybe_evaluate(
                    agent.global_step,
                    lambda: morld_candidates(agent, args.max_candidates),
                )

        final_candidates = morld_candidates(agent, args.max_candidates)
        payload = morld_checkpoint(
            agent,
            final_candidates,
            env_id=args.env,
            training_seed=args.seed,
            timestep=int(agent.global_step),
            training_environment_steps=int(train_env.environment_steps),
            benchmark_environment_steps=int(evaluator.benchmark_steps),
            internal_evaluation_steps=int(internal_env.environment_steps),
            config={**agent.get_config(), **vars(args)},
        )
        save_checkpoint(model_path, payload, overwrite=False)
        return csv_path, model_path
    finally:
        benchmark_env.close()
        internal_env.close()
        train_env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--total-timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--eval-episodes", type=int, default=PERIODIC_EPISODES)
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--exchange-every", type=int, default=40_000)
    parser.add_argument("--internal-eval-episodes", type=int, default=5)
    parser.add_argument("--update-passes", type=int, default=10)
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
