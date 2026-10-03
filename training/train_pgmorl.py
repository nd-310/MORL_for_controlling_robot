"""Train one PGMORL run and write periodic Pareto fronts."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from morl_baselines.multi_policy.pgmorl.pgmorl import PGMORL

from helpers.environment import make_env, seed_everything
from helpers.io import artifact_stem, prepare_output, save_checkpoint
from training.checkpointing import pgmorl_checkpoint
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
from training.policy_adapters import pgmorl_candidates
from training.runtime import PeriodicEvaluator


def train(args: argparse.Namespace) -> tuple[Path, Path]:
    """Execute PGMORL at its natural full-population iteration boundary."""

    if args.total_timesteps <= 0 or args.eval_interval <= 0:
        raise ValueError("training budget and evaluation interval must be positive")
    if not 1 <= args.eval_episodes <= len(PERIODIC_SEEDS):
        raise ValueError(f"periodic episodes must be in [1, {len(PERIODIC_SEEDS)}]")
    if not 1 <= args.max_candidates <= MAX_CANDIDATES:
        raise ValueError(f"candidate count must be in [1, {MAX_CANDIDATES}]")
    seed_everything(args.seed)
    stem = artifact_stem("pgmorl", args.seed, args.env)
    csv_path = LOG_DIR / f"{stem}.csv"
    model_path = MODEL_DIR / f"{stem}.pt"
    prepare_output(csv_path, args.overwrite)
    prepare_output(model_path, args.overwrite)

    internal_env = make_env(args.env, seed=args.seed + 10_000, count_steps=True)
    benchmark_env = make_env(args.env, seed=PERIODIC_SEEDS[0])
    agent = None
    try:
        reference_point = ALGORITHM_REFERENCE_POINTS[args.env].copy()
        agent = PGMORL(
            env_id=args.env,
            origin=reference_point,
            num_envs=args.num_envs,
            pop_size=args.pop_size,
            warmup_iterations=args.warmup_iterations,
            steps_per_iteration=args.steps_per_iteration,
            evolutionary_iterations=args.evolutionary_iterations,
            gamma=args.gamma,
            num_minibatches=args.num_minibatches,
            update_epochs=args.update_epochs,
            seed=args.seed,
            log=False,
            device=args.device,
        )
        print(
            f"[READY] PGMORL: environments and model initialized | "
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
        iteration_size = args.steps_per_iteration * args.num_envs * args.pop_size
        max_iterations = max(1, math.ceil(args.total_timesteps / iteration_size))
        current_evaluations = [np.zeros(agent.reward_dim) for _ in agent.agents]
        agent.num_eval_weights_for_eval = args.max_candidates
        with open(os.devnull, "w", encoding="utf-8") as quiet_output:
            with contextlib.redirect_stdout(quiet_output):
                agent._PGMORL__eval_all_agents(
                    eval_env=internal_env,
                    evaluations_before_train=current_evaluations,
                    ref_point=reference_point,
                    add_to_prediction=False,
                )
            agent.start_time = time.time()

            iteration = 0
            while iteration < args.warmup_iterations and agent.global_step < args.total_timesteps:
                with contextlib.redirect_stdout(quiet_output):
                    agent._PGMORL__train_all_agents(iteration=iteration, max_iterations=max_iterations)
                iteration += 1
                evaluator.maybe_evaluate(
                    agent.global_step,
                    lambda: pgmorl_candidates(agent, args.max_candidates),
                )

            if iteration >= args.warmup_iterations and agent.global_step < args.total_timesteps:
                with contextlib.redirect_stdout(quiet_output):
                    agent._PGMORL__eval_all_agents(
                        eval_env=internal_env,
                        evaluations_before_train=current_evaluations,
                        ref_point=reference_point,
                    )

            generation = 0
            while agent.global_step < args.total_timesteps:
                generation += 1
                with contextlib.redirect_stdout(quiet_output):
                    agent._PGMORL__task_weight_selection(ref_point=reference_point)
                for _ in range(args.evolutionary_iterations):
                    if agent.global_step >= args.total_timesteps:
                        break
                    with contextlib.redirect_stdout(quiet_output):
                        agent._PGMORL__train_all_agents(iteration=iteration, max_iterations=max_iterations)
                    iteration += 1
                    evaluator.maybe_evaluate(
                        agent.global_step,
                        lambda: pgmorl_candidates(agent, args.max_candidates),
                    )
                if agent.global_step < args.total_timesteps:
                    with contextlib.redirect_stdout(quiet_output):
                        agent._PGMORL__eval_all_agents(
                            eval_env=internal_env,
                            evaluations_before_train=current_evaluations,
                            ref_point=reference_point,
                        )

        final_candidates = pgmorl_candidates(agent, args.max_candidates)
        payload = pgmorl_checkpoint(
            agent,
            final_candidates,
            env_id=args.env,
            training_seed=args.seed,
            timestep=int(agent.global_step),
            training_environment_steps=int(agent.global_step),
            benchmark_environment_steps=int(evaluator.benchmark_steps),
            internal_evaluation_steps=int(internal_env.environment_steps),
            config={**agent.get_config(), **vars(args), "completed_generations": generation},
        )
        save_checkpoint(model_path, payload, overwrite=False)
        return csv_path, model_path
    finally:
        benchmark_env.close()
        internal_env.close()
        if agent is not None and getattr(agent, "env", None) is not None:
            agent.env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--total-timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--eval-episodes", type=int, default=PERIODIC_EPISODES)
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--warmup-iterations", type=int, default=80)
    parser.add_argument("--steps-per-iteration", type=int, default=2048)
    parser.add_argument("--evolutionary-iterations", type=int, default=20)
    parser.add_argument("--num-minibatches", type=int, default=32)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
