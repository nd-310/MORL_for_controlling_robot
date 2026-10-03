"""Train one CAPQL run and write its periodic Pareto fronts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from morl_baselines.multi_policy.capql.capql import CAPQL, WeightSamplerAngle

from helpers.environment import make_env, seed_everything
from helpers.io import artifact_stem, prepare_output, save_checkpoint
from training.checkpointing import capql_checkpoint
from training.config import (
    ENVIRONMENTS,
    EVAL_INTERVAL,
    LOG_DIR,
    MAX_CANDIDATES,
    MODEL_DIR,
    PERIODIC_EPISODES,
    PERIODIC_SEEDS,
    TOTAL_TIMESTEPS,
)
from training.policy_adapters import capql_candidates
from training.runtime import PeriodicEvaluator


def train(args: argparse.Namespace) -> tuple[Path, Path]:
    """Execute one isolated CAPQL run."""

    if args.total_timesteps <= 0 or args.eval_interval <= 0:
        raise ValueError("training budget and evaluation interval must be positive")
    if not 1 <= args.eval_episodes <= len(PERIODIC_SEEDS):
        raise ValueError(f"periodic episodes must be in [1, {len(PERIODIC_SEEDS)}]")
    if not 1 <= args.max_candidates <= MAX_CANDIDATES:
        raise ValueError(f"candidate count must be in [1, {MAX_CANDIDATES}]")
    seed_everything(args.seed)
    stem = artifact_stem("capql", args.seed, args.env)
    csv_path = LOG_DIR / f"{stem}.csv"
    model_path = MODEL_DIR / f"{stem}.pt"
    prepare_output(csv_path, args.overwrite)
    prepare_output(model_path, args.overwrite)

    train_env = make_env(args.env, seed=args.seed, count_steps=True)
    eval_env = make_env(args.env, seed=PERIODIC_SEEDS[0])
    agent = None
    try:
        agent = CAPQL(
            train_env,
            log=False,
            seed=args.seed,
            device=args.device,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
        )
        print(
            f"[READY] CAPQL: environments and model initialized | "
            f"seed={args.seed} | env={args.env} | device={agent.device}",
            flush=True,
        )
        evaluator = PeriodicEvaluator(
            eval_env,
            csv_path,
            args.eval_interval,
            args.total_timesteps,
            PERIODIC_SEEDS[: args.eval_episodes],
        )
        sampler = WeightSamplerAngle(agent.reward_dim, torch.pi * (22.5 / 180.0))
        observation, _ = train_env.reset(seed=args.seed)

        while agent.global_step < args.total_timesteps:
            agent.global_step += 1
            tensor_weight = sampler.sample(1).view(-1).to(agent.device)
            weight = tensor_weight.detach().cpu().numpy()
            if agent.global_step < agent.learning_starts:
                action = train_env.action_space.sample()
            else:
                with torch.no_grad():
                    action = agent.policy.get_action(
                        torch.as_tensor(observation, dtype=torch.float32, device=agent.device),
                        tensor_weight,
                    ).detach().cpu().numpy()

            next_observation, reward, terminated, truncated, _ = train_env.step(action)
            agent.replay_buffer.push(
                observation,
                action,
                weight,
                reward,
                next_observation,
                terminated,
            )
            if agent.global_step >= agent.learning_starts:
                agent.update()
            if terminated or truncated:
                observation, _ = train_env.reset()
                agent.num_episodes += 1
            else:
                observation = next_observation

            evaluator.maybe_evaluate(
                agent.global_step,
                lambda: capql_candidates(agent, args.max_candidates),
            )

        final_candidates = capql_candidates(agent, args.max_candidates)
        payload = capql_checkpoint(
            agent,
            final_candidates,
            env_id=args.env,
            training_seed=args.seed,
            timestep=int(agent.global_step),
            training_environment_steps=int(train_env.environment_steps),
            benchmark_environment_steps=int(evaluator.benchmark_steps),
            internal_evaluation_steps=0,
            config={**agent.get_config(), **vars(args)},
        )
        save_checkpoint(model_path, payload, overwrite=False)
        return csv_path, model_path
    finally:
        eval_env.close()
        train_env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--total-timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--eval-episodes", type=int, default=PERIODIC_EPISODES)
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
