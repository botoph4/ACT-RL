from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Franka ACT-RL with RECAP value conditioning and GRPO chunk refinement."""


import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from run_franka_act_rl import CHUNK, EXEC, LATENT, evaluate, set_seed, train_act
from src.franka_pick_env import (
    FrankaConfig,
    FrankaVectorEnv,
    generate_franka_demos,
    obs_dim,
)
from src.recap_grpo import AdvantageConditionedChunkActor, RecapGRPOTrainer


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", type=int, default=300)
    parser.add_argument("--bc-epochs", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--n-envs", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--group-rollout-chunks", type=int, default=2)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--value-epochs", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-std", type=float, default=0.003)
    parser.add_argument("--max-deviation", type=float, default=0.003)
    parser.add_argument("--actor-lr", type=float, default=1e-6)
    parser.add_argument("--value-lr", type=float, default=1e-4)
    parser.add_argument("--critic-warmup", type=int, default=10)
    parser.add_argument("--behavior-weight", type=float, default=1.0)
    parser.add_argument("--no-recap", action="store_true")
    parser.add_argument("--no-grpo", action="store_true")
    parser.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=None,
        help="write live TensorBoard scalars here (requires the tensorboard package)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/franka/recap_grpo",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = "cpu"
    cfg = FrankaConfig(cube_x_range=(0.56, 0.66), cube_y_range=(0.03, 0.10))

    print("generating Franka demonstrations...")
    started = time.time()
    obs, chunks, progress = generate_franka_demos(
        n_episodes=args.demos,
        chunk_size=CHUNK,
        seed=args.seed,
        cfg=cfg,
    )
    print(f"demos: {obs.shape}, chunks: {chunks.shape}, time: {time.time() - started:.1f}s")

    print("training ACT + progress head...")
    act, progress_head, history = train_act(
        obs,
        chunks,
        progress,
        device=device,
        epochs=args.bc_epochs,
    )
    baseline = evaluate(
        lambda observation: act.decode(
            observation,
            torch.zeros(
                observation.shape[0],
                LATENT,
                device=observation.device,
            ),
        ),
        progress_head,
        device=device,
        n_episodes=args.eval_episodes,
        cfg=cfg,
    )
    print("baseline ACT:", baseline)

    act.eval()
    for parameter in act.parameters():
        parameter.requires_grad_(False)

    def reference_mean(observation: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            latent = torch.zeros(
                observation.shape[0],
                LATENT,
                device=observation.device,
            )
            return act.decode(observation, latent)

    actor = AdvantageConditionedChunkActor(
        act,
        init_std=args.init_std,
        ref_mean_fn=reference_mean,
        max_deviation=args.max_deviation,
    )
    env = FrankaVectorEnv(n_envs=args.n_envs, config=cfg, seed=2000 + args.seed)
    trainer = RecapGRPOTrainer(
        actor=actor,
        env=env,
        ref_mean_fn=reference_mean,
        critic_obs_dim=obs_dim(),
        device=device,
        chunk_steps=EXEC,
        horizon=args.horizon,
        actor_lr=args.actor_lr,
        value_lr=args.value_lr,
        behavior_loss_weight=args.behavior_weight,
        replay_capacity=200_000,
    )
    demo_count = trainer.add_demonstrations(
        obs,
        chunks,
        advantage_class=trainer.actor.neutral_advantage_class,
    )
    print(f"seeded replay with {demo_count} demonstration chunks")

    writer = None
    if args.tensorboard_dir is not None:
        from torch.utils.tensorboard import SummaryWriter

        args.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(args.tensorboard_dir))
        print(f"TensorBoard logdir: {args.tensorboard_dir}")

    rollout_history: list[dict[str, float]] = []
    started = time.time()
    for iteration in range(args.iterations):
        warmup = iteration < args.critic_warmup
        stats = trainer.train_step(
            value_epochs=args.value_epochs,
            recap_epochs=1,
            grpo_epochs=args.grpo_epochs,
            batch_size=256,
            group_size=args.group_size,
            group_rollout_chunks=args.group_rollout_chunks,
            use_recap=(not args.no_recap) and not warmup,
            use_grpo=(not args.no_grpo) and not warmup,
        )
        stats["train_success_rate"] = float(env.success_rate)
        stats["episodes"] = float(env.episodes)
        rollout_history.append(stats)
        if writer is not None:
            for key, value in stats.items():
                writer.add_scalar(f"train/{key}", float(value), iteration)
            elapsed = time.time() - started
            writer.add_scalar("time/elapsed_s", elapsed, iteration)
            writer.add_scalar(
                "time/eta_s",
                elapsed / (iteration + 1) * max(0, args.iterations - iteration - 1),
                iteration,
            )
            writer.flush()
        if iteration % 5 == 0 or iteration == args.iterations - 1:
            print(
                f"iteration {iteration}: reward={stats['mean_reward']:.4f} "
                f"value={stats['value_loss']:.4f} "
                f"recap={stats.get('recap_action_loss', 0.0):.4f} "
                f"grpo={stats.get('grpo_policy_loss', 0.0):.4f} "
                f"success={stats['train_success_rate']:.3f} "
                f"episodes={int(stats['episodes'])} "
                f"({time.time() - started:.1f}s)"
            )

    final = evaluate(
        lambda observation: actor.mean(
            observation,
            actor.positive_advantage_class,
        ),
        progress_head,
        device=device,
        n_episodes=args.eval_episodes,
        cfg=cfg,
    )
    print("RECAP+GRPO ACT:", final)

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "act": act.state_dict(),
            "actor": actor.state_dict(),
            "progress_head": progress_head.state_dict(),
            "chunk_size": CHUNK,
            "exec_horizon": EXEC,
            "positive_advantage_class": actor.positive_advantage_class,
            "max_deviation": args.max_deviation,
        },
        args.output / "checkpoint.pt",
    )
    metrics = {
        "device": device,
        "seed": args.seed,
        "config": vars(args) | {"output": str(args.output)},
        "demos_in_replay": demo_count,
        "baseline_act": baseline,
        "recap_grpo_act": final,
        "act_training_final": {
            key: values[-1] for key, values in history.items() if values
        },
        "rl_history": rollout_history,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False)
    )
    if writer is not None:
        writer.close()
    print("wrote", args.output / "metrics.json")


if __name__ == "__main__":
    main()
