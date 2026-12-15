#!/usr/bin/env python3
"""Train ACT-RL for full three-block stacking from a LeRobot 0.7 dataset.

The script reads ``observation.state`` (joints), ``observation.images.wrist``,
``observation.environment_state`` and ``observation.progress`` from the
recorded dataset, then runs:

1. wrist-image LeRobot ACT behavior cloning;
2. supervised 0-1 progress-head training;
3. deterministic ACT baseline evaluation in MuJoCo;
4. chunk-level PPO post-training around the frozen BC policy;
5. deterministic ACT-RL evaluation with speed, smoothness, and progress metrics.

Run::

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline --project /path/to/lerobot-v0.7 --with mujoco \
        python scripts/run_franka_stack_lerobot_rl.py \
        --dataset results/franka/stack_lerobot/dataset \
        --output results/franka/stack_lerobot/rl
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.policies.act.modeling_act import ACTPolicy
from src.franka_stack_env import StackConfig
from src.lerobot_stack_act import (
    ACTION_DIM,
    CHUNK,
    ENV_STATE_DIM,
    EXEC,
    ROBOT_STATE_DIM,
    LeRobotWristChunkActor,
    build_stack_act_config,
    evaluate_progress_head,
    load_stack_dataset,
    make_reference_mean,
    train_bc,
    train_progress_head,
)
from src.lerobot_stack_eval import evaluate_policy, selection_score
from src.stack_rl import FrankaStackWristVectorEnv, StackPPOTrainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rl_config_from_args(args: argparse.Namespace) -> StackConfig:
    return StackConfig(
        randomize=args.randomize,
        reward_time=args.reward_time,
        reward_jerk=args.reward_jerk,
        reward_joint_jerk=args.reward_joint_jerk,
        reward_qvel=args.reward_qvel,
        reward_qacc=args.reward_qacc,
        reward_progress=args.reward_progress,
        success_bonus=args.success_bonus,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot/dataset",
    )
    parser.add_argument("--repo-id", default="local/franka_stack_wrist")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot/rl",
    )
    parser.add_argument("--episodes-limit", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
    )
    parser.add_argument("--use-env-state", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-vae", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--bc-epochs", type=int, default=30)
    parser.add_argument("--bc-batch", type=int, default=32)
    parser.add_argument("--bc-lr", type=float, default=3e-4)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--progress-epochs", type=int, default=15)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="load policy/progress weights from a previous checkpoint before training",
    )
    parser.add_argument(
        "--init-actor-checkpoint",
        type=Path,
        default=None,
        help="continue RL from an actor state while keeping --init-checkpoint as the BC reference",
    )

    parser.add_argument("--rl-iterations", type=int, default=18)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--critic-epochs", type=int, default=12)
    parser.add_argument("--critic-batch", type=int, default=64)
    parser.add_argument("--critic-warmup", type=int, default=3)
    parser.add_argument("--actor-lr", type=float, default=5e-6)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--init-std", type=float, default=0.003)
    parser.add_argument("--gripper-std", type=float, default=0.02)
    parser.add_argument("--max-deviation", type=float, default=0.006)
    parser.add_argument("--gripper-max-deviation", type=float, default=0.08)
    parser.add_argument("--behavior-penalty", type=float, default=0.2)
    parser.add_argument("--behavior-weight", type=float, default=0.2)

    parser.add_argument("--reward-time", type=float, default=0.05)
    parser.add_argument("--reward-jerk", type=float, default=0.05)
    parser.add_argument("--reward-joint-jerk", type=float, default=0.0)
    parser.add_argument("--reward-qvel", type=float, default=0.0)
    parser.add_argument("--reward-qacc", type=float, default=3e-4)
    parser.add_argument("--reward-progress", type=float, default=2.0)
    parser.add_argument("--success-bonus", type=float, default=10.0)

    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = args.device
    if device == "cpu":
        torch.set_num_threads(1)
    print(f"device: {device}")

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"loading LeRobot 0.7 stack dataset: {args.dataset}")
    data = load_stack_dataset(
        args.dataset,
        args.repo_id,
        image_size=args.image_size,
        episode_limit=args.episodes_limit,
    )
    print(
        f"dataset: episodes={data.episode_count} frames={data.frame_count} "
        f"chunks={data.sample_count} fps={data.fps} image={data.image_size}"
    )

    policy_config = build_stack_act_config(
        device=device,
        image_size=args.image_size,
        use_env_state=args.use_env_state,
        use_vae=args.use_vae,
        learning_rate=args.bc_lr,
    )
    policy = ACTPolicy(policy_config).to(device)
    init_checkpoint = None
    if args.init_checkpoint is not None:
        init_checkpoint = torch.load(args.init_checkpoint, map_location=device)
        policy.load_state_dict(init_checkpoint["policy"])
        print(f"loaded initial ACT weights from {args.init_checkpoint}")

    if args.bc_epochs > 0:
        print("training wrist-image ACT by behavior cloning...")
        started = time.time()
        bc_history = train_bc(
            policy,
            data,
            device=device,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch,
            learning_rate=args.bc_lr,
            max_batches_per_epoch=args.max_batches,
        )
        print(f"BC finished in {time.time() - started:.1f}s")
    else:
        if init_checkpoint is None:
            raise ValueError("--bc-epochs 0 requires --init-checkpoint")
        bc_history = {"l1": [], "kl": []}

    if args.progress_epochs > 0:
        print("training supervised 0-1 progress head...")
        started = time.time()
        progress_head, progress_history = train_progress_head(
            data,
            use_env_state=args.use_env_state,
            device=device,
            epochs=args.progress_epochs,
        )
        print(f"progress head finished in {time.time() - started:.1f}s")
    else:
        if init_checkpoint is None or "progress_head" not in init_checkpoint:
            raise ValueError("--progress-epochs 0 requires a checkpoint with progress_head")
        from src.lerobot_stack_act import WristProgressHead

        progress_head = WristProgressHead(use_env_state=args.use_env_state).to(device)
        progress_head.load_state_dict(init_checkpoint["progress_head"])
        progress_head.eval()
        progress_history = []
    progress_dataset_mae = evaluate_progress_head(progress_head, data, device=device)
    print(f"progress head dataset MAE={progress_dataset_mae:.5f}")

    reference_mean = make_reference_mean(policy, device=device)
    eval_cfg = rl_config_from_args(args)

    print("evaluating deterministic ACT baseline...")
    baseline = evaluate_policy(
        reference_mean,
        progress_head,
        config=eval_cfg,
        image_size=args.image_size,
        device=device,
        n_episodes=args.eval_episodes,
        seed=1000 + args.seed,
    )
    print("baseline ACT:", baseline)

    rl_history: list[dict[str, float]] = []
    final_eval = None
    checkpoint: dict = {
        "model_type": "lerobot_act_wrist_stack",
        "policy": policy.state_dict(),
        "progress_head": progress_head.state_dict(),
        "config": {
            "image_size": args.image_size,
            "use_env_state": args.use_env_state,
            "use_vae": args.use_vae,
            "chunk_size": CHUNK,
            "exec_horizon": EXEC,
            "robot_state_dim": ROBOT_STATE_DIM,
            "env_state_dim": ENV_STATE_DIM,
            "action_dim": ACTION_DIM,
            "normalization": {
                "state_finger_scale": 25.0,
                "action_gripper_scale": 25.0,
                "image_mean": [0.485, 0.456, 0.406],
                "image_std": [0.229, 0.224, 0.225],
            },
        },
    }

    if args.rl_iterations > 0:
        actor = LeRobotWristChunkActor(
            policy,
            device=device,
            init_std=args.init_std,
            gripper_std=args.gripper_std,
            ref_mean_fn=reference_mean,
            joint_max_deviation=args.max_deviation,
            gripper_max_deviation=args.gripper_max_deviation,
        )
        if args.init_actor_checkpoint is not None:
            previous = torch.load(args.init_actor_checkpoint, map_location=device)
            if "actor" not in previous:
                raise ValueError(f"No actor state in {args.init_actor_checkpoint}")
            actor.load_state_dict(previous["actor"])
            print(f"continued RL actor from {args.init_actor_checkpoint}")
        train_env = FrankaStackWristVectorEnv(
            n_envs=args.n_envs,
            config=eval_cfg,
            seed=2000 + args.seed,
            image_size=args.image_size,
        )
        trainer = StackPPOTrainer(
            actor=actor,
            env=train_env,
            ref_mean_fn=reference_mean,
            device=device,
            chunk_steps=EXEC,
            horizon=args.horizon,
            behavior_penalty=args.behavior_penalty,
            behavior_loss_weight=args.behavior_weight,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
        )

        best_actor_state = {
            key: value.detach().cpu().clone() for key, value in actor.state_dict().items()
        }
        best_eval = baseline
        best_score = selection_score(baseline)
        best_iteration = 0
        if args.init_actor_checkpoint is not None:
            initial_actor_eval = evaluate_policy(
                actor.mean,
                progress_head,
                config=eval_cfg,
                image_size=args.image_size,
                device=device,
                n_episodes=args.eval_episodes,
                seed=1000 + args.seed,
            )
            print(f"initial continued actor eval: {initial_actor_eval}")
            if selection_score(initial_actor_eval) > best_score:
                best_eval = initial_actor_eval
                best_score = selection_score(initial_actor_eval)
                best_actor_state = {
                    key: value.detach().cpu().clone()
                    for key, value in actor.state_dict().items()
                }

        print("starting chunk-level PPO post-training...")
        started = time.time()
        try:
            for iteration in range(args.rl_iterations):
                critic_only = iteration < args.critic_warmup
                stats = trainer.train_step(
                    epochs=args.ppo_epochs,
                    batch_size=256,
                    critic_only=critic_only,
                    critic_epochs=args.critic_epochs,
                    critic_batch_size=args.critic_batch,
                )
                rl_history.append(stats)
                if (
                    iteration % 5 == 0
                    or iteration == args.rl_iterations - 1
                    or args.rl_iterations == 1
                ):
                    print(
                        f"RL iter {iteration + 1}/{args.rl_iterations}"
                        f"{' [critic warmup]' if critic_only else ''}: "
                        f"reward={stats['mean_reward']:.4f} "
                        f"policy={stats['policy_loss']:.4f} "
                        f"value={stats['value_loss']:.4f} "
                        f"success={stats['train_success_rate']:.3f} "
                        f"episodes={int(stats['episodes'])} "
                        f"({time.time() - started:.1f}s)"
                    )
                if (
                    args.eval_episodes > 0
                    and args.eval_every > 0
                    and (iteration + 1) % args.eval_every == 0
                    and (iteration + 1) < args.rl_iterations
                ):
                    interim = evaluate_policy(
                        actor.mean,
                        progress_head,
                        config=eval_cfg,
                        image_size=args.image_size,
                        device=device,
                        n_episodes=min(8, args.eval_episodes),
                        seed=1000 + args.seed,
                    )
                    print(f"interim ACT-RL eval: {interim}")
                    score = selection_score(interim)
                    if score > best_score:
                        best_score = score
                        best_eval = interim
                        best_iteration = iteration + 1
                        best_actor_state = {
                            key: value.detach().cpu().clone()
                            for key, value in actor.state_dict().items()
                        }
        finally:
            train_env.close()

        print("evaluating deterministic ACT-RL policy...")
        last_eval = evaluate_policy(
            actor.mean,
            progress_head,
            config=eval_cfg,
            image_size=args.image_size,
            device=device,
            n_episodes=args.eval_episodes,
            seed=1000 + args.seed,
        )
        if selection_score(last_eval) > best_score:
            best_eval = last_eval
            best_score = selection_score(last_eval)
            best_iteration = args.rl_iterations
            best_actor_state = {
                key: value.detach().cpu().clone() for key, value in actor.state_dict().items()
            }
        else:
            actor.load_state_dict(best_actor_state)
        final_eval = best_eval
        print(f"last ACT-RL eval: {last_eval}")
        print(f"selected ACT-RL eval (iteration {best_iteration}): {final_eval}")

        # Deployment option: remove the frozen-BC reference pass and use the
        # actor directly.  This halves inference model calls while keeping the
        # checkpoint for both modes.
        actor.ref_mean_fn = None
        single_pass_eval = evaluate_policy(
            actor.mean,
            progress_head,
            config=eval_cfg,
            image_size=args.image_size,
            device=device,
            n_episodes=args.eval_episodes,
            seed=1000 + args.seed,
        )
        print(f"single-pass ACT-RL eval: {single_pass_eval}")
        checkpoint["actor"] = actor.state_dict()
        checkpoint["single_pass_eval"] = single_pass_eval
        checkpoint["rl_config"] = {
            "max_deviation": args.max_deviation,
            "gripper_max_deviation": args.gripper_max_deviation,
            "init_std": args.init_std,
            "gripper_std": args.gripper_std,
            "n_envs": args.n_envs,
            "horizon": args.horizon,
            "ppo_epochs": args.ppo_epochs,
            "behavior_penalty": args.behavior_penalty,
            "behavior_weight": args.behavior_weight,
            "critic_warmup": args.critic_warmup,
            "selected_iteration": best_iteration,
        }

    torch.save(checkpoint, args.output / "checkpoint.pt")

    metrics = {
        "device": device,
        "seed": args.seed,
        "dataset": {
            "root": str(args.dataset),
            "repo_id": args.repo_id,
            "episodes": data.episode_count,
            "frames": data.frame_count,
            "chunks": data.sample_count,
            "fps": data.fps,
            "episode_lengths": data.episode_lengths,
        },
        "config": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
            if key not in ("dataset", "output")
        }
        | {"output": str(args.output)},
        "bc_training": {
            "final_l1": bc_history["l1"][-1] if bc_history["l1"] else None,
            "final_kl": bc_history["kl"][-1] if bc_history["kl"] else None,
            "l1": bc_history["l1"],
            "kl": bc_history["kl"],
        },
        "progress_training": {
            "dataset_mae": progress_dataset_mae,
            "mse": progress_history,
        },
        "baseline_act": baseline,
        "act_rl": final_eval,
        "act_rl_single_pass": single_pass_eval if args.rl_iterations > 0 else None,
        "selected_iteration": best_iteration if args.rl_iterations > 0 else None,
        "rl_history": rl_history,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False)
    )
    print(f"wrote {args.output / 'metrics.json'}")
    print(f"wrote {args.output / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
