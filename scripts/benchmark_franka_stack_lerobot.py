#!/usr/bin/env python3
"""Benchmark BC, PPO, RECAP, GRPO and RECAP+GRPO on the yaw-randomized stack data.

The benchmark loads the LeRobot dataset once, reuses one trained BC checkpoint
as the frozen behavior prior, trains each selected RL method with the same
hyperparameters and random seed, and finally evaluates all saved checkpoints on
the same unseen positions on CPU.

Typical run::

    UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline --project /path/to/lerobot-v0.7 --with mujoco \
        python scripts/benchmark_franka_stack_lerobot.py \
        --dataset results/franka/stack_lerobot_300/dataset \
        --bc-checkpoint results/franka/stack_lerobot_300/bc/checkpoint.pt \
        --output results/franka/stack_lerobot_300/benchmark
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.franka_stack_env import StackConfig
from src.lerobot_stack_act import (
    ACTION_DIM,
    CHUNK,
    EXEC,
    LeRobotWristChunkActor,
    load_stack_dataset,
)
from src.lerobot_stack_eval import (
    evaluate_policy,
    load_stack_checkpoint,
    selection_score,
)
from src.stack_recap_grpo import StackRecapGRPOTrainer
from src.stack_rl import FrankaStackWristVectorEnv, StackPPOTrainer


RECAP_METHODS = {"recap", "grpo", "recap_grpo"}


def choose_device(name: str) -> str:
    if name == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def set_global_seed(seed: int) -> None:
    """Reset every random stream before an identical multi-method comparison."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_stack_config(
    *,
    include_yaw: bool,
    randomize_yaw: bool,
    with_rewards: bool = False,
    args: argparse.Namespace | None = None,
    grasp_mode: str | None = None,
) -> StackConfig:
    if grasp_mode is None:
        grasp_mode = args.grasp_mode if args is not None else "contact"
    kwargs: dict[str, Any] = {
        "randomize": True,
        "randomize_yaw": randomize_yaw and include_yaw,
        "include_yaw": include_yaw,
        "require_grasp_alignment": include_yaw,
        "grasp_mode": grasp_mode,
    }
    if with_rewards and args is not None:
        kwargs.update(
            {
                "reward_time": args.reward_time,
                "reward_jerk": args.reward_jerk,
                "reward_joint_jerk": args.reward_joint_jerk,
                "reward_qvel": args.reward_qvel,
                "reward_qacc": args.reward_qacc,
                "reward_progress": args.reward_progress,
                "success_bonus": args.success_bonus,
            }
        )
    return StackConfig(**kwargs)


def actor_mean_fn(actor: LeRobotWristChunkActor):
    if actor.num_advantage_classes >= 3:
        advantage_class = actor.positive_advantage_class

        def mean_fn(
            policy_batch,
            *,
            prefix=None,
            prefix_len=0,
        ):
            return actor.mean(
                policy_batch,
                prefix=prefix,
                prefix_len=prefix_len,
                advantage_class=advantage_class,
            )

        return mean_fn
    return actor.mean


def eval_checkpoint(
    checkpoint_path: Path,
    *,
    device: str,
    args: argparse.Namespace,
    n_episodes: int,
    evaluate_act: bool = True,
) -> dict[str, Any]:
    bundle = load_stack_checkpoint(checkpoint_path, device=device)
    include_yaw = bool(bundle["include_yaw"])
    condition_on_progress = bool(bundle["condition_on_progress"])
    cfg = make_stack_config(
        include_yaw=include_yaw,
        randomize_yaw=args.randomize_yaw,
        with_rewards=False,
        grasp_mode=bundle["grasp_mode"],
    )
    image_size = int(bundle["image_size"])
    seed = int(args.eval_seed)
    runtime = {
        "overlap_steps": int(bundle.get("chunk_overlap_steps", 4)),
        "joint_smoothing_alpha": float(
            bundle.get("joint_smoothing_alpha", 1.0)
        ),
        "prefix_conditioning": bool(
            bundle.get("prefix_conditioning", False)
        ),
    }
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "algorithm": "bc" if bundle["actor"] is None else bundle["algorithm"],
        "env_state_dim": bundle["env_state_dim"],
    }
    if evaluate_act:
        result["act"] = evaluate_policy(
            bundle["reference_mean"],
            bundle["progress_head"],
            config=cfg,
            image_size=image_size,
            device=device,
            n_episodes=n_episodes,
            seed=seed,
            exec_steps=int(bundle["exec_horizon"]),
            chunk_size=int(bundle["chunk_size"]),
            condition_on_progress=condition_on_progress,
            **runtime,
        )
    actor = bundle["actor"]
    if actor is not None:
        actor.ref_mean_fn = bundle["reference_mean"]
        result["clamped"] = evaluate_policy(
            actor_mean_fn(actor),
            bundle["progress_head"],
            config=cfg,
            image_size=image_size,
            device=device,
            n_episodes=n_episodes,
            seed=seed,
            exec_steps=int(bundle["exec_horizon"]),
            chunk_size=int(bundle["chunk_size"]),
            condition_on_progress=condition_on_progress,
            **runtime,
        )
        actor.ref_mean_fn = None
        result["single_pass"] = evaluate_policy(
            actor_mean_fn(actor),
            bundle["progress_head"],
            config=cfg,
            image_size=image_size,
            device=device,
            n_episodes=n_episodes,
            seed=seed,
            exec_steps=int(bundle["exec_horizon"]),
            chunk_size=int(bundle["chunk_size"]),
            condition_on_progress=condition_on_progress,
            **runtime,
        )
    return result


def relative_changes(
    baseline: dict[str, float],
    metrics: dict[str, float],
) -> dict[str, float]:
    changes: dict[str, float] = {}
    for key in (
        "success_rate",
        "mean_steps",
        "mean_joint_command_jerk",
        "mean_joint_acc",
        "progress_mae",
    ):
        base = float(baseline[key])
        value = float(metrics[key])
        changes[key] = 0.0 if abs(base) < 1e-12 else (value - base) / base * 100.0
    return changes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot_300/dataset",
    )
    parser.add_argument("--repo-id", default="local/franka_stack_wrist")
    parser.add_argument(
        "--bc-checkpoint",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot_300/bc/checkpoint.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot_300/benchmark",
    )
    parser.add_argument(
        "--methods",
        default="ppo,recap,grpo,recap_grpo",
        help="comma-separated subset of ppo,recap,grpo,recap_grpo",
    )
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--eval-device", default="cpu", choices=["cpu", "mps", "cuda"])

    parser.add_argument("--rl-iterations", type=int, default=18)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="defaults to 160 chunks for contact mode and 40 for kinematic",
    )
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--critic-epochs", type=int, default=12)
    parser.add_argument("--critic-batch", type=int, default=64)
    parser.add_argument("--critic-warmup", type=int, default=3)
    parser.add_argument("--recap-epochs", type=int, default=2)
    parser.add_argument("--recap-batch", type=int, default=64)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--group-rollout-chunks", type=int, default=2)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--replay-capacity", type=int, default=20_000)
    parser.add_argument("--demo-replay-limit", type=int, default=8_000)

    parser.add_argument("--actor-lr", type=float, default=5e-6)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--init-std", type=float, default=0.003)
    parser.add_argument("--gripper-std", type=float, default=0.02)
    parser.add_argument("--max-deviation", type=float, default=0.006)
    parser.add_argument("--gripper-max-deviation", type=float, default=0.08)
    parser.add_argument("--behavior-penalty", type=float, default=0.2)
    parser.add_argument("--behavior-weight", type=float, default=0.2)
    parser.add_argument(
        "--actor-smoothness-weight",
        type=float,
        default=None,
        help="within-chunk joint acceleration penalty (default 0.5 for contact)",
    )

    parser.add_argument("--reward-time", type=float, default=0.05)
    parser.add_argument("--reward-jerk", type=float, default=0.05)
    parser.add_argument("--reward-joint-jerk", type=float, default=0.0)
    parser.add_argument("--reward-qvel", type=float, default=0.0)
    parser.add_argument("--reward-qacc", type=float, default=3e-4)
    parser.add_argument("--reward-progress", type=float, default=2.0)
    parser.add_argument("--success-bonus", type=float, default=10.0)

    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-seed", type=int, default=1000)
    parser.add_argument(
        "--selection-episodes",
        type=int,
        default=32,
        help="validation episodes per intermediate RL evaluation",
    )
    parser.add_argument(
        "--selection-seed",
        type=int,
        default=2000,
        help="validation seed used only for checkpoint selection; disjoint from test",
    )
    parser.add_argument("--eval-every", type=int, default=6)
    parser.add_argument("--randomize-yaw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--grasp-mode",
        choices=["contact", "kinematic"],
        default="contact",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.horizon is None:
        args.horizon = 160 if args.grasp_mode == "contact" else 40
    if args.actor_smoothness_weight is None:
        args.actor_smoothness_weight = (
            0.5 if args.grasp_mode == "contact" else 0.0
        )
    train_device = choose_device(args.train_device)
    eval_device = args.eval_device
    if train_device == "cpu":
        torch.set_num_threads(1)
    if eval_device == "cpu":
        torch.set_num_threads(1)
    print(f"train_device={train_device} eval_device={eval_device}")

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"loading dataset: {args.dataset}")
    data = load_stack_dataset(
        args.dataset,
        args.repo_id,
        image_size=args.image_size,
    )
    include_yaw = data.env_states.shape[1] > 16
    print(
        f"dataset loaded: episodes={data.episode_count} frames={data.frame_count} "
        f"env_state_dim={data.env_states.shape[1]} include_yaw={include_yaw} "
        f"time={time.time() - started:.1f}s"
    )

    if not args.bc_checkpoint.exists():
        raise FileNotFoundError(
            f"BC checkpoint not found: {args.bc_checkpoint}\n"
            "Train BC first with scripts/run_franka_stack_lerobot_rl.py --rl-iterations 0."
        )
    bundle = load_stack_checkpoint(args.bc_checkpoint, device=train_device)
    if int(bundle["env_state_dim"]) != int(data.env_states.shape[1]):
        raise ValueError(
            "BC checkpoint env_state_dim does not match dataset: "
            f"{bundle['env_state_dim']} != {data.env_states.shape[1]}"
        )
    if not args.randomize_yaw and include_yaw:
        print("note: --no-randomize-yaw requested; evaluation still records yaw but keeps it 0")

    policy = bundle["policy"]
    reference_mean = bundle["reference_mean"]
    progress_head = bundle["progress_head"]
    condition_on_progress = bool(bundle["condition_on_progress"])
    image_size = int(bundle["image_size"])
    train_cfg = make_stack_config(
        include_yaw=include_yaw,
        randomize_yaw=args.randomize_yaw,
        with_rewards=True,
        args=args,
    )
    if args.selection_episodes < 1:
        raise ValueError("--selection-episodes must be >= 1")
    eval_count_for_selection = args.selection_episodes
    baseline_train_device = evaluate_policy(
        reference_mean,
        progress_head,
        config=train_cfg,
        image_size=image_size,
        device=train_device,
        n_episodes=eval_count_for_selection,
        seed=args.selection_seed,
        condition_on_progress=condition_on_progress,
    )
    print("BC baseline (selection device):", baseline_train_device)

    base_config = dict(bundle["checkpoint"].get("config", {}))
    base_config.update(
        {
            "image_size": image_size,
            "use_env_state": bundle["use_env_state"],
            "env_state_dim": int(data.env_states.shape[1]),
            "include_yaw": include_yaw,
            "grasp_mode": args.grasp_mode,
            "chunk_size": CHUNK,
            "exec_horizon": EXEC,
            "action_dim": ACTION_DIM,
            "condition_on_progress": condition_on_progress,
        }
    )
    policy_state = {
        key: value.detach().cpu().clone()
        for key, value in bundle["checkpoint"]["policy"].items()
    }
    progress_state = {
        key: value.detach().cpu().clone()
        for key, value in bundle["checkpoint"]["progress_head"].items()
    }

    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    for method in methods:
        if method not in {"ppo", "recap", "grpo", "recap_grpo"}:
            raise ValueError(f"unknown benchmark method {method!r}")
        if method in RECAP_METHODS and args.group_size < 2:
            raise ValueError("--group-size must be >= 2")

    method_paths: dict[str, Path] = {}
    method_records: dict[str, dict[str, Any]] = {}

    for method in methods:
        print("\n" + "=" * 72)
        print(f"benchmark method: {method}")
        print("=" * 72)
        method_started = time.time()
        set_global_seed(args.seed)
        num_advantage_classes = 3 if method in RECAP_METHODS else 0
        actor = LeRobotWristChunkActor(
            policy,
            device=train_device,
            init_std=args.init_std,
            gripper_std=args.gripper_std,
            ref_mean_fn=reference_mean,
            joint_max_deviation=args.max_deviation,
            gripper_max_deviation=args.gripper_max_deviation,
            num_advantage_classes=num_advantage_classes,
            condition_on_progress=condition_on_progress,
        )
        train_env = FrankaStackWristVectorEnv(
            n_envs=args.n_envs,
            config=train_cfg,
            seed=3000 + args.seed,
            image_size=image_size,
        )
        mean_fn = actor_mean_fn(actor)
        if method == "ppo":
            trainer = StackPPOTrainer(
                actor=actor,
                env=train_env,
                ref_mean_fn=reference_mean,
                device=train_device,
                chunk_steps=EXEC,
                horizon=args.horizon,
                behavior_penalty=args.behavior_penalty,
                behavior_loss_weight=args.behavior_weight,
                smoothness_loss_weight=args.actor_smoothness_weight,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                condition_on_progress=condition_on_progress,
            )
            demo_count = 0
        else:
            trainer = StackRecapGRPOTrainer(
                actor=actor,
                env=train_env,
                ref_mean_fn=reference_mean,
                device=train_device,
                chunk_steps=EXEC,
                horizon=args.horizon,
                actor_lr=args.actor_lr,
                value_lr=args.critic_lr,
                behavior_loss_weight=args.behavior_weight,
                smoothness_loss_weight=args.actor_smoothness_weight,
                replay_capacity=args.replay_capacity,
                condition_on_progress=condition_on_progress,
                seed=args.seed,
            )
            if method in {"recap", "recap_grpo"}:
                demo_count = trainer.add_demonstrations(
                    data,
                    advantage_class=actor.neutral_advantage_class,
                    limit=args.demo_replay_limit,
                )
                print(f"seeded replay with {demo_count} demos")
            else:
                demo_count = 0

        # Keep stochastic RL streams aligned even though actor constructors
        # consume a different number of RNG draws with/without RECAP embeddings.
        set_global_seed(args.seed)
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in actor.state_dict().items()
        }
        best_score = selection_score(baseline_train_device)
        best_iteration = 0
        history: list[dict[str, float]] = []
        try:
            for iteration in range(args.rl_iterations):
                critic_only = iteration < args.critic_warmup
                if method == "ppo":
                    stats = trainer.train_step(
                        epochs=args.ppo_epochs,
                        batch_size=256,
                        critic_only=critic_only,
                        critic_epochs=args.critic_epochs,
                        critic_batch_size=args.critic_batch,
                    )
                else:
                    use_recap = method in {"recap", "recap_grpo"} and not critic_only
                    use_grpo = method in {"grpo", "recap_grpo"} and not critic_only
                    stats = trainer.train_step(
                        value_epochs=args.critic_epochs,
                        value_batch_size=args.critic_batch,
                        recap_epochs=args.recap_epochs,
                        recap_batch_size=args.recap_batch,
                        grpo_epochs=args.grpo_epochs,
                        group_size=args.group_size,
                        group_rollout_chunks=args.group_rollout_chunks,
                        positive_weight=args.positive_weight,
                        use_recap=use_recap,
                        use_grpo=use_grpo,
                    )
                history.append(stats)
                if (
                    iteration % 5 == 0
                    or iteration == args.rl_iterations - 1
                ):
                    print(
                        f"{method} iter {iteration + 1}/{args.rl_iterations}"
                        f"{' [critic warmup]' if critic_only else ''}: "
                        f"reward={stats['mean_reward']:.4f} "
                        f"value={stats['value_loss']:.4f} "
                        f"recap={stats.get('recap_action_loss', 0.0):.4f} "
                        f"grpo={stats.get('grpo_policy_loss', 0.0):.4f} "
                        f"success={stats['train_success_rate']:.3f} "
                        f"episodes={int(stats['episodes'])}"
                    )

                should_eval = (
                    iteration + 1 == args.rl_iterations
                    or (
                        args.eval_every > 0
                        and (iteration + 1) % args.eval_every == 0
                    )
                )
                if should_eval:
                    interim = evaluate_policy(
                        mean_fn,
                        progress_head,
                        config=train_cfg,
                        image_size=image_size,
                        device=train_device,
                        n_episodes=eval_count_for_selection,
                        seed=args.selection_seed,
                        condition_on_progress=condition_on_progress,
                    )
                    score = selection_score(interim)
                    print(
                        f"{method} eval@{iteration + 1}: "
                        f"success={interim['success_rate']:.3f} "
                        f"steps={interim['mean_steps']:.2f} "
                        f"jerk={interim['mean_joint_command_jerk']:.5f} "
                        f"progress_mae={interim['progress_mae']:.5f}"
                    )
                    if score > best_score:
                        best_score = score
                        best_iteration = iteration + 1
                        best_state = {
                            key: value.detach().cpu().clone()
                            for key, value in actor.state_dict().items()
                        }
        finally:
            train_env.close()
            del mean_fn, trainer, train_env, actor
            gc.collect()
            if train_device == "mps":
                torch.mps.empty_cache()

        training_time = time.time() - method_started
        algorithm = method
        deployment_class = 2 if method in RECAP_METHODS else None
        checkpoint = {
            "model_type": "lerobot_act_wrist_stack",
            "policy": policy_state,
            "progress_head": progress_state,
            "config": base_config,
            "actor": best_state,
            "rl_config": {
                "algorithm": algorithm,
                "num_advantage_classes": num_advantage_classes,
                "deployment_advantage_class": deployment_class,
                "max_deviation": args.max_deviation,
                "gripper_max_deviation": args.gripper_max_deviation,
                "init_std": args.init_std,
                "gripper_std": args.gripper_std,
                "n_envs": args.n_envs,
                "horizon": args.horizon,
                "critic_warmup": args.critic_warmup,
                "recap_epochs": args.recap_epochs,
                "grpo_epochs": args.grpo_epochs,
                "group_size": args.group_size,
                "group_rollout_chunks": args.group_rollout_chunks,
                "demo_replay_count": demo_count,
                "selected_iteration": best_iteration,
                "grasp_mode": args.grasp_mode,
                "actor_smoothness_weight": args.actor_smoothness_weight,
            },
        }
        method_dir = args.output / method
        method_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = method_dir / "checkpoint.pt"
        torch.save(checkpoint, checkpoint_path)
        method_paths[method] = checkpoint_path
        method_records[method] = {
            "checkpoint": str(checkpoint_path),
            "training_wall_s": training_time,
            "selected_iteration": best_iteration,
            "demo_replay_count": demo_count,
            "history": history,
        }
        print(
            f"{method} selected iter={best_iteration}/{args.rl_iterations}; "
            f"saved {checkpoint_path}; time={training_time:.1f}s"
        )

    print("\nevaluating BC baseline and all RL checkpoints on", eval_device)
    baseline_eval = eval_checkpoint(
        args.bc_checkpoint,
        device=eval_device,
        args=args,
        n_episodes=args.eval_episodes,
    )
    evaluations: dict[str, Any] = {}
    for method in methods:
        method_eval = eval_checkpoint(
            method_paths[method],
            device=eval_device,
            args=args,
            n_episodes=args.eval_episodes,
            evaluate_act=False,
        )
        evaluations[method] = method_eval
        method_records[method]["evaluation"] = method_eval
        method_records[method]["relative_to_bc"] = {
            "clamped": relative_changes(
                baseline_eval["act"],
                method_eval["clamped"],
            ),
            "single_pass": relative_changes(
                baseline_eval["act"],
                method_eval["single_pass"],
            ),
        }

    summary_rows = [
        {
            "method": "BC",
            "success_rate": baseline_eval["act"]["success_rate"],
            "mean_steps": baseline_eval["act"]["mean_steps"],
            "mean_joint_command_jerk": baseline_eval["act"][
                "mean_joint_command_jerk"
            ],
            "mean_joint_acc": baseline_eval["act"]["mean_joint_acc"],
            "progress_mae": baseline_eval["act"]["progress_mae"],
            "wall_steps_per_second": baseline_eval["act"][
                "wall_steps_per_second"
            ],
            "aligned_grasp_rate": baseline_eval["act"]["aligned_grasp_rate"],
            "mean_grasp_yaw_error_rad": baseline_eval["act"][
                "mean_grasp_yaw_error_rad"
            ],
        }
    ]
    summary_single_pass = [
        {
            "method": "BC",
            "success_rate": baseline_eval["act"]["success_rate"],
            "mean_steps": baseline_eval["act"]["mean_steps"],
            "mean_joint_command_jerk": baseline_eval["act"][
                "mean_joint_command_jerk"
            ],
            "mean_joint_acc": baseline_eval["act"]["mean_joint_acc"],
            "progress_mae": baseline_eval["act"]["progress_mae"],
            "wall_steps_per_second": baseline_eval["act"][
                "wall_steps_per_second"
            ],
            "aligned_grasp_rate": baseline_eval["act"]["aligned_grasp_rate"],
            "mean_grasp_yaw_error_rad": baseline_eval["act"][
                "mean_grasp_yaw_error_rad"
            ],
        }
    ]
    for method in methods:
        primary = evaluations[method]["clamped"]
        summary_rows.append(
            {
                "method": method,
                "success_rate": primary["success_rate"],
                "mean_steps": primary["mean_steps"],
                "mean_joint_command_jerk": primary["mean_joint_command_jerk"],
                "mean_joint_acc": primary["mean_joint_acc"],
                "progress_mae": primary["progress_mae"],
                "wall_steps_per_second": primary["wall_steps_per_second"],
                "selected_iteration": method_records[method]["selected_iteration"],
                "training_wall_s": method_records[method]["training_wall_s"],
                "aligned_grasp_rate": primary["aligned_grasp_rate"],
                "mean_grasp_yaw_error_rad": primary[
                    "mean_grasp_yaw_error_rad"
                ],
            }
        )
        single = evaluations[method]["single_pass"]
        summary_single_pass.append(
            {
                "method": method,
                "success_rate": single["success_rate"],
                "mean_steps": single["mean_steps"],
                "mean_joint_command_jerk": single["mean_joint_command_jerk"],
                "mean_joint_acc": single["mean_joint_acc"],
                "progress_mae": single["progress_mae"],
                "wall_steps_per_second": single["wall_steps_per_second"],
                "aligned_grasp_rate": single["aligned_grasp_rate"],
                "mean_grasp_yaw_error_rad": single[
                    "mean_grasp_yaw_error_rad"
                ],
            }
        )

    payload = {
        "benchmark_wall_s": time.time() - started,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "dataset": {
            "root": str(args.dataset),
            "episodes": data.episode_count,
            "frames": data.frame_count,
            "env_state_dim": int(data.env_states.shape[1]),
            "include_yaw": include_yaw,
        },
        "baseline_bc": baseline_eval,
        "methods": method_records,
        "summary_primary_clamped": summary_rows,
        "summary_single_pass": summary_single_pass,
    }
    summary_path = args.output / "benchmark_results.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    print("\nPrimary clamped comparison:")
    print("| method | success | steps | joint_jerk | joint_acc | progress_mae |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        print(
            f"| {row['method']} | {row['success_rate']:.3f} | "
            f"{row['mean_steps']:.2f} | {row['mean_joint_command_jerk']:.5f} | "
            f"{row['mean_joint_acc']:.3f} | {row['progress_mae']:.5f} |"
        )
    print("\nSingle-pass deployment comparison:")
    print("| method | success | steps | joint_jerk | joint_acc | progress_mae |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_single_pass:
        print(
            f"| {row['method']} | {row['success_rate']:.3f} | "
            f"{row['mean_steps']:.2f} | {row['mean_joint_command_jerk']:.5f} | "
            f"{row['mean_joint_acc']:.3f} | {row['progress_mae']:.5f} |"
        )
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
