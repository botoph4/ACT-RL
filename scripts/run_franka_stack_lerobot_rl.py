#!/usr/bin/env python3
"""Train ACT-RL for full three-block stacking from a LeRobot 0.7 dataset.

The script reads ``observation.state`` (joints), ``observation.images.wrist``,
``observation.environment_state`` and ``observation.progress`` from the
recorded dataset, then runs:

1. wrist-image LeRobot ACT behavior cloning;
2. supervised 0-1 progress-head training;
3. deterministic ACT baseline evaluation in MuJoCo;
4. RECAP+GRPO post-training (default) or chunk-level PPO around the frozen BC policy;
5. deterministic ACT-RL evaluation with speed, smoothness, and progress metrics.

Run::

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline --project /path/to/lerobot-v0.7 --with mujoco \
        python scripts/run_franka_stack_lerobot_rl.py \
        --dataset results/franka/stack_lerobot/dataset \
        --rl-algorithm recap_grpo \
        --output results/franka/stack_lerobot/rl_recap_grpo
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
    EXEC,
    ROBOT_STATE_DIM,
    LeRobotWristChunkActor,
    build_stack_act_config,
    evaluate_progress_head,
    load_stack_dataset,
    make_reference_mean,
    scale_actions,
    train_bc,
    train_progress_head,
)
from src.lerobot_stack_eval import evaluate_policy, selection_score
from src.stack_recap_grpo import StackRecapGRPOTrainer
from src.stack_contact_referee import (
    load_wrench_contact_referee,
    predict_wrench_contact_referee,
)
from src.stack_rl import FrankaStackWristVectorEnv, StackPPOTrainer
from src.stack_image_augment import ImageAugmentConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rl_config_from_args(
    args: argparse.Namespace,
    env_state_dim: int,
) -> StackConfig:
    return StackConfig(
        randomize=args.randomize,
        randomize_positions=args.randomize_positions,
        position_x_range=tuple(float(value) for value in args.position_x_range),
        position_y_range=tuple(float(value) for value in args.position_y_range),
        min_block_separation=float(args.min_block_separation),
        min_stack_clearance=float(args.min_stack_clearance),
        randomize_yaw=args.randomize_yaw,
        include_yaw=True,
        require_grasp_alignment=True,
        include_block_state=env_state_dim >= 16,
        grasp_mode=args.grasp_mode,
        randomize_background=args.randomize_background,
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
        default=None,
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
    parser.add_argument(
        "--use-third-person",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="add observation.images.third_person as a second visual input",
    )
    parser.add_argument(
        "--progress-use-env-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="whether the supervised progress head consumes environment_state",
    )
    parser.add_argument(
        "--condition-on-progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="append normalized progress and 4-way stage one-hot to ACT env input",
    )
    parser.add_argument(
        "--randomize-background",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="randomize floor/background colour per episode",
    )
    parser.add_argument(
        "--randomize-positions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="sample independent broad workspace positions and permute colours",
    )
    parser.add_argument(
        "--position-x-range",
        nargs=2,
        type=float,
        default=(0.34, 0.62),
        metavar=("X_MIN", "X_MAX"),
    )
    parser.add_argument(
        "--position-y-range",
        nargs=2,
        type=float,
        default=(-0.07, 0.20),
        metavar=("Y_MIN", "Y_MAX"),
    )
    parser.add_argument("--min-block-separation", type=float, default=0.095)
    parser.add_argument("--min-stack-clearance", type=float, default=0.090)
    parser.add_argument(
        "--image-augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="apply wrist-camera viewpoint and photometric augmentation while training",
    )
    parser.add_argument(
        "--image-augment-strength",
        type=float,
        default=1.0,
        help="scale all camera augmentation limits; 1.0 is the default range",
    )
    parser.add_argument(
        "--contact-referee-checkpoint",
        type=Path,
        default=None,
        help="frozen wrench TCN whose two predictions become ACT state inputs",
    )
    parser.add_argument(
        "--contact-observation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="append contact/lift_ready from the wrench referee to ACT state",
    )
    parser.add_argument(
        "--prefix-conditioning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="train and deploy committed-action prefix conditioning",
    )
    parser.add_argument(
        "--prefix-max-length",
        type=int,
        default=None,
        help="maximum prefix length sampled during BC (default: exec-overlap)",
    )
    parser.add_argument("--prefix-self-probability", type=float, default=0.3)
    parser.add_argument("--bc-prefix-weight", type=float, default=1.0)
    parser.add_argument("--bc-boundary-weight", type=float, default=2.0)
    parser.add_argument(
        "--chunk-overlap-steps",
        type=int,
        default=4,
        help="old/new actions blended at each replan boundary",
    )
    parser.add_argument(
        "--joint-smoothing-alpha",
        type=float,
        default=0.65,
        help="causal joint target filter; 1 disables filtering",
    )
    parser.add_argument(
        "--boundary-smoothness-weight",
        type=float,
        default=2.0,
        help="RL penalty on acceleration across a committed prefix",
    )

    parser.add_argument("--bc-epochs", type=int, default=30)
    parser.add_argument("--bc-batch", type=int, default=32)
    parser.add_argument("--bc-lr", type=float, default=3e-4)
    parser.add_argument(
        "--bc-critical-weight",
        type=float,
        default=4.0,
        help="supervision weight for chunks containing grasp/release transitions",
    )
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--progress-epochs", type=int, default=15)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="load policy/progress weights from a previous checkpoint before training",
    )
    parser.add_argument(
        "--init-progress-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="load progress_head from --init-checkpoint but train a new policy",
    )
    parser.add_argument(
        "--init-actor-checkpoint",
        type=Path,
        default=None,
        help="continue RL from an actor state while keeping --init-checkpoint as the BC reference",
    )

    parser.add_argument(
        "--rl-algorithm",
        choices=["recap_grpo", "ppo"],
        default="recap_grpo",
    )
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
    parser.add_argument(
        "--group-rollout-chunks",
        type=int,
        default=1,
        help="must be 1 so GRPO rewards match the updated action chunk",
    )
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--replay-capacity", type=int, default=16_000)
    parser.add_argument("--demo-replay-limit", type=int, default=None)
    parser.add_argument("--use-recap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-grpo", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--actor-lr", type=float, default=5e-6)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--init-std", type=float, default=0.001)
    parser.add_argument("--gripper-std", type=float, default=0.005)
    parser.add_argument("--max-deviation", type=float, default=0.006)
    parser.add_argument("--gripper-max-deviation", type=float, default=0.08)
    parser.add_argument("--behavior-penalty", type=float, default=0.2)
    parser.add_argument("--behavior-weight", type=float, default=1.0)
    parser.add_argument(
        "--freeze-actor-backbone",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="freeze ACT trunk and only adapt the advantage embedding",
    )
    parser.add_argument(
        "--grpo-task-signal-gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="only update actor on groups with progress/success reward variance",
    )
    parser.add_argument(
        "--grpo-full-episode-groups",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="run each GRPO candidate to episode completion and update all chunks",
    )
    parser.add_argument(
        "--actor-smoothness-weight",
        type=float,
        default=None,
        help="within-chunk joint acceleration penalty (default 0.5 for contact)",
    )

    parser.add_argument("--reward-time", type=float, default=0.005)
    parser.add_argument("--reward-jerk", type=float, default=0.02)
    parser.add_argument("--reward-joint-jerk", type=float, default=0.0)
    parser.add_argument("--reward-qvel", type=float, default=0.0)
    parser.add_argument("--reward-qacc", type=float, default=2e-4)
    parser.add_argument("--reward-progress", type=float, default=5.0)
    parser.add_argument("--success-bonus", type=float, default=50.0)

    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--grasp-mode",
        choices=["contact", "kinematic"],
        default="contact",
    )
    parser.add_argument(
        "--randomize-yaw",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.horizon is None:
        args.horizon = 160 if args.grasp_mode == "contact" else 40
    if args.prefix_max_length is None:
        args.prefix_max_length = max(0, EXEC - args.chunk_overlap_steps)
    if not 0 <= args.chunk_overlap_steps <= EXEC:
        raise ValueError(
            "--chunk-overlap-steps must be in [0, EXEC]"
        )
    if not 0.0 < args.joint_smoothing_alpha <= 1.0:
        raise ValueError(
            "--joint-smoothing-alpha must be in (0, 1]"
        )
    if args.actor_smoothness_weight is None:
        args.actor_smoothness_weight = (
            0.5 if args.grasp_mode == "contact" else 0.0
        )
    set_seed(args.seed)
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = args.device
    if device == "cpu":
        torch.set_num_threads(1)
    print(f"device: {device}")

    if args.output is None:
        folder = "rl_recap_grpo" if args.rl_algorithm == "recap_grpo" else "rl"
        args.output = ROOT / "results/franka/stack_lerobot" / folder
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
    contact_observation = False
    contact_referee_labels = None
    contact_referee = None
    contact_window = 16
    if args.contact_referee_checkpoint is not None:
        if data.wrench is None or data.contact is None or data.lift_ready is None:
            raise ValueError(
                "contact referee observation requires wrench and contact labels "
                "in the training dataset"
            )
        contact_referee, contact_config = load_wrench_contact_referee(
            args.contact_referee_checkpoint,
            device=device,
        )
        contact_probabilities = predict_wrench_contact_referee(
            contact_referee,
            data,
            device=device,
            window=int(contact_config.get("window", 16)),
        )
        contact_window = int(contact_config.get("window", 16))
        data.contact = (
            contact_probabilities[:, :1] >= 0.5
        ).float()
        data.lift_ready = (
            contact_probabilities[:, 1:2] >= 0.5
        ).float()
        contact_observation = True
        contact_referee_labels = str(args.contact_referee_checkpoint)
        print(
            "added frozen contact referee predictions to ACT state: "
            f"{args.contact_referee_checkpoint}"
        )
    elif (
        args.contact_observation
        and data.contact is not None
        and data.lift_ready is not None
    ):
        raise ValueError(
            "dataset contains contact/lift_ready labels; pass "
            "--contact-referee-checkpoint so ACT training and inference use "
            "the same two state features"
        )
    elif not args.contact_observation:
        data.contact = None
        data.lift_ready = None
        print("contact observation disabled: training an 8-D ACT state")
    robot_state_dim = ROBOT_STATE_DIM + (2 if contact_observation else 0)
    env_state_dim = int(data.env_states.shape[1])
    progress_use_env_state = (
        bool(args.use_env_state and not args.use_third_person)
        if args.progress_use_env_state is None
        else bool(args.progress_use_env_state)
    )
    visual_progress_condition = bool(args.use_third_person)
    image_augment_config = (
        ImageAugmentConfig().scaled(args.image_augment_strength)
        if args.image_augment
        else None
    )

    policy_config = build_stack_act_config(
        device=device,
        image_size=args.image_size,
        robot_state_dim=robot_state_dim,
        use_env_state=args.use_env_state,
        env_state_dim=env_state_dim,
        condition_on_progress=args.condition_on_progress,
        use_third_person=args.use_third_person,
        use_vae=args.use_vae,
        learning_rate=args.bc_lr,
    )
    policy = ACTPolicy(policy_config).to(device)
    prefix_projector = None
    if args.prefix_conditioning:
        prefix_projector = torch.nn.Linear(
            ACTION_DIM,
            int(policy.model.config.dim_model),
        ).to(device)
    init_checkpoint = None
    if args.init_checkpoint is not None:
        init_checkpoint = torch.load(args.init_checkpoint, map_location=device)
        if args.init_progress_only:
            print(
                f"kept progress weights from {args.init_checkpoint}; "
                "policy will be trained from fresh initialization"
            )
        else:
            policy.load_state_dict(init_checkpoint["policy"])
            if (
                prefix_projector is not None
                and "prefix_projector" in init_checkpoint
            ):
                prefix_projector.load_state_dict(
                    init_checkpoint["prefix_projector"]
                )
            print(f"loaded initial ACT weights from {args.init_checkpoint}")

    if (
        args.prefix_conditioning
        and args.bc_epochs == 0
        and (
            init_checkpoint is None
            or "prefix_projector" not in init_checkpoint
        )
    ):
        print(
            "disabling prefix conditioning: the initialization checkpoint "
            "has no trained prefix_projector"
        )
        prefix_projector = None
        args.prefix_conditioning = False

    if args.progress_epochs > 0:
        print("training supervised 0-1 progress head...")
        started = time.time()
        progress_head, progress_history = train_progress_head(
            data,
            use_env_state=progress_use_env_state,
            device=device,
            epochs=args.progress_epochs,
            image_augment=image_augment_config,
        )
        print(f"progress head finished in {time.time() - started:.1f}s")
    else:
        if init_checkpoint is None or "progress_head" not in init_checkpoint:
            raise ValueError("--progress-epochs 0 requires a checkpoint with progress_head")
        from src.lerobot_stack_act import WristProgressHead

        progress_head = WristProgressHead(
            use_env_state=progress_use_env_state,
            env_state_dim=env_state_dim,
            use_third_person=args.use_third_person,
        ).to(device)
        progress_head.load_state_dict(init_checkpoint["progress_head"])
        progress_head.eval()
        progress_history = []
    progress_dataset_mae = evaluate_progress_head(progress_head, data, device=device)
    print(f"progress head dataset MAE={progress_dataset_mae:.5f}")

    if args.bc_epochs > 0:
        print("training dual-view ACT by behavior cloning...")
        started = time.time()
        bc_history = train_bc(
            policy,
            data,
            device=device,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch,
            learning_rate=args.bc_lr,
            max_batches_per_epoch=args.max_batches,
            critical_weight=args.bc_critical_weight,
            image_augment=image_augment_config,
            progress_head=(
                progress_head if visual_progress_condition else None
            ),
            use_predicted_progress=visual_progress_condition,
            prefix_projector=prefix_projector,
            prefix_max_len=args.prefix_max_length,
            prefix_probability=1.0 if args.prefix_conditioning else 0.0,
            prefix_self_probability=args.prefix_self_probability,
            prefix_weight=args.bc_prefix_weight,
            boundary_weight=args.bc_boundary_weight,
        )
        print(f"BC finished in {time.time() - started:.1f}s")
        torch.save(
            {
                "model_type": "lerobot_act_wrist_stack",
                "policy": {
                    key: value.detach().cpu()
                    for key, value in policy.state_dict().items()
                },
                "progress_head": {
                    key: value.detach().cpu()
                    for key, value in progress_head.state_dict().items()
                },
                "prefix_projector": (
                    {
                        key: value.detach().cpu()
                        for key, value in prefix_projector.state_dict().items()
                    }
                    if prefix_projector is not None
                    else None
                ),
                "config": {
                    "image_size": args.image_size,
                    "robot_state_dim": robot_state_dim,
                    "use_env_state": args.use_env_state,
                    "use_third_person": args.use_third_person,
                    "progress_use_env_state": progress_use_env_state,
                    "visual_progress_condition": visual_progress_condition,
                    "use_vae": args.use_vae,
                    "env_state_dim": env_state_dim,
                    "include_yaw": True,
                    "grasp_mode": args.grasp_mode,
                    "condition_on_progress": args.condition_on_progress,
                    "randomize_background": args.randomize_background,
                    "randomize_positions": args.randomize_positions,
                    "position_x_range": [
                        float(value) for value in args.position_x_range
                    ],
                    "position_y_range": [
                        float(value) for value in args.position_y_range
                    ],
                    "min_block_separation": float(
                        args.min_block_separation
                    ),
                    "min_stack_clearance": float(
                        args.min_stack_clearance
                    ),
                    "image_augment": args.image_augment,
                    "image_augment_config": (
                        image_augment_config.to_dict()
                        if image_augment_config is not None
                        else None
                    ),
                    "chunk_size": CHUNK,
                    "exec_horizon": EXEC,
                    "chunk_overlap_steps": args.chunk_overlap_steps,
                    "joint_smoothing_alpha": args.joint_smoothing_alpha,
                    "prefix_conditioning": args.prefix_conditioning,
                    "contact_observation": contact_observation,
                    "contact_referee_labels": contact_referee_labels,
                    "contact_referee_window": contact_window,
                },
            },
            args.output / "checkpoint_bc.pt",
        )
        print(f"wrote early BC checkpoint: {args.output / 'checkpoint_bc.pt'}")
    else:
        if init_checkpoint is None:
            raise ValueError("--bc-epochs 0 requires --init-checkpoint")
        bc_history = {
            "l1": [],
            "kl": [],
            "raw_l1": [],
            "prefix_l1": [],
            "boundary_acc": [],
        }

    reference_mean = make_reference_mean(
        policy,
        device=device,
        prefix_projector=prefix_projector,
    )
    eval_cfg = rl_config_from_args(args, env_state_dim=env_state_dim)
    eval_runtime = {
        "chunk_size": CHUNK,
        "exec_steps": EXEC,
        "overlap_steps": args.chunk_overlap_steps,
        "joint_smoothing_alpha": args.joint_smoothing_alpha,
        "prefix_conditioning": args.prefix_conditioning,
        "contact_referee": contact_referee,
        "contact_window": contact_window,
    }

    print("evaluating deterministic ACT baseline...")
    baseline = evaluate_policy(
        reference_mean,
        progress_head,
        config=eval_cfg,
        image_size=args.image_size,
        device=device,
        n_episodes=args.eval_episodes,
        seed=1000 + args.seed,
        condition_on_progress=args.condition_on_progress,
        use_third_person=args.use_third_person,
        visual_progress_condition=visual_progress_condition,
        **eval_runtime,
    )
    print("baseline ACT:", baseline)

    rl_history: list[dict[str, float]] = []
    final_eval = None
    demo_replay_count = 0
    checkpoint: dict = {
        "model_type": "lerobot_act_wrist_stack",
        "policy": policy.state_dict(),
        "progress_head": progress_head.state_dict(),
        "config": {
            "image_size": args.image_size,
            "use_env_state": args.use_env_state,
            "use_third_person": args.use_third_person,
            "progress_use_env_state": progress_use_env_state,
            "visual_progress_condition": visual_progress_condition,
            "use_vae": args.use_vae,
            "env_state_dim": env_state_dim,
            "include_yaw": True,
            "grasp_mode": args.grasp_mode,
            "condition_on_progress": args.condition_on_progress,
            "randomize_background": args.randomize_background,
            "randomize_positions": args.randomize_positions,
            "position_x_range": [
                float(value) for value in args.position_x_range
            ],
            "position_y_range": [
                float(value) for value in args.position_y_range
            ],
            "min_block_separation": float(args.min_block_separation),
            "min_stack_clearance": float(args.min_stack_clearance),
            "image_augment": args.image_augment,
            "image_augment_config": (
                image_augment_config.to_dict()
                if image_augment_config is not None
                else None
            ),
            "chunk_size": CHUNK,
            "exec_horizon": EXEC,
            "chunk_overlap_steps": args.chunk_overlap_steps,
            "joint_smoothing_alpha": args.joint_smoothing_alpha,
            "prefix_conditioning": args.prefix_conditioning,
            "prefix_max_length": args.prefix_max_length,
            "robot_state_dim": robot_state_dim,
            "contact_observation": contact_observation,
            "contact_referee_labels": contact_referee_labels,
            "contact_referee_window": contact_window,
            "action_dim": ACTION_DIM,
            "normalization": {
                "state_finger_scale": 25.0,
                "action_gripper_scale": 25.0,
                "image_mean": [0.485, 0.456, 0.406],
                "image_std": [0.229, 0.224, 0.225],
            },
        },
    }
    if prefix_projector is not None:
        checkpoint["prefix_projector"] = {
            key: value.detach().cpu()
            for key, value in prefix_projector.state_dict().items()
        }
    if args.rl_iterations > 0 and args.bc_epochs > 0:
        bc_checkpoint = dict(checkpoint)
        bc_checkpoint["policy"] = {
            key: value.detach().cpu()
            for key, value in policy.state_dict().items()
        }
        bc_checkpoint["progress_head"] = {
            key: value.detach().cpu()
            for key, value in progress_head.state_dict().items()
        }
        bc_checkpoint_path = args.output / "checkpoint_bc.pt"
        torch.save(bc_checkpoint, bc_checkpoint_path)
        print(f"wrote pre-RL BC checkpoint: {bc_checkpoint_path}")

    if args.rl_iterations > 0:
        is_recap = args.rl_algorithm == "recap_grpo"
        actor = LeRobotWristChunkActor(
            policy,
            device=device,
            init_std=args.init_std,
            gripper_std=args.gripper_std,
            ref_mean_fn=reference_mean,
            joint_max_deviation=args.max_deviation,
            gripper_max_deviation=args.gripper_max_deviation,
            num_advantage_classes=3 if is_recap else 0,
            condition_on_progress=args.condition_on_progress,
        )
        loaded_prefix_from_actor = False
        if args.init_actor_checkpoint is not None:
            previous = torch.load(args.init_actor_checkpoint, map_location=device)
            if "actor" not in previous:
                raise ValueError(f"No actor state in {args.init_actor_checkpoint}")
            loaded_prefix_from_actor = any(
                key.startswith("model.prefix_proj.")
                for key in previous["actor"]
            )
            loaded = actor.load_state_dict(previous["actor"], strict=False)
            incompatible_missing = [
                key
                for key in loaded.missing_keys
                if not key.startswith("advantage_embedding.")
            ]
            incompatible_unexpected = [
                key
                for key in loaded.unexpected_keys
                if not key.startswith("advantage_embedding.")
            ]
            if incompatible_missing or incompatible_unexpected:
                raise RuntimeError(
                    "incompatible actor checkpoint: "
                    f"missing={incompatible_missing}, unexpected={incompatible_unexpected}"
                )
            if loaded.missing_keys or loaded.unexpected_keys:
                print(
                    "loaded compatible actor weights; advantage embedding was "
                    "initialized for the selected algorithm"
                )
            else:
                print(f"continued RL actor from {args.init_actor_checkpoint}")
        if prefix_projector is not None and not loaded_prefix_from_actor:
            actor.model.prefix_proj.load_state_dict(
                prefix_projector.state_dict()
            )

        if args.freeze_actor_backbone:
            if not is_recap:
                raise ValueError(
                    "--freeze-actor-backbone requires advantage conditioning"
                )
            actor.set_trainable_scope(freeze_backbone=True)
            print(
                "froze ACT backbone; advantage embedding and prefix projector "
                "remain trainable"
            )

        def actor_eval_mean(
            policy_batch,
            *,
            prefix=None,
            prefix_len=0,
        ):
            if is_recap:
                return actor.mean(
                    policy_batch,
                    prefix=prefix,
                    prefix_len=prefix_len,
                    advantage_class=actor.positive_advantage_class,
                )
            return actor.mean(
                policy_batch,
                prefix=prefix,
                prefix_len=prefix_len,
            )

        train_env = FrankaStackWristVectorEnv(
            n_envs=args.n_envs,
            config=eval_cfg,
            seed=2000 + args.seed,
            image_size=args.image_size,
            use_third_person=args.use_third_person,
            contact_referee=contact_referee,
            contact_window=contact_window,
        )
        if is_recap:
            trainer = StackRecapGRPOTrainer(
                actor=actor,
                env=train_env,
                ref_mean_fn=reference_mean,
                device=device,
                chunk_steps=EXEC,
                horizon=args.horizon,
                actor_lr=args.actor_lr,
                value_lr=args.critic_lr,
                behavior_loss_weight=args.behavior_weight,
                smoothness_loss_weight=args.actor_smoothness_weight,
                boundary_smoothness_weight=(
                    args.boundary_smoothness_weight
                    if args.prefix_conditioning
                    else 0.0
                ),
                boundary_prefix_steps=args.prefix_max_length,
                replay_capacity=args.replay_capacity,
                condition_on_progress=args.condition_on_progress,
                progress_head=progress_head,
                use_predicted_progress=visual_progress_condition,
                task_signal_gate=args.grpo_task_signal_gate,
                full_episode_groups=args.grpo_full_episode_groups,
                image_augment=image_augment_config,
                seed=args.seed,
            )
            demo_replay_count = trainer.add_demonstrations(
                data,
                advantage_class=actor.neutral_advantage_class,
                limit=args.demo_replay_limit,
            )
            print(
                f"seeded RECAP replay with {demo_replay_count} demonstration chunks "
                f"(capacity={args.replay_capacity})"
            )
        else:
            trainer = StackPPOTrainer(
                actor=actor,
                env=train_env,
                ref_mean_fn=reference_mean,
                device=device,
                chunk_steps=EXEC,
                horizon=args.horizon,
                behavior_penalty=args.behavior_penalty,
                behavior_loss_weight=args.behavior_weight,
                smoothness_loss_weight=args.actor_smoothness_weight,
                boundary_smoothness_weight=(
                    args.boundary_smoothness_weight
                    if args.prefix_conditioning
                    else 0.0
                ),
                boundary_prefix_steps=args.prefix_max_length,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                condition_on_progress=args.condition_on_progress,
                progress_head=progress_head,
                use_predicted_progress=visual_progress_condition,
            )

        best_actor_state = {
            key: value.detach().cpu().clone() for key, value in actor.state_dict().items()
        }
        best_eval = baseline
        best_score = selection_score(baseline)
        best_iteration = 0
        if args.init_actor_checkpoint is not None:
            initial_actor_eval = evaluate_policy(
                actor_eval_mean,
                progress_head,
                config=eval_cfg,
                image_size=args.image_size,
                device=device,
                n_episodes=args.eval_episodes,
                seed=1000 + args.seed,
                condition_on_progress=args.condition_on_progress,
                use_third_person=args.use_third_person,
                visual_progress_condition=visual_progress_condition,
                **eval_runtime,
            )
            print(f"initial continued actor eval: {initial_actor_eval}")
            if selection_score(initial_actor_eval) > best_score:
                best_eval = initial_actor_eval
                best_score = selection_score(initial_actor_eval)
                best_actor_state = {
                    key: value.detach().cpu().clone()
                    for key, value in actor.state_dict().items()
                }

        algorithm_label = "RECAP+GRPO" if is_recap else "PPO"
        print(f"starting chunk-level {algorithm_label} post-training...")
        started = time.time()
        try:
            for iteration in range(args.rl_iterations):
                critic_only = iteration < args.critic_warmup
                if is_recap:
                    stats = trainer.train_step(
                        value_epochs=args.critic_epochs,
                        value_batch_size=args.critic_batch,
                        recap_epochs=args.recap_epochs,
                        recap_batch_size=args.recap_batch,
                        grpo_epochs=args.grpo_epochs,
                        group_size=args.group_size,
                        group_rollout_chunks=args.group_rollout_chunks,
                        positive_weight=args.positive_weight,
                        use_recap=args.use_recap and not critic_only,
                        use_grpo=args.use_grpo and not critic_only,
                    )
                else:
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
                    update_detail = (
                        f"recap={stats.get('recap_action_loss', 0.0):.4f} "
                        f"grpo={stats.get('grpo_policy_loss', 0.0):.4f}"
                        if is_recap
                        else f"policy={stats.get('policy_loss', 0.0):.4f}"
                    )
                    print(
                        f"RL iter {iteration + 1}/{args.rl_iterations}"
                        f"{' [critic warmup]' if critic_only else ''}: "
                        f"reward={stats['mean_reward']:.4f} "
                        f"{update_detail} "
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
                        actor_eval_mean,
                        progress_head,
                        config=eval_cfg,
                        image_size=args.image_size,
                        device=device,
                        n_episodes=min(8, args.eval_episodes),
                        seed=1000 + args.seed,
                        condition_on_progress=args.condition_on_progress,
                        use_third_person=args.use_third_person,
                        visual_progress_condition=visual_progress_condition,
                        **eval_runtime,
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
            actor_eval_mean,
            progress_head,
            config=eval_cfg,
            image_size=args.image_size,
            device=device,
            n_episodes=args.eval_episodes,
            seed=1000 + args.seed,
            condition_on_progress=args.condition_on_progress,
            use_third_person=args.use_third_person,
            visual_progress_condition=visual_progress_condition,
            **eval_runtime,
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
            actor_eval_mean,
            progress_head,
            config=eval_cfg,
            image_size=args.image_size,
            device=device,
            n_episodes=args.eval_episodes,
            seed=1000 + args.seed,
            condition_on_progress=args.condition_on_progress,
            use_third_person=args.use_third_person,
            visual_progress_condition=visual_progress_condition,
            **eval_runtime,
        )
        print(f"single-pass ACT-RL eval: {single_pass_eval}")
        checkpoint["actor"] = actor.state_dict()
        checkpoint["single_pass_eval"] = single_pass_eval
        checkpoint["rl_config"] = {
            "algorithm": args.rl_algorithm,
            "num_advantage_classes": 3 if is_recap else 0,
            "deployment_advantage_class": (
                actor.positive_advantage_class if is_recap else None
            ),
            "max_deviation": args.max_deviation,
            "gripper_max_deviation": args.gripper_max_deviation,
            "init_std": args.init_std,
            "gripper_std": args.gripper_std,
            "freeze_actor_backbone": args.freeze_actor_backbone,
            "grpo_task_signal_gate": args.grpo_task_signal_gate,
            "grpo_full_episode_groups": args.grpo_full_episode_groups,
            "n_envs": args.n_envs,
            "horizon": args.horizon,
            "ppo_epochs": args.ppo_epochs,
            "behavior_penalty": args.behavior_penalty,
            "behavior_weight": args.behavior_weight,
            "actor_smoothness_weight": args.actor_smoothness_weight,
            "boundary_smoothness_weight": args.boundary_smoothness_weight,
            "boundary_prefix_steps": args.prefix_max_length,
            "critic_warmup": args.critic_warmup,
            "recap_epochs": args.recap_epochs,
            "recap_batch": args.recap_batch,
            "grpo_epochs": args.grpo_epochs,
            "group_size": args.group_size,
            "group_rollout_chunks": args.group_rollout_chunks,
            "positive_weight": args.positive_weight,
            "replay_capacity": args.replay_capacity,
            "demo_replay_count": demo_replay_count,
            "use_recap": args.use_recap,
            "use_grpo": args.use_grpo,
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
            "final_prefix_l1": (
                bc_history.get("prefix_l1", [None])[-1]
                if bc_history.get("prefix_l1")
                else None
            ),
            "final_boundary_acc": (
                bc_history.get("boundary_acc", [None])[-1]
                if bc_history.get("boundary_acc")
                else None
            ),
            "l1": bc_history["l1"],
            "kl": bc_history["kl"],
            "prefix_l1": bc_history.get("prefix_l1", []),
            "boundary_acc": bc_history.get("boundary_acc", []),
        },
        "progress_training": {
            "dataset_mae": progress_dataset_mae,
            "mse": progress_history,
        },
        "baseline_act": baseline,
        "rl_algorithm": args.rl_algorithm,
        "demo_replay_count": demo_replay_count if args.rl_iterations > 0 else 0,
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
