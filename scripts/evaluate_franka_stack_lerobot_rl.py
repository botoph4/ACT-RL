#!/usr/bin/env python3
"""Evaluate a trained LeRobot wrist-camera stacking ACT-RL checkpoint.

Examples::

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline --project /path/to/lerobot-v0.7 --with mujoco \
        python scripts/evaluate_franka_stack_lerobot_rl.py \
        --checkpoint results/franka/stack_lerobot/rl_recap_grpo/checkpoint.pt \
        --episodes 16 --device cpu
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.franka_stack_env import StackConfig
from src.lerobot_stack_eval import evaluate_policy, load_stack_checkpoint
from src.stack_referee import load_visual_referee
from src.stack_contact_referee import load_wrench_contact_referee


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot/rl_recap_grpo/checkpoint.pt",
    )
    parser.add_argument(
        "--policies",
        default="act,act_rl,act_rl_single_pass",
        help="comma-separated subset of act,act_rl,act_rl_single_pass",
    )
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--exec-steps",
        type=int,
        default=None,
        help="override how many predicted actions are executed per chunk",
    )
    parser.add_argument(
        "--overlap-steps",
        type=int,
        default=None,
        help="override old/new chunk blending length",
    )
    parser.add_argument(
        "--joint-smoothing-alpha",
        type=float,
        default=None,
        help="override causal joint-target filter; 1 disables filtering",
    )
    parser.add_argument(
        "--prefix-conditioning",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override committed-prefix conditioning",
    )
    parser.add_argument(
        "--referee-checkpoint",
        type=Path,
        default=None,
        help="vision-only referee; defaults to sibling referee.pt when present",
    )
    parser.add_argument("--referee-threshold", type=float, default=0.99)
    parser.add_argument("--referee-confirm-updates", type=int, default=5)
    parser.add_argument(
        "--stop-on-referee",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--contact-referee-checkpoint",
        type=Path,
        default=None,
        help="six-axis wrench contact/lift-ready referee",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--randomize-background",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override checkpoint training background-randomization setting",
    )
    parser.add_argument(
        "--randomize-positions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override broad workspace position randomization",
    )
    parser.add_argument(
        "--position-x-range",
        nargs=2,
        type=float,
        default=None,
        metavar=("X_MIN", "X_MAX"),
    )
    parser.add_argument(
        "--position-y-range",
        nargs=2,
        type=float,
        default=None,
        metavar=("Y_MIN", "Y_MAX"),
    )
    parser.add_argument("--min-block-separation", type=float, default=None)
    parser.add_argument("--min-stack-clearance", type=float, default=None)
    parser.add_argument(
        "--randomize-yaw",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON output path (default: <checkpoint dir>/eval_metrics.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        device = args.device
    if device == "cpu":
        torch.set_num_threads(1)
    print(f"device: {device}")

    bundle = load_stack_checkpoint(args.checkpoint, device=device)
    referee_checkpoint = args.referee_checkpoint
    if referee_checkpoint is None:
        sibling_referee = args.checkpoint.parent / "referee.pt"
        if sibling_referee.exists():
            referee_checkpoint = sibling_referee
    referee = None
    if referee_checkpoint is not None:
        referee, _ = load_visual_referee(
            referee_checkpoint,
            device=device,
        )
        print(f"loaded visual referee: {referee_checkpoint}")
    contact_referee_checkpoint = args.contact_referee_checkpoint
    if contact_referee_checkpoint is None:
        sibling_contact_referee = args.checkpoint.parent / "contact_referee.pt"
        if sibling_contact_referee.exists():
            contact_referee_checkpoint = sibling_contact_referee
    contact_referee = None
    contact_window = 16
    if contact_referee_checkpoint is not None:
        contact_referee, contact_config = load_wrench_contact_referee(
            contact_referee_checkpoint,
            device=device,
        )
        contact_window = int(contact_config.get("window", 16))
        print(f"loaded contact referee: {contact_referee_checkpoint}")
    actor = bundle["actor"]
    deployment_class = bundle.get("deployment_advantage_class")

    def eval_actor_mean(
        policy_batch,
        *,
        prefix=None,
        prefix_len=0,
    ):
        if deployment_class is None:
            return actor.mean(
                policy_batch,
                prefix=prefix,
                prefix_len=prefix_len,
            )
        return actor.mean(
            policy_batch,
            prefix=prefix,
            prefix_len=prefix_len,
            advantage_class=deployment_class,
        )

    policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    results: dict[str, dict[str, float]] = {}
    exec_steps = (
        int(args.exec_steps)
        if args.exec_steps is not None
        else int(bundle["exec_horizon"])
    )
    overlap_steps = (
        int(args.overlap_steps)
        if args.overlap_steps is not None
        else int(bundle.get("chunk_overlap_steps", 4))
    )
    smoothing_alpha = (
        float(args.joint_smoothing_alpha)
        if args.joint_smoothing_alpha is not None
        else float(bundle.get("joint_smoothing_alpha", 1.0))
    )
    prefix_conditioning = (
        bool(args.prefix_conditioning)
        if args.prefix_conditioning is not None
        else bool(bundle.get("prefix_conditioning", False))
    )
    checkpoint_config = bundle["checkpoint"].get("config", {})
    randomize_positions = (
        bool(checkpoint_config.get("randomize_positions", False))
        if args.randomize_positions is None
        else bool(args.randomize_positions)
    )
    cfg = StackConfig(
        randomize=args.randomize,
        randomize_positions=randomize_positions,
        position_x_range=tuple(
            args.position_x_range
            if args.position_x_range is not None
            else checkpoint_config.get("position_x_range", (0.34, 0.62))
        ),
        position_y_range=tuple(
            args.position_y_range
            if args.position_y_range is not None
            else checkpoint_config.get("position_y_range", (-0.07, 0.20))
        ),
        min_block_separation=float(
            args.min_block_separation
            if args.min_block_separation is not None
            else checkpoint_config.get("min_block_separation", 0.095)
        ),
        min_stack_clearance=float(
            args.min_stack_clearance
            if args.min_stack_clearance is not None
            else checkpoint_config.get("min_stack_clearance", 0.090)
        ),
        randomize_yaw=args.randomize_yaw and bundle["include_yaw"],
        include_yaw=bundle["include_yaw"],
        include_block_state=bundle["env_state_dim"] >= 16,
        require_grasp_alignment=bundle["include_yaw"],
        grasp_mode=bundle["grasp_mode"],
        randomize_background=(
            bool(bundle["randomize_background"])
            if args.randomize_background is None
            else bool(args.randomize_background)
        ),
    )
    for policy_name in policies:
        if policy_name == "act":
            mean_fn = bundle["reference_mean"]
        elif policy_name == "act_rl":
            if actor is None:
                raise ValueError("Checkpoint has no actor for act_rl")
            actor.ref_mean_fn = bundle["reference_mean"]
            mean_fn = eval_actor_mean
        elif policy_name == "act_rl_single_pass":
            if actor is None:
                raise ValueError("Checkpoint has no actor for act_rl_single_pass")
            actor.ref_mean_fn = None
            mean_fn = eval_actor_mean
        else:
            raise ValueError(f"Unknown policy {policy_name!r}")
        metrics = evaluate_policy(
            mean_fn,
            bundle["progress_head"],
            config=cfg,
            image_size=bundle["image_size"],
            device=device,
            n_episodes=args.episodes,
            seed=args.seed,
            condition_on_progress=bundle["condition_on_progress"],
            exec_steps=exec_steps,
            chunk_size=bundle["chunk_size"],
            overlap_steps=overlap_steps,
            joint_smoothing_alpha=smoothing_alpha,
            prefix_conditioning=prefix_conditioning,
            referee=referee,
            referee_stop_threshold=args.referee_threshold,
            referee_confirm_updates=args.referee_confirm_updates,
            stop_on_referee=bool(args.stop_on_referee),
            contact_referee=contact_referee,
            contact_window=contact_window,
            use_third_person=bundle["use_third_person"],
            visual_progress_condition=bundle[
                "visual_progress_condition"
            ],
        )
        results[policy_name] = metrics
        print(policy_name, metrics)

    output = args.output or (args.checkpoint.parent / "eval_metrics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "device": device,
        "episodes": args.episodes,
        "seed": args.seed,
        "randomize": args.randomize,
        "randomize_yaw": args.randomize_yaw and bundle["include_yaw"],
        "env_state_dim": bundle["env_state_dim"],
        "grasp_mode": bundle["grasp_mode"],
        "condition_on_progress": bundle["condition_on_progress"],
        "use_third_person": bundle["use_third_person"],
        "visual_progress_condition": bundle[
            "visual_progress_condition"
        ],
        "randomize_background": cfg.randomize_background,
        "chunk_size": bundle["chunk_size"],
        "exec_horizon": bundle["exec_horizon"],
        "overlap_steps": overlap_steps,
        "joint_smoothing_alpha": smoothing_alpha,
        "prefix_conditioning": prefix_conditioning,
        "exec_steps_override": args.exec_steps,
        "image_size": bundle["image_size"],
        "results": results,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("wrote", output)


if __name__ == "__main__":
    main()
