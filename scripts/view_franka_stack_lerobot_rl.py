#!/usr/bin/env python3
"""Visualize LeRobot wrist-camera stacking ACT / ACT-RL inference in MuJoCo.

The native passive viewer shows the MuJoCo scene and overlays the policy mode,
episode, step, actual/predicted progress, grasp state, and final success.
``--viewer-camera wrist`` switches the view to the wrist camera used by the
policy.  On macOS launch with ``mjpython`` so MuJoCo's Cocoa window can start.

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline --project /path/to/lerobot-v0.7 --with mujoco \
        mjpython scripts/view_franka_stack_lerobot_rl.py \
        --checkpoint results/franka/stack_lerobot/rl_recap_grpo/checkpoint.pt \
        --policy act_rl --episodes 3
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from src.franka_stack_env import (
    FrankaStackEnv,
    StackConfig,
    ThirdPersonCameraRenderer,
    WristCameraRenderer,
    load_stack_model,
)
from src.lerobot_stack_act import (
    EXEC,
    IMAGE_KEY,
    PROGRESS_KEY,
    ROBOT_STATE_DIM,
    THIRD_PERSON_IMAGE_KEY,
    raw_obs_to_policy_batch,
    scale_actions,
    unscale_actions,
)
from src.lerobot_stack_eval import load_stack_checkpoint
from src.stack_chunk_controller import (
    ChunkExecutionConfig,
    ChunkedActionController,
)
from src.stack_referee import (
    SequentialRefereeGate,
    load_visual_referee,
    third_person_stack_geometry_evidence,
)
from src.stack_contact_referee import (
    load_wrench_contact_referee,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot/rl_recap_grpo/checkpoint.pt",
    )
    parser.add_argument(
        "--policy",
        choices=["act", "act_rl", "act_rl_single_pass"],
        default="act_rl_single_pass",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="optional route label shown in the viewer instead of --policy",
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["auto", "cpu", "mps", "cuda"],
        help="use CPU by default; mjpython and MPS can contend for macOS Metal",
    )
    parser.add_argument("--fps", type=float, default=40.0)
    parser.add_argument(
        "--viewer-camera",
        choices=["world", "wrist"],
        default="world",
        help="camera shown in the native MuJoCo viewer",
    )
    parser.add_argument(
        "--wrist-view-size",
        type=int,
        default=320,
        help="size of the live wrist-camera overlay; 0 disables it",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--chunk-overlap-steps",
        type=int,
        default=None,
        help="override old/new action overlap length",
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
        help="vision-only ordered-stage referee; defaults to sibling referee.pt",
    )
    parser.add_argument(
        "--referee-threshold",
        type=float,
        default=0.99,
        help="minimum stage-1.0 probability before completion can confirm",
    )
    parser.add_argument(
        "--referee-confirm-updates",
        type=int,
        default=5,
        help="consecutive ordered-stage updates required for each transition",
    )
    parser.add_argument(
        "--stop-on-referee",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stop ACT inference when the referee confirms stage 1.0",
    )
    parser.add_argument(
        "--log-referee",
        action="store_true",
        help="print raw visual-referee evidence at every policy update",
    )
    parser.add_argument(
        "--contact-referee-checkpoint",
        type=Path,
        default=None,
        help="six-axis wrench contact/lift-ready referee",
    )
    return parser.parse_args()


def configure_viewer(viewer, camera: str) -> None:
    if camera == "wrist":
        camera_id = mujoco.mj_name2id(
            viewer.m,
            mujoco.mjtObj.mjOBJ_CAMERA,
            "wrist",
        )
        if camera_id < 0:
            raise RuntimeError("The MuJoCo model has no 'wrist' camera")
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = camera_id
    else:
        viewer.cam.lookat[:] = [0.46, 0.07, 0.14]
        viewer.cam.distance = 1.20
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0


def wrist_overlay_rect(viewport, requested_size: int, margin: int = 16):
    """Create a square bottom-right rectangle fully inside the viewport."""
    fit_size = max(
        1,
        min(int(viewport.width), int(viewport.height)) - 2 * margin,
    )
    overlay_size = max(1, min(int(requested_size), fit_size))
    return mujoco.MjrRect(
        max(margin, int(viewport.width) - overlay_size - margin),
        margin,
        overlay_size,
        overlay_size,
    )


def dual_camera_overlay_rects(
    viewport,
    requested_size: int,
    margin: int = 16,
    gap: int = 12,
):
    """Place wrist (left) and third-person (right) overlays at bottom-right."""
    max_by_height = max(1, int(viewport.height) - 2 * margin)
    max_by_width = max(
        1,
        (int(viewport.width) - 2 * margin - gap) // 2,
    )
    overlay_size = max(
        1,
        min(int(requested_size), max_by_height, max_by_width),
    )
    right_x = max(margin, int(viewport.width) - overlay_size - margin)
    wrist_x = max(margin, right_x - gap - overlay_size)
    return (
        mujoco.MjrRect(wrist_x, margin, overlay_size, overlay_size),
        mujoco.MjrRect(right_x, margin, overlay_size, overlay_size),
    )


def resize_square_rgb(image: np.ndarray, size: int) -> np.ndarray:
    """Exact square downsample without changing aspect ratio."""
    if image.shape[0] == size and image.shape[1] == size:
        return image
    rows = np.linspace(0, image.shape[0] - 1, size).round().astype(np.int32)
    cols = np.linspace(0, image.shape[1] - 1, size).round().astype(np.int32)
    return image[np.ix_(rows, cols)]


def sync_viewer(
    viewer,
    env: FrankaStackEnv,
    *,
    policy: str,
    episode: int,
    episodes: int,
    steps: int,
    predicted_progress: float,
    contact_probability: float = 0.0,
    lift_ready_probability: float = 0.0,
    wrist_renderer: WristCameraRenderer | None = None,
    third_person_renderer: ThirdPersonCameraRenderer | None = None,
    success: bool = False,
) -> None:
    images: list[tuple[mujoco.MjrRect, np.ndarray]] = []
    if wrist_renderer is not None and third_person_renderer is not None:
        wrist_rgb = wrist_renderer.render(env.data)
        third_rgb = third_person_renderer.render(env.data)
        wrist_rect, third_rect = dual_camera_overlay_rects(
            viewer.viewport,
            wrist_rgb.shape[0],
        )
        images = [
            (
                wrist_rect,
                resize_square_rgb(wrist_rgb, int(wrist_rect.width)),
            ),
            (
                third_rect,
                resize_square_rgb(third_rgb, int(third_rect.width)),
            ),
        ]
    elif wrist_renderer is not None:
        wrist_rgb = wrist_renderer.render(env.data)
        image_rect = wrist_overlay_rect(
            viewer.viewport,
            wrist_rgb.shape[0],
        )
        images = [
            (
                image_rect,
                resize_square_rgb(wrist_rgb, int(image_rect.width)),
            )
        ]
    if images:
        # MuJoCo's native Handle expects a list for multiple overlays.  A tuple
        # is reserved for the single (rect, image) shorthand.
        viewer.set_images(images)
    font = mujoco.mjtFontScale.mjFONTSCALE_100
    pip_label = (
        "PiP: wrist (left) | third-person (right)"
        if wrist_renderer is not None and third_person_renderer is not None
        else "PiP: wrist"
    )
    viewer.set_texts(
        [
            (
                font,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                f"policy: {policy}",
                f"episode: {episode}/{episodes}  step: {steps}",
            ),
            (
                font,
                mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                (
                    f"progress actual: {env.progress():.2f}\n"
                    f"predicted: {predicted_progress:.2f}\n"
                    f"contact: {contact_probability:.2f} "
                    f"lift_ready: {lift_ready_probability:.2f}"
                ),
                pip_label,
            ),
            (
                font,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                f"grasped: {env._grasped_name or 'none'}",
                f"success: {success}",
            ),
        ]
    )
    viewer.sync()


@torch.inference_mode()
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

    bundle = load_stack_checkpoint(args.checkpoint, device=device)
    actor = bundle["actor"]
    deployment_class = bundle.get("deployment_advantage_class")
    overlap_steps = (
        int(args.chunk_overlap_steps)
        if args.chunk_overlap_steps is not None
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
    referee_checkpoint = args.referee_checkpoint
    if referee_checkpoint is None:
        sibling_referee = args.checkpoint.parent / "referee.pt"
        if sibling_referee.exists():
            referee_checkpoint = sibling_referee
    referee = None
    if referee_checkpoint is not None:
        referee, referee_config = load_visual_referee(
            referee_checkpoint,
            device=device,
        )
        print(
            f"loaded visual referee: {referee_checkpoint} "
            f"(labels={referee_config.get('labels_source', 'unknown')})"
        )
    contact_referee_checkpoint = args.contact_referee_checkpoint
    if contact_referee_checkpoint is None:
        sibling_contact_referee = args.checkpoint.parent / "contact_referee.pt"
        if sibling_contact_referee.exists():
            contact_referee_checkpoint = sibling_contact_referee
    contact_referee = None
    contact_referee_config = {}
    if contact_referee_checkpoint is not None:
        contact_referee, contact_referee_config = (
            load_wrench_contact_referee(
                contact_referee_checkpoint,
                device=device,
            )
        )
        print(
            f"loaded contact referee: {contact_referee_checkpoint} "
            f"(window={contact_referee_config.get('window', 16)})"
        )

    def conditioned_mean(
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

    if args.policy == "act":
        mean_fn = bundle["reference_mean"]
    elif args.policy == "act_rl":
        if actor is None:
            raise ValueError("Checkpoint has no ACT-RL actor")
        actor.ref_mean_fn = bundle["reference_mean"]
        mean_fn = conditioned_mean
    else:
        if actor is None:
            raise ValueError("Checkpoint has no ACT-RL actor")
        actor.ref_mean_fn = None
        mean_fn = conditioned_mean

    model = load_stack_model()
    cfg = StackConfig(
        randomize=True,
        randomize_yaw=bundle["include_yaw"],
        include_yaw=bundle["include_yaw"],
        include_block_state=bundle["env_state_dim"] >= 16,
        require_grasp_alignment=bundle["include_yaw"],
        grasp_mode=bundle["grasp_mode"],
        randomize_background=bool(bundle.get("randomize_background", False)),
    )
    # Reuse one MjData so the passive viewer can read live simulator state
    # directly without cross-thread copies.
    env = FrankaStackEnv(cfg, seed=args.seed, model=model)
    exec_horizon = int(bundle["exec_horizon"])
    viewer = None
    if not args.headless:
        try:
            viewer = mujoco.viewer.launch_passive(model, env.data)
            configure_viewer(viewer, args.viewer_camera)
        except Exception as exc:
            raise SystemExit(
                "Could not open the native MuJoCo viewer. On macOS run with "
                "'uv run ... mjpython scripts/view_franka_stack_lerobot_rl.py', "
                "or use --headless."
            ) from exc

    total_success = 0
    try:
        for episode in range(args.episodes):
            obs = env.reset(seed=args.seed + episode)
            done = False
            steps = 0
            wrist_renderer = WristCameraRenderer(model, size=bundle["image_size"])
            third_person_renderer = (
                ThirdPersonCameraRenderer(
                    model,
                    size=bundle["image_size"],
                )
                if bundle["use_third_person"]
                else None
            )
            wrist_view_renderer = (
                WristCameraRenderer(model, size=args.wrist_view_size)
                if not args.headless and args.wrist_view_size > 0
                else None
            )
            third_person_view_renderer = (
                ThirdPersonCameraRenderer(model, size=args.wrist_view_size)
                if (
                    not args.headless
                    and args.wrist_view_size > 0
                    and third_person_renderer is not None
                )
                else None
            )

            controller = ChunkedActionController(
                ChunkExecutionConfig(
                    chunk_size=int(bundle["chunk_size"]),
                    exec_horizon=exec_horizon,
                    overlap_steps=overlap_steps,
                    joint_smoothing_alpha=smoothing_alpha,
                ),
                initial_action=obs[:ROBOT_STATE_DIM],
            )
            contact_window = int(contact_referee_config.get("window", 16))
            wrench_history = deque(
                [env.gripper_wrench().copy()] * contact_window,
                maxlen=contact_window,
            )
            contact_probability = 0.0
            lift_ready_probability = 0.0
            referee_gate = (
                SequentialRefereeGate(
                    confirm_updates=args.referee_confirm_updates,
                    completion_threshold=args.referee_threshold,
                )
                if referee is not None
                else None
            )
            referee_stopped = False
            predicted_progress = 0.0
            started = time.perf_counter()
            try:
                while steps < cfg.max_steps and (referee is not None or not done):
                    if controller.needs_prediction:
                        rgb = wrist_renderer.render(env.data)
                        image = (
                            torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0)
                            / 255.0
                        )
                        robot_state = obs[:ROBOT_STATE_DIM]
                        if contact_referee is not None:
                            prediction = contact_referee.predict(
                                torch.from_numpy(
                                    np.asarray(
                                        wrench_history,
                                        dtype=np.float32,
                                    )
                                ).unsqueeze(0).to(
                                    next(contact_referee.parameters()).device
                                )
                            )
                            contact_probability = float(
                                prediction.contact_probability[0].item()
                            )
                            lift_ready_probability = float(
                                prediction.lift_ready_probability[0].item()
                            )
                            robot_state = np.concatenate(
                                [
                                    robot_state,
                                    np.asarray(
                                        [
                                            float(contact_probability >= 0.5),
                                            float(
                                                lift_ready_probability >= 0.5
                                            ),
                                        ],
                                        dtype=np.float32,
                                    ),
                                ]
                            )
                        raw_obs = {
                            OBS_STATE: torch.from_numpy(robot_state)
                            .float()
                            .unsqueeze(0),
                            OBS_ENV_STATE: torch.from_numpy(
                                obs[ROBOT_STATE_DIM:]
                            )
                            .float()
                            .unsqueeze(0),
                            IMAGE_KEY: image,
                        }
                        if third_person_renderer is not None:
                            third_rgb = third_person_renderer.render(env.data)
                            raw_obs[THIRD_PERSON_IMAGE_KEY] = (
                                torch.from_numpy(
                                    third_rgb.transpose(2, 0, 1)
                                )
                                .float()
                                .unsqueeze(0)
                                / 255.0
                            )
                        head_obs = {
                            key: value.to(device)
                            for key, value in raw_obs.items()
                        }
                        if referee is not None:
                            assert referee_gate is not None
                            referee_prediction = referee.predict(head_obs)
                            gate_state = referee_gate.update(
                                referee_prediction
                            )
                            if args.log_referee:
                                completion_probability = (
                                    float(
                                        referee_prediction
                                        .batch_complete_probability[0]
                                        .item()
                                    )
                                )
                                geometry = bool(
                                    referee_prediction
                                    .third_person_geometry_complete is not None
                                    and referee_prediction
                                    .third_person_geometry_complete[0]
                                    .item()
                                )
                                geometry_evidence = (
                                    third_person_stack_geometry_evidence(
                                        head_obs[THIRD_PERSON_IMAGE_KEY]
                                    )
                                )
                                print(
                                    f"referee step={steps} "
                                    f"actual={env.progress():.2f} "
                                    f"raw_stage="
                                    f"{int(referee_prediction.stage[0])} "
                                    f"complete_p="
                                    f"{completion_probability:.4f} "
                                    f"geometry={geometry} "
                                    f"geom_x="
                                    f"{float(geometry_evidence['x_spread'][0]):.4f} "
                                    f"geom_gaps="
                                    f"{float(geometry_evidence['red_green_gap'][0]):.4f}/"
                                    f"{float(geometry_evidence['green_blue_gap'][0]):.4f} "
                                    f"confirmed={gate_state.stage} "
                                    f"pending="
                                    f"{gate_state.pending_stage}/"
                                    f"{gate_state.pending_updates}"
                                )
                            predicted_progress = gate_state.score
                            if args.stop_on_referee and gate_state.complete:
                                referee_stopped = True
                                break
                        else:
                            predicted_progress = float(
                                bundle["progress_head"](head_obs).item()
                            )
                        raw_obs[PROGRESS_KEY] = torch.tensor(
                            [[
                                predicted_progress
                                if (
                                    referee is not None
                                    or bundle["visual_progress_condition"]
                                )
                                else env.progress()
                            ]],
                            dtype=torch.float32,
                        )
                        policy_batch = raw_obs_to_policy_batch(
                            raw_obs,
                            device=device,
                            condition_on_progress=bundle[
                                "condition_on_progress"
                            ],
                        )
                        prefix_raw, prefix_len = (
                            controller.prefix_for_prediction(
                                use_prefix_conditioning=prefix_conditioning,
                            )
                        )
                        if prefix_len > 0:
                            prefix_scaled = scale_actions(
                                torch.from_numpy(prefix_raw).float()
                            ).to(device).unsqueeze(0)
                            predicted = mean_fn(
                                policy_batch,
                                prefix=prefix_scaled,
                                prefix_len=prefix_len,
                            )
                        else:
                            predicted = mean_fn(policy_batch)
                        controller.commit_prediction(
                            unscale_actions(
                                predicted[
                                    0,
                                    : int(bundle["chunk_size"]),
                                ]
                            )
                            .cpu()
                            .numpy()
                        )

                    obs, _, done, _ = env.step(controller.pop_action())
                    wrench_history.append(env.gripper_wrench().copy())
                    steps += 1

                    if not args.headless:
                        tick = time.perf_counter()
                        if viewer is None or not viewer.is_running():
                            raise KeyboardInterrupt
                        sync_viewer(
                            viewer,
                            env,
                            policy=args.label or args.policy,
                            episode=episode + 1,
                            episodes=args.episodes,
                            steps=steps,
                            predicted_progress=predicted_progress,
                            contact_probability=contact_probability,
                            lift_ready_probability=lift_ready_probability,
                            wrist_renderer=wrist_view_renderer,
                            third_person_renderer=third_person_view_renderer,
                        )
                        remaining = 1.0 / args.fps - (time.perf_counter() - tick)
                        if remaining > 0:
                            time.sleep(remaining)
            finally:
                wrist_renderer.close()
                if third_person_renderer is not None:
                    third_person_renderer.close()
                if wrist_view_renderer is not None:
                    wrist_view_renderer.close()
                if third_person_view_renderer is not None:
                    third_person_view_renderer.close()

            ok = env.success()
            referee_ok = bool(
                referee_gate is not None and referee_gate.complete
            )
            reported_ok = (
                referee_ok
                if referee is not None and args.stop_on_referee
                else ok
            )
            total_success += int(reported_ok)
            elapsed = time.perf_counter() - started
            print(
                f"episode {episode + 1}: referee_success={referee_ok} "
                f"ground_truth_success={ok} progress={env.progress():.2f} "
                f"steps={steps} referee_stopped={referee_stopped} "
                f"elapsed={elapsed:.2f}s"
            )
            if not args.headless and viewer is not None:
                sync_viewer(
                    viewer,
                    env,
                    policy=args.label or args.policy,
                    episode=episode + 1,
                    episodes=args.episodes,
                    steps=steps,
                    predicted_progress=predicted_progress,
                    contact_probability=contact_probability,
                    lift_ready_probability=lift_ready_probability,
                    wrist_renderer=None,
                    third_person_renderer=None,
                    success=reported_ok,
                )
                time.sleep(0.3)
    except KeyboardInterrupt:
        print("viewer closed")
    finally:
        if viewer is not None:
            viewer.close()
    print(f"success: {total_success}/{args.episodes}")


if __name__ == "__main__":
    main()
