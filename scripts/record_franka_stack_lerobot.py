#!/usr/bin/env python3
"""Record full three-block stacking demos in LeRobot 0.7 dataset format.

Each episode executes the complete green -> red -> blue stacking sequence.
Every frame records:

* ``observation.state``: 7 Franka joint angles + finger opening;
* ``observation.environment_state``: gripper, known stack target, grasp flag;
* ``observation.images.wrist``: offscreen wrist-camera RGB frame;
* ``observation.images.third_person``: fixed front-oblique workspace RGB frame;
* ``observation.progress``: supervised task-completion label in ``[0, 1]``;
* ``action``: 7 joint targets + open/close command.

Exact simulator block xyz and yaw are intentionally absent from the new
dataset schema.  The two images are rendered before ``env.step`` so both
views, the joint state and outgoing action describe the same control instant.

Run with LeRobot 0.7:

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline --project /path/to/lerobot-v0.7 --with mujoco \
        python scripts/record_franka_stack_lerobot.py \
        --episodes 20 --output results/franka/stack_lerobot/dataset
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from src.franka_stack_demos import generate_stack_demos
from src.franka_stack_env import (
    CUBE_NAMES,
    THIRD_PERSON_CAMERA_FOVY,
    THIRD_PERSON_CAMERA_NAME,
    THIRD_PERSON_CAMERA_POS,
    THIRD_PERSON_CAMERA_TARGET,
    StackConfig,
    ThirdPersonCameraRenderer,
    WristCameraRenderer,
    env_state_dim,
    load_stack_model,
)
from src.lerobot_stack_act import (
    CONTACT_KEY,
    LIFT_READY_KEY,
    ROBOT_STATE_DIM,
    THIRD_PERSON_IMAGE_KEY,
    WRENCH_KEY,
)


TASK = "Stack the green, red, and blue 4 cm blocks: green bottom, red middle, blue top."
IMAGE_KEY = "observation.images.wrist"
STATE_KEY = "observation.state"
ENV_STATE_KEY = "observation.environment_state"
PROGRESS_KEY = "observation.progress"
ACTION_KEY = "action"
REPO_ID = "local/franka_stack_wrist"


def build_features(
    image_size: int,
    state_dim: int,
    *,
    include_block_state: bool,
    include_third_person: bool,
) -> dict:
    env_names = ["gripper_x", "gripper_y", "gripper_z"]
    if include_block_state:
        env_names.extend(
            f"{name}_{axis}"
            for name in CUBE_NAMES
            for axis in ("x", "y", "z")
        )
    env_names.extend(["stack_x", "stack_y", "stack_z", "grasped"])
    if include_block_state:
        env_names.extend(f"{name}_yaw" for name in CUBE_NAMES)
    features = {
        STATE_KEY: {
            "dtype": "float32",
            "shape": (8,),
            "names": [f"joint_{i}" for i in range(1, 8)] + ["finger_open"],
        },
        ENV_STATE_KEY: {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": env_names,
        },
        IMAGE_KEY: {
            "dtype": "video",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channels"],
        },
        PROGRESS_KEY: {
            "dtype": "float32",
            "shape": (1,),
            "names": ["progress"],
        },
        ACTION_KEY: {
            "dtype": "float32",
            "shape": (8,),
            "names": [f"joint_target_{i}" for i in range(1, 8)] + ["gripper_target"],
        },
        WRENCH_KEY: {
            "dtype": "float32",
            "shape": (6,),
            "names": ["fx", "fy", "fz", "tx", "ty", "tz"],
        },
        CONTACT_KEY: {
            "dtype": "float32",
            "shape": (1,),
            "names": ["contact"],
        },
        LIFT_READY_KEY: {
            "dtype": "float32",
            "shape": (1,),
            "names": ["lift_ready"],
        },
    }
    if include_third_person:
        features[THIRD_PERSON_IMAGE_KEY] = {
            "dtype": "video",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channels"],
        }
    return features


def control_fps(config: StackConfig, model) -> int:
    raw = 1.0 / (float(model.opt.timestep) * int(config.substeps))
    fps = int(round(raw))
    if abs(raw - fps) > 1e-6:
        raise ValueError(f"Stack control rate {raw:.6f} Hz is not an integer; adjust substeps")
    return fps


def prepare_output(path: Path, overwrite: bool) -> None:
    path = path.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Dataset root already exists: {path}\n"
                "Choose a new --output or pass --overwrite for this generated dataset."
            )
        root = ROOT.resolve()
        if path == root or root not in path.parents:
            raise ValueError(f"Refusing to overwrite a path outside the project: {path}")
        shutil.rmtree(path)


def save_preview(path: Path, frames: list[np.ndarray]) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    strip = np.concatenate(frames, axis=1)
    cv2.imwrite(str(path), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/franka/stack_lerobot/dataset",
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument(
        "--randomize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="shuffle block slots and add jitter for every full-task episode",
    )
    parser.add_argument(
        "--randomize-positions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "sample three independent collision-free workspace positions "
            "and randomly permute them across the block colours"
        ),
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
        "--randomize-yaw",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sample each block's yaw uniformly around world z every episode",
    )
    parser.add_argument(
        "--randomize-background",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="choose a different muted floor/background colour for every episode",
    )
    parser.add_argument(
        "--include-block-state",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="include privileged exact block xyz/yaw in environment_state",
    )
    parser.add_argument(
        "--use-third-person",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="record a second fixed front-oblique workspace camera",
    )
    parser.add_argument(
        "--progress-values",
        nargs=4,
        type=float,
        default=(0.0, 0.3, 0.6, 1.0),
        metavar=("GREEN", "RED", "BLUE", "DONE"),
        help="human-specified progress label for each completion milestone",
    )
    parser.add_argument("--yaw-min", type=float, default=-math.pi)
    parser.add_argument("--yaw-max", type=float, default=math.pi)
    parser.add_argument(
        "--grasp-alignment-tol-deg",
        type=float,
        default=10.0,
        help="maximum allowed finger/block-side yaw error at grasp",
    )
    parser.add_argument(
        "--grasp-mode",
        choices=["contact", "kinematic"],
        default="contact",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-failed",
        action="store_true",
        help="also keep incomplete episodes (discarded by default for BC)",
    )
    parser.add_argument("--repo-id", default=REPO_ID)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be >= 1")

    output = args.output.resolve()
    prepare_output(output, args.overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)

    cfg = StackConfig(
        randomize=args.randomize,
        randomize_positions=args.randomize_positions,
        position_x_range=tuple(float(value) for value in args.position_x_range),
        position_y_range=tuple(float(value) for value in args.position_y_range),
        min_block_separation=args.min_block_separation,
        min_stack_clearance=args.min_stack_clearance,
        randomize_yaw=args.randomize_yaw,
        randomize_background=args.randomize_background,
        include_block_state=args.include_block_state,
        include_yaw=True,
        grasp_mode=args.grasp_mode,
        yaw_range=(args.yaw_min, args.yaw_max),
        require_grasp_alignment=True,
        grasp_alignment_tol=math.radians(args.grasp_alignment_tol_deg),
    )
    model = load_stack_model()
    fps = control_fps(cfg, model)
    state_dim = env_state_dim(
        include_yaw=cfg.include_yaw,
        include_block_state=cfg.include_block_state,
    )

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=fps,
        features=build_features(
            args.image_size,
            state_dim,
            include_block_state=cfg.include_block_state,
            include_third_person=args.use_third_person,
        ),
        root=output,
        robot_type="franka",
        use_videos=True,
        # H.264 is faster and more widely decodable than the default AV1 for
        # short offline datasets; the LeRobot metadata stays format-compatible.
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, preset="fast", g=10),
    )

    renderer: WristCameraRenderer | None = None
    third_person_renderer: ThirdPersonCameraRenderer | None = None
    preview_frames: list[np.ndarray] = []
    preview_progress: set[float] = set()
    preview_targets = (0.0, 0.3, 0.6, 1.0)
    stats = {
        "recorded": 0,
        "discarded": 0,
        "frames": 0,
        "grasp_attempts": 0,
        "aligned_grasps": 0,
        "grasp_yaw_errors": [],
        "contact_frames": 0,
        "lift_ready_frames": 0,
    }

    def frame_callback(env, obs, action, progress, episode, step) -> None:
        nonlocal renderer, third_person_renderer
        if renderer is None:
            renderer = WristCameraRenderer(env.model, size=args.image_size)
        if args.use_third_person and third_person_renderer is None:
            third_person_renderer = ThirdPersonCameraRenderer(
                env.model,
                size=args.image_size,
            )
        rgb = renderer.render(env.data)
        contact_label, lift_ready_label = env.contact_and_lift_ready(
            action[7]
        )
        stats["contact_frames"] += int(contact_label > 0.5)
        stats["lift_ready_frames"] += int(lift_ready_label > 0.5)
        if progress < 0.15:
            progress_value = args.progress_values[0]
        elif progress < 0.45:
            progress_value = args.progress_values[1]
        elif progress < 0.80:
            progress_value = args.progress_values[2]
        else:
            progress_value = args.progress_values[3]

        if episode == 0:
            key = round(float(progress), 1)
            if key in preview_targets and key not in preview_progress:
                preview_frames.append(rgb.copy())
                preview_progress.add(key)

        frame = {
                STATE_KEY: torch.from_numpy(
                    np.asarray(obs[:ROBOT_STATE_DIM], dtype=np.float32)
                ),
                ENV_STATE_KEY: torch.from_numpy(
                    np.asarray(
                        obs[
                            ROBOT_STATE_DIM : ROBOT_STATE_DIM + state_dim
                        ],
                        dtype=np.float32,
                    )
                ),
                IMAGE_KEY: rgb,
                PROGRESS_KEY: torch.tensor(
                    [float(progress_value)],
                    dtype=torch.float32,
                ),
                ACTION_KEY: torch.from_numpy(np.asarray(action, dtype=np.float32)),
                WRENCH_KEY: torch.from_numpy(env.gripper_wrench()),
                CONTACT_KEY: torch.tensor(
                    [contact_label],
                    dtype=torch.float32,
                ),
                LIFT_READY_KEY: torch.tensor(
                    [lift_ready_label],
                    dtype=torch.float32,
                ),
                "task": TASK,
            }
        if third_person_renderer is not None:
            frame[THIRD_PERSON_IMAGE_KEY] = third_person_renderer.render(
                env.data
            )
        dataset.add_frame(frame)
        stats["frames"] += 1

    def step_callback(env, action) -> None:
        info = env.last_info
        if info.get("grasp_event"):
            stats["grasp_attempts"] += 1
            stats["aligned_grasps"] += int(bool(info.get("grasp_aligned")))
            stats["grasp_yaw_errors"].append(
                float(info.get("grasp_yaw_error_rad", 0.0))
            )

    def episode_end_callback(episode, env, success) -> None:
        nonlocal renderer, third_person_renderer
        if success or args.keep_failed:
            dataset.save_episode()
            stats["recorded"] += 1
        else:
            dataset.clear_episode_buffer(delete_images=True)
            stats["discarded"] += 1
        # MuJoCo's offscreen renderer retains internal scene state across
        # resets; create a fresh renderer for every episode so identical seeds
        # and episodes remain bit-reproducible.
        if renderer is not None:
            renderer.close()
            renderer = None
        if third_person_renderer is not None:
            third_person_renderer.close()
            third_person_renderer = None
        print(
            f"episode {episode}: success={success} "
            f"saved={stats['recorded']} discarded={stats['discarded']} "
            f"frames={stats['frames']}"
        )

    started = time.time()
    try:
        generate_stack_demos(
            n_episodes=args.episodes,
            seed=args.seed,
            frame_callback=frame_callback,
            step_callback=step_callback,
            episode_end_callback=episode_end_callback,
            config=cfg,
        )
    finally:
        dataset.finalize()
        if renderer is not None:
            renderer.close()
        if third_person_renderer is not None:
            third_person_renderer.close()

    # Re-open through the official reader to prove the dataset round-trips.
    loaded = LeRobotDataset(repo_id=args.repo_id, root=output)
    sample = loaded[0]
    image = sample[IMAGE_KEY]
    if image.ndim != 3 or image.shape[0] != 3 or image.shape[1:] != (args.image_size, args.image_size):
        raise RuntimeError(f"Unexpected decoded wrist image shape: {tuple(image.shape)}")
    if args.use_third_person:
        third_image = sample[THIRD_PERSON_IMAGE_KEY]
        if (
            third_image.ndim != 3
            or third_image.shape[0] != 3
            or third_image.shape[1:] != (args.image_size, args.image_size)
        ):
            raise RuntimeError(
                "Unexpected decoded third-person image shape: "
                f"{tuple(third_image.shape)}"
            )

    preview_path = output / "wrist_preview.png"
    ordered_preview = [
        preview_frames[i]
        for i, p in enumerate(preview_targets)
        if p in preview_progress and i < len(preview_frames)
    ]
    save_preview(preview_path, ordered_preview)
    grasp_errors = stats["grasp_yaw_errors"]
    grasp_attempts = int(stats["grasp_attempts"])

    summary = {
        "repo_id": args.repo_id,
        "root": str(output),
        "fps": fps,
        "control_dt_s": 1.0 / fps,
        "image_size": args.image_size,
        "camera": "wrist",
        "third_person_camera": (
            THIRD_PERSON_CAMERA_NAME if args.use_third_person else None
        ),
        "third_person_camera_pos": list(THIRD_PERSON_CAMERA_POS),
        "third_person_camera_target": list(THIRD_PERSON_CAMERA_TARGET),
        "third_person_camera_fovy": THIRD_PERSON_CAMERA_FOVY,
        "grasp_mode": cfg.grasp_mode,
        "randomize": args.randomize,
        "randomize_positions": args.randomize_positions,
        "position_x_range": [float(value) for value in args.position_x_range],
        "position_y_range": [float(value) for value in args.position_y_range],
        "min_block_separation": float(args.min_block_separation),
        "min_stack_clearance": float(args.min_stack_clearance),
        "randomize_yaw": args.randomize_yaw,
        "randomize_background": args.randomize_background,
        "include_block_state": args.include_block_state,
        "use_third_person": args.use_third_person,
        "progress_values": [float(value) for value in args.progress_values],
        "background_colors": [
            [float(component) for component in color]
            for color in cfg.background_colors
        ],
        "yaw_range_rad": [args.yaw_min, args.yaw_max],
        "env_state_dim": state_dim,
        "grasp_alignment_tol_rad": math.radians(args.grasp_alignment_tol_deg),
        "grasp_attempts": grasp_attempts,
        "aligned_grasps": int(stats["aligned_grasps"]),
        "aligned_grasp_rate": (
            float(stats["aligned_grasps"]) / grasp_attempts
            if grasp_attempts
            else 0.0
        ),
        "mean_grasp_yaw_error_rad": (
            float(np.mean(grasp_errors)) if grasp_errors else 0.0
        ),
        "max_grasp_yaw_error_rad": (
            float(np.max(grasp_errors)) if grasp_errors else 0.0
        ),
        "seed": args.seed,
        "episodes_requested": args.episodes,
        "episodes_recorded": int(loaded.meta.total_episodes),
        "episodes_discarded": stats["discarded"],
        "frames": int(loaded.meta.total_frames),
        "contact_frames": int(stats["contact_frames"]),
        "lift_ready_frames": int(stats["lift_ready_frames"]),
        "features": list(loaded.meta.features),
        "video_backend": loaded._video_backend,
        "preview": str(preview_path),
        "elapsed_s": time.time() - started,
    }
    (output / "record_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
