#!/usr/bin/env python3
"""Visualize LeRobot wrist-camera stacking ACT / ACT-RL inference in MuJoCo.

The OpenCV window shows the MuJoCo world view on the left and the wrist camera
feed used by the policy on the right, with actual and predicted completion
progress overlaid.

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline --project /path/to/lerobot-v0.7 --with mujoco \
        python scripts/view_franka_stack_lerobot_rl.py \
        --checkpoint results/franka/stack_lerobot/rl_recap_grpo/checkpoint.pt \
        --policy act_rl_single_pass --episodes 3
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from src.franka_stack_env import (
    FrankaStackEnv,
    StackConfig,
    WristCameraRenderer,
    load_stack_model,
)
from src.lerobot_stack_act import (
    ENV_STATE_DIM,
    EXEC,
    IMAGE_KEY,
    PROGRESS_KEY,
    ROBOT_STATE_DIM,
    raw_obs_to_policy_batch,
    unscale_actions,
)
from src.lerobot_stack_eval import load_stack_checkpoint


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
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--fps", type=float, default=40.0)
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def overlay_text(frame: np.ndarray, lines: list[str]) -> None:
    y = 26
    for line in lines:
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        y += 25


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

    def conditioned_mean(policy_batch):
        if deployment_class is None:
            return actor.mean(policy_batch)
        return actor.mean(policy_batch, advantage_class=deployment_class)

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
    cfg = StackConfig(randomize=True)
    window = "Franka stack ACT-RL (q/Esc quit)"
    if not args.headless:
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            raise SystemExit(
                "Could not open an OpenCV window. Run in a GUI session, or use "
                "--headless with scripts/evaluate_franka_stack_lerobot_rl.py."
            ) from exc

    total_success = 0
    try:
        for episode in range(args.episodes):
            env = FrankaStackEnv(cfg, seed=args.seed + episode, model=model)
            obs = env.reset(seed=args.seed + episode)
            done = False
            steps = 0
            wrist_renderer = WristCameraRenderer(model, size=bundle["image_size"])
            world_renderer = None
            world_camera = None
            if not args.headless:
                world_renderer = mujoco.Renderer(model, height=384, width=512)
                world_camera = mujoco.MjvCamera()
                world_camera.lookat[:] = [0.46, 0.07, 0.14]
                world_camera.distance = 1.20
                world_camera.azimuth = 135.0
                world_camera.elevation = -20.0

            chunk = None
            chunk_index = EXEC
            predicted_progress = 0.0
            started = time.perf_counter()
            try:
                while not done and steps < cfg.max_steps:
                    if chunk is None or chunk_index >= EXEC:
                        rgb = wrist_renderer.render(env.data)
                        image = (
                            torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0)
                            / 255.0
                        )
                        raw_obs = {
                            OBS_STATE: torch.from_numpy(obs[:ROBOT_STATE_DIM])
                            .float()
                            .unsqueeze(0),
                            OBS_ENV_STATE: torch.from_numpy(
                                obs[
                                    ROBOT_STATE_DIM : ROBOT_STATE_DIM + ENV_STATE_DIM
                                ]
                            )
                            .float()
                            .unsqueeze(0),
                            IMAGE_KEY: image,
                            PROGRESS_KEY: torch.tensor(
                                [[env.progress()]], dtype=torch.float32
                            ),
                        }
                        policy_batch = raw_obs_to_policy_batch(raw_obs, device=device)
                        chunk = (
                            unscale_actions(mean_fn(policy_batch)[0, :EXEC])
                            .cpu()
                            .numpy()
                        )
                        head_obs = {key: value.to(device) for key, value in raw_obs.items()}
                        predicted_progress = float(
                            bundle["progress_head"](head_obs).item()
                        )
                        chunk_index = 0

                    obs, _, done, _ = env.step(chunk[chunk_index])
                    chunk_index += 1
                    steps += 1

                    if not args.headless:
                        tick = time.perf_counter()
                        world_renderer.update_scene(env.data, camera=world_camera)
                        world_rgb = world_renderer.render()
                        wrist_rgb = wrist_renderer.render(env.data)
                        wrist_big = cv2.resize(
                            wrist_rgb, (384, 384), interpolation=cv2.INTER_NEAREST
                        )
                        view = np.concatenate([world_rgb, wrist_big], axis=1)
                        overlay_text(
                            view,
                            [
                                f"policy: {args.policy}",
                                f"episode: {episode + 1}/{args.episodes}  step: {steps}",
                                (
                                    f"progress actual={env.progress():.2f} "
                                    f"predicted={predicted_progress:.2f}"
                                ),
                                f"grasped: {env._grasped_name or 'none'}",
                            ],
                        )
                        cv2.imshow(window, cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
                        key = cv2.waitKey(1) & 0xFF
                        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
                        if key in (27, ord("q")) or visible < 1:
                            raise KeyboardInterrupt
                        remaining = 1.0 / args.fps - (time.perf_counter() - tick)
                        if remaining > 0:
                            time.sleep(remaining)
            finally:
                wrist_renderer.close()
                if world_renderer is not None:
                    world_renderer.close()

            ok = env.success()
            total_success += int(ok)
            elapsed = time.perf_counter() - started
            print(
                f"episode {episode + 1}: success={ok} progress={env.progress():.2f} "
                f"steps={steps} elapsed={elapsed:.2f}s"
            )
            if not args.headless:
                cv2.waitKey(300)
    except KeyboardInterrupt:
        print("viewer closed")
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
    print(f"success: {total_success}/{args.episodes}")


if __name__ == "__main__":
    main()
