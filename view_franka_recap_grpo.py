"""Visualize the Franka RECAP+GRPO checkpoint in MuJoCo.

Loads ``results_franka_recap_grpo/checkpoint.pt`` and replays the
advantage-conditioned actor with its internal ±max_deviation clamp around the
frozen BC mean.  Each episode resets the cube to a new random position.

Native macOS viewer:
    uv run --project /path/to/lerobot-v0.7 --with mujoco \\
        mjpython view_franka_recap_grpo.py --episodes 1000

Plain ``python`` falls back to an OpenCV window.
"""

from __future__ import annotations

import argparse
import time

import cv2
import mujoco
import mujoco.viewer
import torch

from src.act_model import ACTVAE
from src.franka_pick_env import FrankaConfig, FrankaPickEnv, action_dim, obs_dim
from src.recap_grpo import AdvantageConditionedChunkActor


CHECKPOINT = "results_franka_recap_grpo/checkpoint.pt"
CHUNK = 8
EXEC = 6
LATENT = 8
MAX_DEVIATION = 0.01


def load_mean_fn(policy: str = "rl", device="cpu"):
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    act = ACTVAE(obs_dim(), action_dim(), CHUNK, hidden_dim=128, latent_dim=LATENT, num_layers=2, num_heads=4)
    act.load_state_dict(ckpt["act"])
    act.eval()
    for p in act.parameters():
        p.requires_grad_(False)

    def reference_mean(obs):
        with torch.no_grad():
            z = torch.zeros(obs.shape[0], LATENT, device=obs.device)
            return act.decode(obs, z)

    actor = AdvantageConditionedChunkActor(
        act,
        init_std=0.003,
        ref_mean_fn=reference_mean,
        max_deviation=MAX_DEVIATION,
    )
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    positive = int(ckpt["positive_advantage_class"])
    if policy == "baseline":
        return reference_mean
    return lambda obs: actor.mean(obs, positive)


def configure_camera(cam):
    cam.lookat[:] = [0.35, 0.0, 0.22]
    cam.distance = 1.1
    cam.azimuth = 135.0
    cam.elevation = -22.0


class OpenCVViewer:
    def __init__(self, env, width=640, height=480):
        self.env = env
        self.renderer = mujoco.Renderer(env.model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        configure_camera(self.cam)
        self.running = True
        cv2.namedWindow("Franka RECAP+GRPO", cv2.WINDOW_NORMAL)

    def sync(self):
        self.renderer.update_scene(self.env.data, camera=self.cam)
        frame = self.renderer.render()
        cv2.imshow("Franka RECAP+GRPO", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            self.running = False

    def is_running(self):
        return self.running

    def close(self):
        self.renderer.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["baseline", "rl"], default="rl")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    mean_fn = load_mean_fn(args.policy)
    env = FrankaPickEnv(FrankaConfig(), seed=1000)

    viewer = None
    if not args.headless:
        try:
            viewer = mujoco.viewer.launch_passive(env.model, env.data)
            configure_camera(viewer.cam)
        except RuntimeError:
            viewer = OpenCVViewer(env)

    try:
        for ep in range(args.episodes):
            obs = env.reset()
            done = False
            steps = 0
            info = {"success": False}
            while not done and steps < env.cfg.max_steps:
                if viewer is not None and not viewer.is_running():
                    return
                o = torch.from_numpy(obs).float().unsqueeze(0)
                chunk = mean_fn(o)[0, :EXEC].detach().cpu().numpy()
                for k in range(EXEC):
                    start = time.time()
                    obs, _, done, info = env.step(chunk[k])
                    steps += 1
                    if viewer is not None:
                        viewer.sync()
                        remaining = 1.0 / args.fps - (time.time() - start)
                        if remaining > 0:
                            time.sleep(remaining)
                    if done:
                        break
            print(f"episode {ep}: steps={steps} success={info['success']}")
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
