from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Watch the ACT-RL Franka checkpoint in the MuJoCo viewer.

Loads ``results/franka/lerobot_rl/checkpoint.pt`` and replays it, either the
frozen BC baseline or the RL actor with its deviation clamp.

On macOS the native MuJoCo passive viewer requires the ``mjpython`` launcher::

    uv run --project /path/to/lerobot-v0.7 --with mujoco \
        mjpython view_franka_lerobot_rl.py --policy rl --episodes 3

Under plain ``python`` the script falls back to an OpenCV window (``--backend
auto``, the default); ``--backend mujoco`` forces the native viewer and
``--backend opencv`` forces the OpenCV window.  Use ``--headless`` to run
without a window (e.g. over SSH).

Close the window (or press q / Esc) to stop.
"""


import os

# macOS bundles multiple OpenMP runtimes (torch / mujoco / cv2).  Set these
# before importing them so a plain `mjpython ...` invocation does not abort
# with "Initializing libomp.dylib, but found libomp.dylib already initialized".
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time

import cv2
import mujoco
import mujoco.viewer
import torch

torch.set_num_threads(1)

from lerobot.policies.act.modeling_act import ACTPolicy

from src.franka_pick_env import FrankaConfig, FrankaPickEnv
from src.lerobot_act import EXEC, LeRobotChunkActor, build_config, make_reference_mean


CHECKPOINT = "results/franka/lerobot_rl/checkpoint.pt"
MJPYTHON_HINT = (
    "The native MuJoCo passive viewer needs mjpython on macOS. Run:\n"
    "  uv run --project /path/to/lerobot-v0.7 --with mujoco \\\n"
    "    mjpython view_franka_lerobot_rl.py --policy rl --episodes 3\n"
    "or keep plain python and let it use the OpenCV window."
)


def load_mean_fn(which: str, device: str = "cpu"):
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    policy = ACTPolicy(build_config(device)).to(device)
    policy.model.load_state_dict(ckpt["reference"])
    reference_mean = make_reference_mean(policy, device=device)

    if which == "baseline":
        return reference_mean

    actor = LeRobotChunkActor(
        policy,
        device=device,
        ref_mean_fn=reference_mean,
        max_deviation=float(ckpt.get("max_deviation", 0.003)),
    )
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    return actor.mean


def configure_camera(cam) -> None:
    cam.lookat[:] = [0.35, 0.0, 0.22]
    cam.distance = 1.1
    cam.azimuth = 135.0
    cam.elevation = -22.0


class PassiveMuJoCoViewer:
    def __init__(self, env: FrankaPickEnv):
        self.viewer = mujoco.viewer.launch_passive(env.model, env.data)
        configure_camera(self.viewer.cam)

    def is_running(self) -> bool:
        return self.viewer.is_running()

    def sync(self) -> None:
        self.viewer.sync()

    def close(self) -> None:
        self.viewer.close()


class OpenCVViewer:
    """Fallback window for plain python on macOS, where launch_passive needs mjpython."""

    def __init__(self, env: FrankaPickEnv, width: int = 640, height: int = 480):
        self.env = env
        self.renderer = mujoco.Renderer(env.model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        configure_camera(self.cam)
        self.title = "ACT-RL Franka"
        self.running = True
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)

    def is_running(self) -> bool:
        return self.running

    def sync(self) -> None:
        self.renderer.update_scene(self.env.data, camera=self.cam)
        frame = self.renderer.render()
        cv2.imshow(self.title, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(1) & 0xFF
        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = 0
        if key in (27, ord("q")) or visible < 1:
            self.running = False

    def close(self) -> None:
        self.renderer.close()
        cv2.destroyAllWindows()


def make_viewer(env: FrankaPickEnv, backend: str):
    if backend in ("auto", "mujoco"):
        try:
            viewer = PassiveMuJoCoViewer(env)
            print("Using the native MuJoCo viewer.")
            return viewer
        except RuntimeError as exc:
            if backend == "mujoco":
                raise SystemExit(f"{exc}\n\n{MJPYTHON_HINT}") from exc
            print(f"Native viewer unavailable ({exc}); falling back to an OpenCV window.")
            print(MJPYTHON_HINT)
    viewer = OpenCVViewer(env)
    print("Using an OpenCV window (q or Esc to quit).")
    return viewer


def run_episode(env: FrankaPickEnv, mean_fn, viewer=None, fps: float = 20.0):
    obs = env.reset()
    done = False
    steps = 0
    info = {"success": False}
    with torch.no_grad():
        while not done and steps < env.cfg.max_steps:
            if viewer is not None and not viewer.is_running():
                break
            o = torch.from_numpy(obs).float().unsqueeze(0)
            chunk = mean_fn(o)[0, :EXEC].cpu().numpy()
            for k in range(EXEC):
                started = time.time()
                obs, _, done, info = env.step(chunk[k])
                steps += 1
                if viewer is not None:
                    viewer.sync()
                    remaining = 1.0 / fps - (time.time() - started)
                    if remaining > 0:
                        time.sleep(remaining)
                if done:
                    break
    return steps, bool(info["success"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["baseline", "rl"], default="rl")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--fps", type=float, default=20.0, help="playback rate; 20 matches the control rate")
    parser.add_argument(
        "--backend",
        choices=["auto", "mujoco", "opencv"],
        default="auto",
        help="native MuJoCo viewer, OpenCV window, or auto (native, then OpenCV fallback)",
    )
    parser.add_argument("--headless", action="store_true", help="run without opening a window")
    args = parser.parse_args()

    torch.set_num_threads(1)
    mean_fn = load_mean_fn(args.policy)
    env = FrankaPickEnv(FrankaConfig(), seed=1000)

    viewer = None if args.headless else make_viewer(env, args.backend)

    try:
        for episode in range(args.episodes):
            steps, success = run_episode(env, mean_fn, viewer=viewer, fps=args.fps)
            print(f"episode {episode}: policy={args.policy} steps={steps} success={success}")
            if viewer is not None and not viewer.is_running():
                break
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
