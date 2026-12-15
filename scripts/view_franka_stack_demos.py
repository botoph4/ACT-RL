"""Watch the scripted Franka three-cube stacking demonstrations in MuJoCo.

The demo generator (``src/franka_stack_demos.py``) plans the pick-and-place
trajectories headlessly.  This script passes a callback that renders every
control step, so the viewer shows the same actions at 40 Hz.

Native macOS viewer::

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --project /path/to/lerobot-v0.7 --with mujoco \
        mjpython scripts/view_franka_stack_demos.py --episodes 2

Headless check (prints the scripted success count)::

    ... python scripts/view_franka_stack_demos.py --headless --episodes 2
"""

from __future__ import annotations

import os

# Multiple OpenMP runtimes (mujoco / cv2) on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.franka_stack_demos import generate_stack_demos


MJPYTHON_HINT = (
    "The native MuJoCo passive viewer needs mjpython on macOS. Run:\n"
    "  uv run --project /path/to/lerobot-v0.7 --with mujoco \\\n"
    "    mjpython scripts/view_franka_stack_demos.py --episodes 2\n"
    "or keep plain python and let it use the OpenCV window."
)


class StopViewing(Exception):
    """Raised when the user closes the window."""


def configure_camera(cam) -> None:
    cam.lookat[:] = [0.46, 0.07, 0.14]
    cam.distance = 1.20
    cam.azimuth = 135.0
    cam.elevation = -20.0


class PassiveStackViewer:
    def __init__(self, env, fps: float):
        self.env = env
        self.fps = fps
        self.viewer = mujoco.viewer.launch_passive(env.model, env.data)
        configure_camera(self.viewer.cam)

    def is_running(self) -> bool:
        return self.viewer.is_running()

    def sync(self) -> None:
        started = time.time()
        self.viewer.sync()
        remaining = 1.0 / self.fps - (time.time() - started)
        if remaining > 0:
            time.sleep(remaining)

    def close(self) -> None:
        self.viewer.close()


class OpenCVStackViewer:
    def __init__(self, env, fps: float, width: int = 640, height: int = 480):
        self.env = env
        self.fps = fps
        self.running = True
        self.renderer = mujoco.Renderer(env.model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        configure_camera(self.cam)
        self.title = "Franka stack demos"
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)

    def is_running(self) -> bool:
        return self.running

    def sync(self) -> None:
        started = time.time()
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
        remaining = 1.0 / self.fps - (time.time() - started)
        if remaining > 0:
            time.sleep(remaining)

    def close(self) -> None:
        self.renderer.close()
        cv2.destroyAllWindows()


class LiveViewer:
    """Callback that opens a viewer for each episode's environment and syncs."""

    def __init__(self, fps: float, backend: str = "auto"):
        self.fps = fps
        self.backend = backend
        self.env = None
        self.viewer = None

    def _make(self, env):
        if self.backend in ("auto", "mujoco"):
            try:
                print("Using the native MuJoCo viewer (close the window to stop).")
                return PassiveStackViewer(env, self.fps)
            except RuntimeError as exc:
                if self.backend == "mujoco":
                    raise SystemExit(f"{exc}\n\n{MJPYTHON_HINT}") from exc
                print(f"Native viewer unavailable ({exc}); falling back to OpenCV.")
                print(MJPYTHON_HINT)
        print("Using an OpenCV window (q or Esc to quit).")
        try:
            return OpenCVStackViewer(env, self.fps)
        except Exception as exc:
            raise SystemExit(
                f"Could not open the OpenCV window ({exc}).\n\n{MJPYTHON_HINT}"
            ) from exc

    def __call__(self, env, action) -> None:
        if env is not self.env:
            self.close()
            self.env = env
            self.viewer = self._make(env)
        if self.viewer is not None and not self.viewer.is_running():
            raise StopViewing
        if self.viewer is not None:
            self.viewer.sync()

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self.env = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=2, help="number of scripted demos to watch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=40.0, help="playback rate; 40 matches the control rate")
    parser.add_argument(
        "--backend",
        choices=["auto", "mujoco", "opencv"],
        default="auto",
        help="native MuJoCo viewer, OpenCV window, or auto fallback",
    )
    parser.add_argument("--headless", action="store_true", help="run without a window")
    args = parser.parse_args()

    viewer = None if args.headless else LiveViewer(args.fps, args.backend)
    try:
        generate_stack_demos(
            n_episodes=args.episodes,
            seed=args.seed,
            step_callback=viewer,
        )
    except StopViewing:
        print("viewer closed")
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
