"""Three-cube Franka stacking environment.

This is an initial implementation for the red-green-blue stacking task.  It
provides the observation/action interface, random cube initialization and a
height-order based success signal.  The path-planning demonstration generator
will be added in a follow-up module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
XML = str(ROOT / "assets" / "mujoco_menagerie" / "franka_emika_panda" / "franka_stack.xml")

CUBE_NAMES = ["green_box", "red_box", "blue_box"]
STACK_ORDER = ["green_box", "red_box", "blue_box"]


@dataclass
class StackConfig:
    substeps: int = 10
    max_steps: int = 600
    cube_half: float = 0.025
    xy_tol: float = 0.015
    z_tol: float = 0.02
    cube_x_range: tuple[float, float] = (0.50, 0.66)
    cube_y_range: tuple[float, float] = (0.03, 0.13)


def obs_dim() -> int:
    return 7 + 1 + 3 + 3 * 3 + 3


def action_dim() -> int:
    return 8


class FrankaStackEnv:
    def __init__(self, config: StackConfig | None = None, seed: int = 0):
        self.cfg = config or StackConfig()
        self.model = mujoco.MjModel.from_xml_path(XML)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self._cube_bodies = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in CUBE_NAMES]
        self._cube_geoms = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in CUBE_NAMES]
        self._hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._left_pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
        self._right_pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad")
        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.home_qpos = self.model.key_qpos[home_id].copy()
        self.home_ctrl = self.model.key_ctrl[home_id].copy()
        self.last_action = None
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.home_qpos
        # First 9 qpos are the arm + fingers; then three 7-dimensional free
        # joints for the cubes.
        placed = set()
        cursor = 9
        for name in CUBE_NAMES:
            while True:
                x = float(self.rng.uniform(*self.cfg.cube_x_range))
                y = float(self.rng.uniform(*self.cfg.cube_y_range))
                key = (round(x, 3), round(y, 3))
                if key not in placed:
                    placed.add(key)
                    break
            self.data.qpos[cursor : cursor + 7] = np.array([x, y, self.cfg.cube_half, 1, 0, 0, 0])
            cursor += 7
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.home_ctrl
        self.t = 0
        self.last_action = self.home_ctrl.astype(np.float32).copy()
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def cube_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def gripper_pos(self) -> np.ndarray:
        return self.data.site("gripper").xpos.copy()

    def finger_open(self) -> float:
        return float((self.data.qpos[7] + self.data.qpos[8]) / 2.0)

    def observe(self) -> np.ndarray:
        return np.concatenate(
            [
                self.data.qpos[0:7],
                np.array([self.finger_open()], dtype=np.float32),
                self.gripper_pos(),
                *[self.cube_pos(n) for n in CUBE_NAMES],
                np.array([0.55, 0.08, 0.075], dtype=np.float32),
            ]
        ).astype(np.float32)

    def success(self) -> bool:
        z = {n: float(self.cube_pos(n)[2]) for n in CUBE_NAMES}
        xy = {n: self.cube_pos(n)[:2] for n in CUBE_NAMES}
        base = xy["green_box"]
        # Bottom-up ordering with the expected height ladder.
        expected_z = {
            "green_box": self.cfg.cube_half,
            "red_box": 3 * self.cfg.cube_half,
            "blue_box": 5 * self.cfg.cube_half,
        }
        for n in CUBE_NAMES:
            if abs(z[n] - expected_z[n]) > self.cfg.z_tol:
                return False
            if np.linalg.norm(xy[n] - base) > self.cfg.xy_tol:
                return False
        return True

    def progress(self) -> float:
        z = {n: float(self.cube_pos(n)[2]) for n in CUBE_NAMES}
        h = {
            "green_box": self.cfg.cube_half,
            "red_box": 3 * self.cfg.cube_half,
            "blue_box": 5 * self.cfg.cube_half,
        }
        score = 0.0
        for i, n in enumerate(STACK_ORDER):
            score += float(np.clip(1.0 - abs(z[n] - h[n]) / 0.05, 0.0, 1.0)) / len(STACK_ORDER)
        return float(score)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.asarray(action, dtype=np.float32)
        ctrl = np.concatenate([a[0:7], [a[7]]])
        ctrl = np.clip(ctrl, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        self.data.ctrl[:] = ctrl
        jerk = 0.0 if self.last_action is None else float(np.linalg.norm(a - self.last_action))
        self.last_action = a.copy()
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        reward = -0.01 - 0.01 * jerk + 1.0 * (self.progress() - getattr(self, "_last_progress", 0.0))
        self._last_progress = self.progress()
        done = self.success() or self.t >= self.cfg.max_steps
        if self.success():
            reward += 10.0
        return self.observe(), reward, done, {"progress": self.progress(), "jerk": jerk, "success": self.success()}
