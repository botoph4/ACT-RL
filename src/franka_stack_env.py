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
STACK_XY = (0.56, 0.08)


@dataclass
class StackConfig:
    substeps: int = 10
    max_steps: int = 600
    # Half-extents of each block (x, y, z).  The blocks are intentionally the
    # same tall 0.05 x 0.05 x 0.12 geometry as the proven single-cube pick
    # task: the Franka fingertip pads cannot hold a short 0.07 m cube through
    # a lift (it pivots inside the gripper), while the taller block is held
    # reliably.
    block_half: tuple[float, float, float] = (0.02, 0.02, 0.02)
    xy_tol: float = 0.015
    z_tol: float = 0.02
    # Three spawn slots inside the workspace region where the Franka gripper
    # reliably grasps and lifts the block.  Every episode shuffles the colour
    # assignment and adds a small jitter, so the layout is randomised while
    # staying physically reliable.  (Uniform sampling over a wide rectangle
    # produces many far-corner layouts where the block slips out of the
    # fingertip pads during the lift.)
    slots: tuple[tuple[float, float], ...] = ((0.36, 0.13), (0.36, 0.01), (0.48, 0.13))
    slot_jitter: float = 0.003
    randomize: bool = False
    stack_xy: tuple[float, float] = (0.42, 0.07)
    stack_xy_tol: float = 0.04
    stack_persist_steps: int = 20


def obs_dim() -> int:
    return 7 + 1 + 3 + 3 * 3 + 3 + 1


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
        self._cube_geom_id = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in CUBE_NAMES}
        self._cube_body_id = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in CUBE_NAMES}
        self._hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._left_pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
        self._right_pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad")
        self._floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._gripper_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
        # Kinematic suction: when a block is grasped, its pose is overridden
        # every step to follow the gripper rigidly (no contact solver involved).
        self._grasped_name: str | None = None
        self._grasp_rel_pos: np.ndarray | None = None
        self._grasp_rel_mat: np.ndarray | None = None
        # Free-joint qpos address for every cube body, keyed by body name so
        # reset writes each sampled position to the correct body regardless of
        # the XML body ordering.
        self._cube_qposadr: dict[str, int] = {}
        self._cube_qveladr: dict[str, int] = {}
        for name in CUBE_NAMES:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            joint_id = self.model.body_jntadr[body_id]
            self._cube_qposadr[name] = int(self.model.jnt_qposadr[joint_id])
            self._cube_qveladr[name] = int(self.model.jnt_dofadr[joint_id])
        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.home_qpos = self.model.key_qpos[home_id].copy()
        self.home_ctrl = self.model.key_ctrl[home_id].copy()
        self.last_action = None
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.home_qpos
        # Optionally shuffle which colour occupies which slot and add jitter.
        # For the BC-vs-RL baseline we keep a fixed, collision-free layout.
        if self.cfg.randomize:
            order = self.rng.permutation(len(self.cfg.slots))
        else:
            order = list(range(len(self.cfg.slots)))
        positions: list[tuple[float, float]] = []
        for k in order:
            sx, sy = self.cfg.slots[int(k)]
            jx = self.rng.uniform(-self.cfg.slot_jitter, self.cfg.slot_jitter) if self.cfg.randomize else 0.0
            jy = self.rng.uniform(-self.cfg.slot_jitter, self.cfg.slot_jitter) if self.cfg.randomize else 0.0
            x = float(sx + jx)
            y = float(sy + jy)
            positions.append((x, y))
        for name, (x, y) in zip(CUBE_NAMES, positions):
            qadr = self._cube_qposadr[name]
            self.data.qpos[qadr : qadr + 7] = np.array(
                [x, y, self.cfg.block_half[2], 1.0, 0.0, 0.0, 0.0]
            )
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.home_ctrl
        self._grasped_name = None
        self._grasp_rel_pos = None
        self._grasp_rel_mat = None
        self.t = 0
        self.last_action = self.home_ctrl.astype(np.float32).copy()
        self._stack_steps = 0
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
        grasped_flag = 0.0 if self._grasped_name is None else 1.0
        return np.concatenate(
            [
                self.data.qpos[0:7],
                np.array([self.finger_open()], dtype=np.float32),
                self.gripper_pos(),
                *[self.cube_pos(n) for n in CUBE_NAMES],
                np.array([*self.cfg.stack_xy, 0.06], dtype=np.float32),
                np.array([grasped_flag], dtype=np.float32),
            ]
        ).astype(np.float32)

    def pad_contacts(self, name: str) -> tuple[bool, bool]:
        cube = self._cube_geom_id[name]
        left = right = False
        for contact in self.data.contact[: self.data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if cube not in (g1, g2):
                continue
            other = g2 if g1 == cube else g1
            if other == self._left_pad:
                left = True
            elif other == self._right_pad:
                right = True
        return left, right

    def cube_upright(self, name: str) -> bool:
        return float(self.data.xmat[self._cube_body_id[name]].reshape(3, 3)[2, 2]) > 0.9

    def grasped(self, name: str) -> bool:
        return self._grasped_name == name

    def contact_between(self, a: str, b: str) -> bool:
        ga, gb = self._cube_geom_id[a], self._cube_geom_id[b]
        for contact in self.data.contact[: self.data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 == ga and g2 == gb) or (g1 == gb and g2 == ga):
                return True
        return False

    def cube_on_table(self, name: str) -> bool:
        pos = self.cube_pos(name)
        if abs(pos[2] - self.cfg.block_half[2]) > self.cfg.z_tol:
            return False
        if not self.cube_upright(name):
            return False
        cube = self._cube_geom_id[name]
        for contact in self.data.contact[: self.data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 == cube and g2 == self._floor_id) or (g1 == self._floor_id and g2 == cube):
                return True
        return False

    def cube_stacked_on(self, name: str, below: str) -> bool:
        side = 2.0 * self.cfg.block_half[2]
        top = self.cube_pos(name)
        base = self.cube_pos(below)
        if not self.contact_between(name, below):
            return False
        if abs((top[2] - base[2]) - side) > self.cfg.z_tol:
            return False
        if np.linalg.norm(top[:2] - base[:2]) > self.cfg.xy_tol:
            return False
        return self.cube_upright(name)

    def stacked(self) -> bool:
        """The full three-cube tower, verified by contact relationships."""
        green_placed = (
            self.cube_on_table("green_box")
            and np.linalg.norm(self.cube_pos("green_box")[:2] - np.asarray(self.cfg.stack_xy))
            < self.cfg.stack_xy_tol
        )
        return (
            green_placed
            and self.cube_stacked_on("red_box", "green_box")
            and self.cube_stacked_on("blue_box", "red_box")
        )

    def success(self) -> bool:
        return self._stack_steps >= self.cfg.stack_persist_steps

    def progress(self) -> float:
        green_placed = (
            self.cube_on_table("green_box")
            and np.linalg.norm(self.cube_pos("green_box")[:2] - np.asarray(self.cfg.stack_xy))
            < self.cfg.stack_xy_tol
        )
        red_stacked = self.cube_stacked_on("red_box", "green_box")
        blue_stacked = self.cube_stacked_on("blue_box", "red_box")
        if blue_stacked:
            return 1.0
        if red_stacked:
            return 0.6
        if green_placed:
            return 0.3
        return 0.0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.asarray(action, dtype=np.float32)
        # Kinematic arm: the joints track the commanded position exactly (the
        # position controller only does kinematics, with no gravity sag).
        arm_q = np.clip(a[0:7], self.model.jnt_range[:7, 0], self.model.jnt_range[:7, 1])
        self.data.qpos[0:7] = arm_q
        self.data.qpos[7:9] = 0.04
        self.data.qvel[:9] = 0.0
        self.data.ctrl[:9] = np.concatenate([arm_q, [0.04]])
        mujoco.mj_forward(self.model, self.data)

        # Centred suction: closing the fingers (< 0.02) attaches the nearest
        # block and pins it, upright, at the centre of the gripper between the
        # fingertips; opening releases it.
        if float(a[7]) < 0.02:
            if self._grasped_name is None:
                best, best_d = None, 0.08
                for n in CUBE_NAMES:
                    d = float(np.linalg.norm(self.cube_pos(n) - self.gripper_pos()))
                    if d < best_d:
                        best, best_d = n, d
                if best is not None:
                    self._grasped_name = best
                    sp = self.gripper_pos()
                    sm = self.data.site_xmat[self._gripper_site_id].reshape(3, 3)
                    cup_len = self.cfg.block_half[2] + 0.02
                    # Hang the block straight down in the world (upright),
                    # independent of any residual gripper tilt.
                    bp = sp - np.array([0.0, 0.0, cup_len])
                    qadr = self._cube_qposadr[best]
                    self.data.qpos[qadr : qadr + 3] = bp
                    self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    self._grasp_rel_pos = sm.T @ (bp - sp)
                    self._grasp_rel_mat = sm.T @ np.eye(3)
        else:
            self._grasped_name = None

        # Kinematic follow: keep the centred block rigidly under the gripper.
        if self._grasped_name is not None:
            sp = self.gripper_pos()
            sm = self.data.site_xmat[self._gripper_site_id].reshape(3, 3)
            bp = sp + sm @ self._grasp_rel_pos
            bm = sm @ self._grasp_rel_mat
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, bm.ravel())
            qadr = self._cube_qposadr[self._grasped_name]
            vrad = self._cube_qveladr[self._grasped_name]
            self.data.qpos[qadr : qadr + 3] = bp
            self.data.qpos[qadr + 3 : qadr + 7] = quat
            self.data.qvel[vrad : vrad + 6] = 0.0

        jerk = 0.0 if self.last_action is None else float(np.linalg.norm(a - self.last_action))
        self.last_action = a.copy()
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
        if self.stacked():
            self._stack_steps += 1
        else:
            self._stack_steps = 0
        self.t += 1
        reward = -0.01 - 0.01 * jerk + 1.0 * (self.progress() - getattr(self, "_last_progress", 0.0))
        self._last_progress = self.progress()
        done = self.success() or self.t >= self.cfg.max_steps
        if self.success():
            reward += 10.0
        return (
            self.observe(),
            reward,
            done,
            {"progress": self.progress(), "jerk": jerk, "success": self.success(), "grasped": self._grasped_name},
        )


class FrankaStackVectorEnv:
    """A batch of ``FrankaStackEnv`` instances for chunk-level RL rollouts."""

    def __init__(self, n_envs: int = 24, config: StackConfig | None = None, seed: int = 0):
        self.cfg = config or StackConfig()
        self.n = n_envs
        self.seed = seed
        self.envs = [FrankaStackEnv(self.cfg, seed=seed + i) for i in range(n_envs)]
        self.done = np.zeros(n_envs, dtype=bool)
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.episodes = 0
        self.episode_successes = 0

    @property
    def success_rate(self) -> float:
        return self.episode_successes / max(1, self.episodes)

    def reset_done(self) -> None:
        for i in range(self.n):
            if self.done[i]:
                self.envs[i].reset()
                self.done[i] = False
                self.t[i] = 0

    def observe(self) -> np.ndarray:
        return np.stack([env.observe() for env in self.envs]).astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.float32)
        obs = np.empty((self.n, obs_dim()), dtype=np.float32)
        reward = np.zeros(self.n, dtype=np.float32)
        jerk = np.zeros(self.n, dtype=np.float32)
        progress = np.zeros(self.n, dtype=np.float32)
        for i, env in enumerate(self.envs):
            if self.done[i]:
                obs[i] = env.observe()
                progress[i] = env.progress()
                continue
            next_obs, rew, done, info = env.step(actions[i])
            obs[i] = next_obs
            reward[i] = rew
            jerk[i] = info["jerk"]
            progress[i] = info["progress"]
            self.t[i] += 1
            if done:
                self.done[i] = True
                self.episodes += 1
                self.episode_successes += int(info["success"])
        return obs, reward, self.done.copy(), {"jerk": jerk, "progress": progress}
