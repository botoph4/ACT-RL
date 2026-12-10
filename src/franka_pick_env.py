"""MuJoCo Franka pick environment built on mujoco_menagerie.

The task is approach -> close the gripper around the tall cube -> lift it.
Success requires a real grasp: both finger pads in contact with the cube, the
cube centered between the fingers in the hand frame, the finger opening
matching the cube width, and the cube raised above its initial height.  A
previous version only checked "gripper site near the cube + fingers fully
closed", which a closed gripper pressing against the cube's side could satisfy
without holding it (the 5 cm cube keeps the fingers at ~2.5 cm each, so
"fully closed" actually proves the cube is NOT between them).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
XML = str(ROOT / "assets" / "mujoco_menagerie" / "franka_emika_panda" / "franka_pick.xml")


@dataclass
class FrankaConfig:
    substeps: int = 10
    max_steps: int = 200
    # Approach reward: distance from the gripper site to the cube center.
    grasp_dist: float = 0.09
    # A real grasp of the 5 cm cube holds each finger at ~0.025 m.
    finger_gap_min: float = 0.035
    finger_gap_max: float = 0.065
    cube_center_tol_y: float = 0.02  # closing axis, hand frame
    cube_center_tol_x: float = 0.03  # approach axis, hand frame
    lift_height: float = 0.02  # cube rise above its reset height
    # Cube placement randomization (x, y in metres; the cube stays upright).
    randomize_cube: bool = True
    cube_x_range: tuple[float, float] = (0.56, 0.66)
    cube_y_range: tuple[float, float] = (0.03, 0.10)
    # Grasp/lift site heights above the table for the per-episode IK targets.
    grasp_site_z: float = 0.125
    lift_site_z: float = 0.175
    reward_dist: float = 2.0
    reward_grasp: float = 0.05  # per step while the cube is held
    reward_lift: float = 20.0  # per metre of cube rise
    reward_time: float = 0.01
    reward_jerk: float = 0.05
    reward_acc: float = 0.01
    reward_qvel: float = 0.0
    reward_qacc: float = 0.0
    success_bonus: float = 5.0


def obs_dim() -> int:
    return 7 + 1 + 3 + 3 + 3


def action_dim() -> int:
    return 8


class FrankaPickEnv:
    def __init__(self, config: FrankaConfig | None = None, seed: int = 0):
        self.cfg = config or FrankaConfig()
        self.model = mujoco.MjModel.from_xml_path(XML)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.goal = np.array([0.35, 0.15, 0.10], dtype=np.float32)
        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        pick_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "pickup")
        lift_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "lift")
        self.home_qpos = self.model.key_qpos[home_id].copy()
        self.home_ctrl = self.model.key_ctrl[home_id].copy()
        self.pick_ctrl = self.model.key_ctrl[pick_id].copy()
        self.lift_ctrl = self.model.key_ctrl[lift_id].copy()
        self._hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self._cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "box")
        self._left_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
        self._right_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad")
        self._gripper_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
        self._ik_data = mujoco.MjData(self.model)
        self._ik_lo = self.model.jnt_range[:7, 0].copy()
        self._ik_hi = self.model.jnt_range[:7, 1].copy()
        self._nominal_pick_q = self.pick_ctrl[:7].copy()
        self._nominal_lift_q = self.lift_ctrl[:7].copy()
        self._grasp_site_R = self._forward_site(self._nominal_pick_q)[1]
        self._initial_cube_z = 0.0
        self.last_action = None
        self.reset()

    @staticmethod
    def _rotvec(rotation: np.ndarray) -> np.ndarray:
        cos = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
        theta = float(np.arccos(cos))
        if theta < 1e-7:
            return np.zeros(3)
        axis = np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )
        return axis * (theta / (2.0 * np.sin(theta)))

    def _forward_site(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        data = self._ik_data
        data.qpos[:] = 0.0
        data.qpos[0:7] = q
        data.qpos[7:9] = 0.04
        mujoco.mj_forward(self.model, data)
        return (
            data.site_xpos[self._gripper_site_id].copy(),
            data.site_xmat[self._gripper_site_id].reshape(3, 3).copy(),
        )

    def _solve_site_ik(self, target_p: np.ndarray, q0: np.ndarray) -> np.ndarray:
        """Damped-least-squares IK for the gripper site, keeping the nominal orientation."""
        q = np.clip(q0.copy(), self._ik_lo, self._ik_hi)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        data = self._ik_data
        for _ in range(60):
            p, rotation = self._forward_site(q)
            error = np.concatenate(
                [target_p - p, self._rotvec(self._grasp_site_R @ rotation.T)]
            )
            if np.linalg.norm(error) < 1e-4:
                break
            mujoco.mj_jacSite(self.model, data, jacp, jacr, self._gripper_site_id)
            jacobian = np.vstack([jacp[:, :7], jacr[:, :7]])
            dq = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 1e-3 * np.eye(6), error
            )
            q = np.clip(q + dq, self._ik_lo, self._ik_hi)
        return q

    def _update_grasp_ctrls(self) -> None:
        """Per-episode grasp and lift commands for the sampled cube position."""
        cube_x, cube_y = self.cube_pos()[:2]
        q_grasp = self._solve_site_ik(
            np.array([cube_x, cube_y, self.cfg.grasp_site_z]), self._nominal_pick_q
        )
        q_lift = self._solve_site_ik(
            np.array([cube_x, cube_y, self.cfg.lift_site_z]), self._nominal_lift_q
        )
        self.pick_ctrl = np.concatenate([q_grasp, [0.04]]).astype(np.float32)
        self.lift_ctrl = np.concatenate([q_lift, [0.0]]).astype(np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.data.qpos[:] = self.home_qpos
        if self.cfg.randomize_cube:
            cube_x = float(self.rng.uniform(*self.cfg.cube_x_range))
            cube_y = float(self.rng.uniform(*self.cfg.cube_y_range))
        else:
            cube_x, cube_y = 0.55, 0.064
        self.data.qpos[9:16] = np.array(
            [cube_x, cube_y, 0.06, 1.0, 0.0, 0.0, 0.0]
        )
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.home_ctrl
        self.t = 0
        # Start the action-difference penalty from the home command so the
        # first commanded jump is not silently free in RL.
        self.last_action = self.home_ctrl.astype(np.float32).copy()
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        self._initial_cube_z = float(self.cube_pos()[2])
        self._update_grasp_ctrls()
        return self.observe()

    def snapshot(self) -> dict[str, object]:
        """Capture simulation state without re-running reset or IK."""
        data = mujoco.MjData(self.model)
        mujoco.mj_copyData(data, self.model, self.data)
        return {
            "data": data,
            "last_action": None if self.last_action is None else self.last_action.copy(),
            "t": int(self.t),
            "initial_cube_z": float(self._initial_cube_z),
            "pick_ctrl": self.pick_ctrl.copy(),
            "lift_ctrl": self.lift_ctrl.copy(),
        }

    def restore(self, state: dict[str, object]) -> None:
        """Restore a state created by :meth:`snapshot`."""
        saved_data = state["data"]
        if not isinstance(saved_data, mujoco.MjData):
            raise ValueError("invalid MuJoCo snapshot")
        mujoco.mj_copyData(self.data, self.model, saved_data)
        last_action = state["last_action"]
        self.last_action = None if last_action is None else np.asarray(last_action).copy()
        self.t = int(state["t"])
        self._initial_cube_z = float(state["initial_cube_z"])
        self.pick_ctrl = np.asarray(state["pick_ctrl"]).copy()
        self.lift_ctrl = np.asarray(state["lift_ctrl"]).copy()

    def gripper_pos(self) -> np.ndarray:
        return self.data.site("gripper").xpos.copy()

    def cube_pos(self) -> np.ndarray:
        return self.data.body("box").xpos.copy()

    def finger_open(self) -> float:
        """Mean finger opening (each finger joint ranges 0 to 0.04 m)."""
        return float((self.data.qpos[7] + self.data.qpos[8]) / 2.0)

    def finger_gap(self) -> float:
        """Total opening between the two finger pads."""
        return float(self.data.qpos[7] + self.data.qpos[8])

    def cube_rel_hand(self) -> np.ndarray:
        """Cube center in the hand frame: x = approach axis, y = closing axis."""
        rotation = self.data.xmat[self._hand_id].reshape(3, 3)
        return rotation.T @ (self.cube_pos() - self.data.xpos[self._hand_id])

    def pad_contacts(self) -> tuple[bool, bool]:
        """Whether the left and right fingertip pads touch the cube."""
        left = right = False
        for contact in self.data.contact[: self.data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if self._cube_geom_id not in (g1, g2):
                continue
            other = g2 if g1 == self._cube_geom_id else g1
            if other == self._left_pad_id:
                left = True
            elif other == self._right_pad_id:
                right = True
        return left, right

    def cube_upright(self) -> bool:
        return float(self.data.xmat[self._cube_body_id].reshape(3, 3)[2, 2]) > 0.9

    def grasped(self) -> bool:
        """Both pads on the cube, cube centered, and the opening matching its width."""
        left, right = self.pad_contacts()
        if not (left and right) or not self.cube_upright():
            return False
        rel = self.cube_rel_hand()
        gap = self.finger_gap()
        return (
            abs(rel[1]) < self.cfg.cube_center_tol_y
            and abs(rel[0]) < self.cfg.cube_center_tol_x
            and self.cfg.finger_gap_min < gap < self.cfg.finger_gap_max
        )

    def lifted(self) -> bool:
        return float(self.cube_pos()[2]) > self._initial_cube_z + self.cfg.lift_height

    def observe(self) -> np.ndarray:
        return np.concatenate(
            [
                self.data.qpos[0:7],
                np.array([self.finger_open()], dtype=np.float32),
                self.gripper_pos(),
                self.cube_pos(),
                self.goal,
            ]
        ).astype(np.float32)

    def progress(self) -> float:
        """0-1 progress over approach, grasp and lift, supervised in demos."""
        dist = float(np.linalg.norm(self.cube_pos() - self.gripper_pos()))
        approach = float(np.clip(1.0 - max(0.0, dist - 0.05) / 0.25, 0.0, 1.0))
        rel = self.cube_rel_hand()
        centered = float(np.clip(1.0 - abs(rel[1]) / 0.05, 0.0, 1.0))
        closed = float(np.clip(1.0 - abs(self.finger_gap() - 0.05) / 0.04, 0.0, 1.0))
        grasp_term = centered * closed
        lift_term = float(
            np.clip((self.cube_pos()[2] - self._initial_cube_z) / 0.04, 0.0, 1.0)
        )
        return float(np.clip(0.35 * approach + 0.25 * grasp_term + 0.40 * lift_term, 0.0, 1.0))

    def success(self) -> bool:
        """A pick: the cube is held between both pads and lifted."""
        return self.grasped() and self.lifted()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.asarray(action, dtype=np.float32)
        ctrl = np.concatenate([a[0:7], [a[7]]])
        ctrl = np.clip(ctrl, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        self.data.ctrl[:] = ctrl

        jerk = 0.0 if self.last_action is None else float(np.linalg.norm(a - self.last_action))
        acc = float(np.linalg.norm(a))
        self.last_action = a.copy()

        prev_cube_z = float(self.cube_pos()[2])
        qvel_prev = self.data.qvel[:7].copy()
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)
        qvel = self.data.qvel[:7].copy()
        qacc = float(np.linalg.norm(qvel - qvel_prev))

        self.t += 1
        dist = float(np.linalg.norm(self.cube_pos() - self.gripper_pos()))
        finger = self.finger_open()
        cube_z = float(self.cube_pos()[2])
        left, right = self.pad_contacts()
        grasped = self.grasped()
        lifted = self.lifted()

        reward = 0.0
        reward -= self.cfg.reward_time
        reward -= self.cfg.reward_jerk * jerk
        reward -= self.cfg.reward_acc * acc
        reward -= self.cfg.reward_dist * max(0.0, dist - self.cfg.grasp_dist)
        reward -= self.cfg.reward_qvel * float(np.linalg.norm(qvel))
        reward -= self.cfg.reward_qacc * qacc
        if grasped:
            reward += self.cfg.reward_grasp
            reward += self.cfg.reward_lift * max(0.0, cube_z - prev_cube_z)

        done = bool(grasped and lifted)
        if done:
            reward += self.cfg.success_bonus
        if self.t >= self.cfg.max_steps:
            done = True

        info = {
            "progress": self.progress(),
            "dist": dist,
            "finger": finger,
            "finger_gap": self.finger_gap(),
            "pad_contacts": (left, right),
            "cube_z": cube_z,
            "grasped": grasped,
            "lifted": lifted,
            "jerk": jerk,
            "acc_norm": acc,
            "qvel": float(np.linalg.norm(qvel)),
            "qacc": qacc,
            "success": bool(grasped and lifted),
        }
        return self.observe(), reward, done, info


def generate_franka_demos(
    n_episodes: int = 120,
    chunk_size: int = 8,
    seed: int = 0,
    cfg: FrankaConfig | None = None,
):
    rng = np.random.default_rng(seed)
    obs_l, chunk_l, prog_l = [], [], []
    failed = 0
    for i in range(n_episodes):
        env = FrankaPickEnv(cfg, seed=seed + i)
        obs = env.reset()
        approach = 60
        lift = 35
        obs_list, act_list, prog_list = [], [], []

        def record_and_step(action: np.ndarray) -> None:
            nonlocal obs
            obs_list.append(obs)
            act_list.append(action)
            prog_list.append(env.progress())
            obs, _, _, _ = env.step(action)

        # Approach to the pre-grasp pose with the fingers open.
        for t in range(approach):
            alpha = (t + 1) / approach
            target = env.home_ctrl.copy()
            target[0:7] = (1 - alpha) * env.home_ctrl[0:7] + alpha * env.pick_ctrl[0:7]
            target[7] = 0.04
            noise = rng.normal(0.0, 0.003, size=target.shape).astype(np.float32)
            a = np.clip(target + noise, env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
            record_and_step(a)
        # Close the gripper around the cube.  The lift starts as soon as the
        # grasp is established (two consecutive grasped steps) rather than after
        # a fixed time: a time-based hold would give identical observations both
        # "hold" and "lift" targets and BC would average them.
        grasp_steps = 0
        for _ in range(30):
            target = env.pick_ctrl.copy()
            target[7] = 0.0
            noise = rng.normal(0.0, 0.0015, size=target.shape).astype(np.float32)
            a = np.clip(target + noise, env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
            record_and_step(a)
            grasp_steps = grasp_steps + 1 if env.grasped() else 0
            if grasp_steps >= 2:
                break
        # Lift the grasped cube.
        for t in range(lift):
            alpha = (t + 1) / lift
            target = env.pick_ctrl.copy()
            target[0:7] = (1 - alpha) * env.pick_ctrl[0:7] + alpha * env.lift_ctrl[0:7]
            target[7] = 0.0
            noise = rng.normal(0.0, 0.0005, size=target.shape).astype(np.float32)
            a = np.clip(target + noise, env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
            record_and_step(a)
        failed += int(not env.success())

        for t in range(len(obs_list) - chunk_size):
            obs_l.append(obs_list[t])
            chunk_l.append(np.stack(act_list[t : t + chunk_size]).astype(np.float32))
            prog_l.append(prog_list[t])
    if failed:
        print(f"[generate_franka_demos] {failed}/{n_episodes} scripted episodes did not pick the cube")
    return (
        np.stack(obs_l).astype(np.float32),
        np.stack(chunk_l).astype(np.float32),
        np.asarray(prog_l, dtype=np.float32),
    )


class FrankaVectorEnv:
    """A batch of ``FrankaPickEnv`` instances with chunk-boundary auto-reset.

    Chunk-level RL treats one action chunk as a decision step.  Environments
    that finish inside a chunk are frozen and their rewards zeroed until the
    next ``reset_done()`` call at the chunk boundary, so the success bonus is
    not collected repeatedly from a finished episode.
    """

    def __init__(self, n_envs: int = 32, config: FrankaConfig | None = None, seed: int = 0):
        self.cfg = config or FrankaConfig()
        self.n = n_envs
        self.seed = seed
        self.envs = [FrankaPickEnv(self.cfg, seed=seed + i) for i in range(n_envs)]
        self.done = np.zeros(n_envs, dtype=bool)
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.episodes = 0
        self.episode_successes = 0

    @property
    def success_rate(self) -> float:
        return self.episode_successes / max(1, self.episodes)

    def reset_done(self) -> None:
        for i in range(self.n):
            if not self.done[i]:
                continue
            self.envs[i].reset()
            self.done[i] = False
            self.t[i] = 0

    def snapshot(self) -> dict[str, object]:
        """Capture all simulator states and bookkeeping for GRPO groups."""
        return {
            "envs": [env.snapshot() for env in self.envs],
            "done": self.done.copy(),
            "t": self.t.copy(),
            "episodes": int(self.episodes),
            "episode_successes": int(self.episode_successes),
        }

    def restore(self, state: dict[str, object]) -> None:
        """Restore a snapshot created by :meth:`snapshot`."""
        env_states = state["envs"]
        if not isinstance(env_states, list) or len(env_states) != self.n:
            raise ValueError("invalid FrankaVectorEnv snapshot")
        for env, env_state in zip(self.envs, env_states):
            env.restore(env_state)
        self.done = np.asarray(state["done"]).copy()
        self.t = np.asarray(state["t"]).copy()
        self.episodes = int(state["episodes"])
        self.episode_successes = int(state["episode_successes"])

    def observe(self) -> np.ndarray:
        return np.stack([env.observe() for env in self.envs]).astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.float32)
        obs = np.empty((self.n, obs_dim()), dtype=np.float32)
        reward = np.zeros(self.n, dtype=np.float32)
        jerk = np.zeros(self.n, dtype=np.float32)
        acc = np.zeros(self.n, dtype=np.float32)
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
            acc[i] = info["acc_norm"]
            progress[i] = info["progress"]
            self.t[i] += 1
            if done:
                self.done[i] = True
                self.episodes += 1
                self.episode_successes += int(info["success"])
        return obs, reward, self.done.copy(), {
            "jerk": jerk,
            "acc_norm": acc,
            "progress": progress,
        }
