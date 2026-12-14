"""Path-planned pick-and-place demonstrations for the three-cube stacking task."""

from __future__ import annotations

import mujoco
import numpy as np

from .franka_stack_env import CUBE_NAMES, FrankaStackEnv, StackConfig


class StackIK:
    def __init__(self, env: FrankaStackEnv):
        self.env = env
        self.model = env.model
        self.data = mujoco.MjData(self.model)
        self.lo = self.model.jnt_range[:7, 0].copy()
        self.hi = self.model.jnt_range[:7, 1].copy()
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
        self.nominal = np.array([0.2897, 0.423, -0.144392, -2.13105, -0.0291743, 2.52586, -0.492492])

    @staticmethod
    def _rotvec(r):
        cos = float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
        theta = float(np.arccos(cos))
        if theta < 1e-7:
            return np.zeros(3)
        axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        return axis * (theta / (2.0 * np.sin(theta)))

    def forward(self, q):
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[0:7] = q
        d.qpos[7:9] = 0.04
        mujoco.mj_forward(self.model, d)
        return d.site_xpos[self.site_id].copy(), d.site_xmat[self.site_id].reshape(3, 3).copy()

    def solve(self, target_p, q0=None):
        q = np.clip(q0 if q0 is not None else self.nominal.copy(), self.lo, self.hi)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        nominal_R = self.forward(self.nominal)[1]
        for _ in range(80):
            p, R = self.forward(q)
            err = np.concatenate([target_p - p, self._rotvec(nominal_R @ R.T)])
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
            q = np.clip(q + dq, self.lo, self.hi)
        return q


def interpolate_to(env, ik, target_p, gripper, steps=60, noise=0.0):
    """Move the arm from the current ctrl toward the IK target in joint space."""
    q_start = env.data.qpos[0:7].copy()
    q_end = ik.solve(target_p, q_start)
    for i in range(steps):
        alpha = (i + 1) / steps
        q = (1 - alpha) * q_start + alpha * q_end
        action = np.concatenate([q, [gripper]]).astype(np.float32)
        action = np.clip(action + noise, env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
        yield action


def generate_stack_demos(n_episodes=5, seed=0):
    rng = np.random.default_rng(seed)
    obs_l, chunk_l, prog_l = [], [], []
    successes = 0
    for ep in range(n_episodes):
        env = FrankaStackEnv(StackConfig(), seed=seed + ep)
        ik = StackIK(env)
        obs = env.reset()
        obs_list, act_list, prog_list = [], [], []
        stack_x, stack_y = 0.56, 0.08
        heights = {"green_box": 0.07, "red_box": 0.14, "blue_box": 0.21}
        for name in CUBE_NAMES:
            cube = env.cube_pos(name)
            # Approach above the cube, grasp, lift, carry above the stack target,
            # then lower and release.
            approach_p = np.array([cube[0], cube[1], 0.07])
            for a in interpolate_to(env, ik, approach_p, 0.04, 40):
                obs_list.append(obs); act_list.append(a); prog_list.append(env.progress())
                obs, _, _, _ = env.step(a)
            # Center the cube between the two finger pads before closing.
            corrected = approach_p
            for _ in range(3):
                R = env.data.xmat[env._hand_id].reshape(3, 3)
                rel = R.T @ (env.cube_pos(name) - env.data.xpos[env._hand_id])
                corrected = corrected + R[:, 1] * rel[1] + R[:, 0] * rel[0]
                for a in interpolate_to(env, ik, corrected, 0.04, 25):
                    obs_list.append(obs); act_list.append(a); prog_list.append(env.progress())
                    obs, _, _, _ = env.step(a)
            for _ in range(15):
                a = np.concatenate([env.data.qpos[0:7], [0.0]]).astype(np.float32)
                obs_list.append(obs); act_list.append(a); prog_list.append(env.progress())
                obs, _, _, _ = env.step(a)
            for a in interpolate_to(env, ik, [cube[0], cube[1], 0.20], 0.0, 40):
                obs_list.append(obs); act_list.append(a); prog_list.append(env.progress())
                obs, _, _, _ = env.step(a)
            for a in interpolate_to(env, ik, [stack_x, stack_y, heights[name]], 0.0, 80):
                obs_list.append(obs); act_list.append(a); prog_list.append(env.progress())
                obs, _, _, _ = env.step(a)
            for _ in range(25):
                a = np.concatenate([env.data.qpos[0:7], [0.04]]).astype(np.float32)
                obs_list.append(obs); act_list.append(a); prog_list.append(env.progress())
                obs, _, _, _ = env.step(a)

        successes += int(env.success())
        for t in range(len(obs_list) - 8):
            obs_l.append(obs_list[t])
            chunk_l.append(np.stack(act_list[t : t + 8]).astype(np.float32))
            prog_l.append(prog_list[t])

    print(f"scripted stacking success: {successes}/{n_episodes}")
    return (
        np.stack(obs_l).astype(np.float32) if obs_l else np.zeros((0, 23), np.float32),
        np.stack(chunk_l).astype(np.float32) if chunk_l else np.zeros((0, 8, 8), np.float32),
        np.asarray(prog_l, dtype=np.float32),
    )
