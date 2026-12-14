"""Path-planned pick-and-place demonstrations for the three-block stacking task.

The grasp phase reuses the proven single-cube pick pipeline: a fixed
``pickup``/``lift`` arm configuration as the IK seed, an approach with open
fingers, a close step that runs until a two-pad grasp is confirmed and then a
straight lift.  The only additions are the carry to the stack target and a
closed-loop descent that watches the carried block's centre height so each
layer lands exactly on the one below.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .franka_stack_env import CUBE_NAMES, FrankaStackEnv, StackConfig


HOME_Q = np.array([0.0, 0.3, 0.0, -1.57079, 0.0, 2.0, -0.7853])
# Proven grasp/lift configurations for the tall 0.05 x 0.05 x 0.12 block,
# taken from the single-cube pick task.
PICK_Q = np.array([0.33227, 0.4006, -0.20001, -2.08074, -0.01591, 2.31281, -0.52759])
LIFT_Q = np.array([0.38983, 0.31166, -0.26051, -2.06726, -0.01402, 2.20828, -0.53652])


class StackIK:
    def __init__(self, env: FrankaStackEnv):
        self.env = env
        self.model = env.model
        self.data = mujoco.MjData(self.model)
        self.lo = self.model.jnt_range[:7, 0].copy()
        self.hi = self.model.jnt_range[:7, 1].copy()
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper")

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

    def solve(self, target_p, q0):
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lo, self.hi)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        target_R = self.forward(q0)[1]
        for _ in range(80):
            p, R = self.forward(q)
            err = np.concatenate([target_p - p, self._rotvec(target_R @ R.T)])
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
            q = np.clip(q + dq, self.lo, self.hi)
        return q


def _interp(env, q_target, gripper, steps):
    q_start = env.data.qpos[0:7].copy()
    for i in range(steps):
        alpha = (i + 1) / steps
        q = (1 - alpha) * q_start + alpha * q_target
        yield np.concatenate([q, [gripper]]).astype(np.float32)


def _hold(env, gripper, steps):
    for _ in range(steps):
        yield np.concatenate([env.data.qpos[0:7], [gripper]]).astype(np.float32)


def _servo_block(env, ik, name, desired, gripper, q_start, iters=40, k=0.45, steps_per=5, tol=0.002, axes=(0, 1, 2)):
    """Yield actions that servo a held block toward ``desired`` (Cartesian).

    Uses the gripper-site Jacobian while the block is held, so it is only
    valid when the block is free in the air; run the final millimetres as a
    small free-fall release instead of pressing the block into its support.
    """
    q = np.clip(np.asarray(q_start, dtype=np.float64).copy(), ik.lo, ik.hi)
    for _ in range(iters):
        err = (desired - env.cube_pos(name))[list(axes)]
        if np.linalg.norm(err) < tol:
            break
        ik.data.qpos[:] = 0.0
        ik.data.qpos[0:7] = q
        ik.data.qpos[7:9] = 0.04
        mujoco.mj_forward(ik.model, ik.data)
        jacp = np.zeros((3, ik.model.nv))
        jacr = np.zeros((3, ik.model.nv))
        mujoco.mj_jacSite(ik.model, ik.data, jacp, jacr, ik.site_id)
        J = jacp[:3, :7][list(axes)]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(len(axes)), k * err)
        q = np.clip(q + dq, ik.lo, ik.hi)
        for _ in range(steps_per):
            yield np.concatenate([q, [gripper]]).astype(np.float32)


def _servo_gripper(env, ik, desired, gripper, q_start, iters=40, k=0.5, steps_per=5, tol=0.002):
    """Yield actions that servo the gripper site to ``desired`` (Cartesian)."""
    q = np.clip(np.asarray(q_start, dtype=np.float64).copy(), ik.lo, ik.hi)
    for _ in range(iters):
        err = desired - env.gripper_pos()
        if np.linalg.norm(err) < tol:
            break
        ik.data.qpos[:] = 0.0
        ik.data.qpos[0:7] = q
        ik.data.qpos[7:9] = 0.04
        mujoco.mj_forward(ik.model, ik.data)
        jacp = np.zeros((3, ik.model.nv))
        jacr = np.zeros((3, ik.model.nv))
        mujoco.mj_jacSite(ik.model, ik.data, jacp, jacr, ik.site_id)
        J = jacp[:3, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), k * err)
        q = np.clip(q + dq, ik.lo, ik.hi)
        for _ in range(steps_per):
            yield np.concatenate([q, [gripper]]).astype(np.float32)


def generate_stack_demos(n_episodes=5, seed=0):
    obs_l, chunk_l, prog_l = [], [], []
    successes = 0
    for ep in range(n_episodes):
        env = FrankaStackEnv(StackConfig(), seed=seed + ep)
        ik = StackIK(env)
        obs = env.reset()
        obs_list, act_list, prog_list = [], [], []

        stack_x, stack_y = env.cfg.stack_xy
        # Grasp slightly below the block's top so the pads pinch the upper
        # body instead of the very tip; this shortens the pendulum and cuts
        # the lateral swing during the placement descent.
        grasp_site_z = 2.0 * env.cfg.block_half[2] - 0.02
        lift_site_z = 0.175
        # Carry high enough that the dangling block clears the tower built so
        # far: green has no tower, red must clear green's top (0.12) and blue
        # must clear red's top (0.24).
        carry_z = {"green_box": 0.20, "red_box": 0.28, "blue_box": 0.40}
        q_up = HOME_Q.copy()

        def record_and_step(action):
            nonlocal obs
            obs_list.append(obs)
            act_list.append(action)
            prog_list.append(env.progress())
            obs, _, _, _ = env.step(action)

        for name in CUBE_NAMES:
            cube = env.cube_pos(name)
            cx, cy = float(cube[0]), float(cube[1])
            q_grasp = ik.solve(np.array([cx, cy, grasp_site_z]), PICK_Q)
            q_lift = ik.solve(np.array([cx, cy, lift_site_z]), LIFT_Q)

            # Rise above the target first, then descend vertically so the
            # lateral part of the move happens high above the table.
            q_pre = ik.solve(np.array([cx, cy, 0.25]), PICK_Q)
            for a in _interp(env, q_pre, 0.04, 50):
                record_and_step(a)
            for a in _interp(env, q_grasp, 0.04, 40):
                record_and_step(a)

            # Close until a stable two-pad grasp is confirmed.
            grasp_steps = 0
            for _ in range(30):
                a = np.concatenate([q_grasp, [0.0]]).astype(np.float32)
                record_and_step(a)
                grasp_steps = grasp_steps + 1 if env.grasped(name) else 0
                if grasp_steps >= 2:
                    break
            if grasp_steps < 2:
                print(f"  [ep {ep}] {name} grasp failed at {cube[:2]}")
                break

            # Lift straight up.
            for a in _interp(env, q_lift, 0.0, 35):
                record_and_step(a)

            # Carry above the stack target.
            q_carry = ik.solve(np.array([stack_x, stack_y, carry_z[name]]), LIFT_Q)
            for a in _interp(env, q_carry, 0.0, 60):
                record_and_step(a)
            if not env.grasped(name):
                print(f"  [ep {ep}] {name} dropped during carry")
                break

            # Where must this block end up?  The support is the table for
            # green and the block below for red/blue.
            below = {"green_box": None, "red_box": "green_box", "blue_box": "red_box"}[name]
            if below is None:
                support_xy = np.array([stack_x, stack_y], dtype=np.float64)
                support_top = 0.0
            else:
                support_xy = env.cube_pos(below)[:2].astype(np.float64)
                support_top = float(env.cube_pos(below)[2]) + env.cfg.block_half[2]

            # Servo the held block to just above the support (in air, where
            # the block follows the gripper), then release with a small drop.
            # The block hangs with a slight offset inside the gripper, so the
            # XY target is refined against the settled block position before
            # opening.
            target_center = support_top + env.cfg.block_half[2]
            drop_margin = 0.004
            q_cur = env.data.qpos[0:7].copy()
            desired_xy = support_xy.copy()

            # First align the block horizontally at the current (high) carry
            # height, so the later descent is purely vertical and cannot
            # scrape the tower below.
            cur_z = float(env.cube_pos(name)[2])
            for a in _servo_block(
                env, ik, name, np.array([*support_xy, cur_z]), 0.0, q_cur,
                k=0.30, steps_per=4, axes=(0, 1)
            ):
                record_and_step(a)
            q_cur = env.data.qpos[0:7].copy()

            # Then lower and release a few millimetres above the support.
            for _ in range(3):
                for a in _servo_block(
                    env, ik, name, np.array([*desired_xy, target_center + drop_margin]),
                    0.0, q_cur, k=0.30, steps_per=4
                ):
                    record_and_step(a)
                q_cur = env.data.qpos[0:7].copy()
                for _ in range(20):
                    record_and_step(np.concatenate([q_cur, [0.0]]).astype(np.float32))
                settled_xy = env.cube_pos(name)[:2]
                desired_xy = desired_xy + (support_xy - settled_xy)

            # Open (ramped) so the block drops the final two millimetres.
            for g in (0.02, 0.04):
                for _ in range(10):
                    record_and_step(np.concatenate([q_cur, [g]]).astype(np.float32))

            # Retreat straight up.
            q_up = ik.solve(np.array([*support_xy, carry_z[name]]), LIFT_Q)
            for a in _servo_gripper(
                env, ik, np.array([*support_xy, carry_z[name]]), 0.04, q_cur,
                k=0.25, steps_per=3
            ):
                record_and_step(a)

        # Let the final stack settle so the contact predicate stabilises.
        for _ in range(40):
            record_and_step(np.concatenate([q_up, [0.04]]).astype(np.float32))

        ok = env.success()
        successes += int(ok)
        if not ok:
            print(
                f"  [ep {ep}] final progress={env.progress():.1f} "
                f"z={[round(float(env.cube_pos(n)[2]), 3) for n in CUBE_NAMES]} "
                f"stacked={env.stacked()}"
            )

        for t in range(len(obs_list) - 8):
            obs_l.append(obs_list[t])
            chunk_l.append(np.stack(act_list[t : t + 8]).astype(np.float32))
            prog_l.append(prog_list[t])

    print(f"scripted stacking success: {successes}/{n_episodes}")
    if not obs_l:
        return (
            np.zeros((0, 23), np.float32),
            np.zeros((0, 8, 8), np.float32),
            np.asarray([], np.float32),
        )
    return (
        np.stack(obs_l).astype(np.float32),
        np.stack(chunk_l).astype(np.float32),
        np.asarray(prog_l, dtype=np.float32),
    )
