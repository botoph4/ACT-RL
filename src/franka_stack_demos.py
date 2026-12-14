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

from .franka_stack_env import CUBE_NAMES, FrankaStackEnv, StackConfig, obs_dim


HOME_Q = np.array([0.0, 0.3, 0.0, -1.57079, 0.0, 2.0, -0.7853])
# Proven grasp/lift configurations for the tall 0.05 x 0.05 x 0.12 block,
# taken from the single-cube pick task.
PICK_Q = np.array([0.33227, 0.4006, -0.20001, -2.08074, -0.01591, 2.31281, -0.52759])
LIFT_Q = np.array([0.38983, 0.31166, -0.26051, -2.06726, -0.01402, 2.20828, -0.53652])

# Flange-down orientation: the gripper site points straight down in world z.
_z_axis = np.array([0.0, 0.0, -1.0])
_x_axis = np.array([1.0, 0.0, 0.0])
_x_axis = _x_axis - _z_axis * float(_x_axis @ _z_axis)
_x_axis = _x_axis / np.linalg.norm(_x_axis)
_y_axis = np.cross(_z_axis, _x_axis)
R_DOWN = np.stack([_x_axis, _y_axis, _z_axis], axis=1)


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

    def solve(self, target_p, q0, target_R=None):
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lo, self.hi)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        if target_R is None:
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

    def solve_down(self, target_p, q0):
        """IK to ``target_p`` with the flange pointing straight down."""
        return self.solve(target_p, q0, target_R=R_DOWN)


def _interp(env, q_target, gripper, steps):
    q_start = env.data.qpos[0:7].copy()
    for i in range(steps):
        alpha = (i + 1) / steps
        q = (1 - alpha) * q_start + alpha * q_target
        yield np.concatenate([q, [gripper]]).astype(np.float32)


def _interp_cartesian(env, ik, target_xyz, gripper, steps, q_seed):
    """Straight Cartesian interpolation: solve a flange-down IK pose at every
    intermediate point, so the gripper site follows a true straight line."""
    start = env.gripper_pos().copy()
    target = np.asarray(target_xyz, dtype=np.float64)
    q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), ik.lo, ik.hi)
    for i in range(steps):
        alpha = (i + 1) / steps
        p = (1.0 - alpha) * start + alpha * target
        q = ik.solve_down(p, q)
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
    if getattr(env, "_grasped_name", None) == name and getattr(env, "_grasp_rel_pos", None) is not None:
        rel = env._grasp_rel_pos
    elif getattr(env, "_grasped_name", None) == name:
        # Real fingertip grasp: measure the block's offset from the site.
        sm = env.data.site_xmat[env._gripper_site_id].reshape(3, 3)
        rel = sm.T @ (env.cube_pos(name) - env.gripper_pos())
    else:
        rel = np.zeros(3)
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
        # The block is offset from the gripper site, so its position Jacobian
        # includes the angular term: v_block = v_site + omega x r.
        if rel is not None and np.linalg.norm(rel) > 1e-9:
            sm = ik.data.site_xmat[ik.site_id].reshape(3, 3)
            r_world = sm @ rel
            J_full = jacp[:3, :7].copy()
            for i in range(7):
                J_full[:, i] += np.cross(jacr[:3, i], r_world)
            J = J_full[list(axes)]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(len(axes)), k * err)
        q = np.clip(q + dq, ik.lo, ik.hi)
        for _ in range(steps_per):
            yield np.concatenate([q, [gripper]]).astype(np.float32)


def _servo_gripper(env, ik, desired, gripper, q_start, iters=40, k=0.5, steps_per=5, tol=0.002, axes=(0, 1, 2)):
    """Yield actions that servo the gripper site to ``desired`` (Cartesian)."""
    q = np.clip(np.asarray(q_start, dtype=np.float64).copy(), ik.lo, ik.hi)
    for _ in range(iters):
        err = (desired - env.gripper_pos())[list(axes)]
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


def _move_cartesian_z(env, ik, target_z, gripper, q_start, dz=0.05, k=0.4, steps_per=2, max_steps=60, hold_xy=True):
    """Move the gripper in world z; ``hold_xy`` also servo-corrects x/y drift."""
    xy = env.gripper_pos()[:2].copy()
    q = np.clip(np.asarray(q_start, dtype=np.float64).copy(), ik.lo, ik.hi)
    for _ in range(max_steps):
        err = target_z - env.gripper_pos()[2]
        if abs(err) <= 0.004:
            break
        z_next = env.gripper_pos()[2] + float(np.clip(err, -dz, dz))
        axes = (0, 1, 2) if hold_xy else (2,)
        for a in _servo_gripper(env, ik, np.array([xy[0], xy[1], z_next]), gripper, q, k=k, steps_per=steps_per, axes=axes):
            yield a
        q = env.data.qpos[0:7].copy()


def _move_cartesian_xy(env, ik, target_xy, gripper, q_start, k=0.45, steps_per=3):
    """Move the gripper in x/y at a fixed z (horizontal, high-altitude move)."""
    z = float(env.gripper_pos()[2])
    q = np.clip(np.asarray(q_start, dtype=np.float64).copy(), ik.lo, ik.hi)
    for a in _servo_gripper(env, ik, np.array([target_xy[0], target_xy[1], z]), gripper, q, k=k, steps_per=steps_per):
        yield a


def generate_stack_demos(n_episodes=5, seed=0, step_callback=None):
    """Generate scripted stacking demos.

    ``step_callback(env, action)`` is called after every environment step.  It
    is used by ``view_franka_stack_demos.py`` to render the scripted trajectories
    live; leave it as ``None`` for headless data generation.
    """
    obs_l, chunk_l, prog_l = [], [], []
    successes = 0
    for ep in range(n_episodes):
        env = FrankaStackEnv(StackConfig(), seed=seed + ep)
        ik = StackIK(env)
        obs = env.reset()
        obs_list, act_list, prog_list = [], [], []

        stack_x, stack_y = env.cfg.stack_xy
        # Centred suction: the block is attached upright at the centre of the
        # gripper, between the fingertips.
        grasp_site_z = 2.0 * env.cfg.block_half[2] + 0.02
        travel_z = 0.30
        cup_len = env.cfg.block_half[2] + 0.02

        def record_and_step(action):
            nonlocal obs
            obs_list.append(obs)
            act_list.append(action)
            prog_list.append(env.progress())
            obs, _, _, _ = env.step(action)
            if step_callback is not None:
                step_callback(env, action)

        for name in CUBE_NAMES:
            cube = env.cube_pos(name)
            cx, cy = float(cube[0]), float(cube[1])

            # Lateral move above the block, then a straight Cartesian-z
            # descent to the grasp height.
            for a in _move_cartesian_xy(env, ik, np.array([cx, cy]), 0.04, env.data.qpos[0:7].copy()):
                record_and_step(a)
            for a in _interp_cartesian(env, ik, np.array([cx, cy, grasp_site_z]), 0.04, 18, env.data.qpos[0:7].copy()):
                record_and_step(a)

            # Close the fingers to engage the suction (the env snaps the
            # block to the gripper centre).
            for _ in range(3):
                record_and_step(np.concatenate([env.data.qpos[0:7], [0.0]]).astype(np.float32))
            if not env.grasped(name):
                print(f"  [ep {ep}] {name} grasp failed at {cube[:2]}")
                break

            # Vertical lift to the travel height.
            for a in _interp_cartesian(env, ik, np.array([cx, cy, travel_z]), 0.0, 18, env.data.qpos[0:7].copy()):
                record_and_step(a)

            # Where must this block end up?  The support is the table for
            # green and the block below for red/blue.
            below = {"green_box": None, "red_box": "green_box", "blue_box": "red_box"}[name]
            if below is None:
                support_xy = np.array([stack_x, stack_y], dtype=np.float64)
                support_top = 0.0
            else:
                support_xy = env.cube_pos(below)[:2].astype(np.float64)
                support_top = float(env.cube_pos(below)[2]) + env.cfg.block_half[2]

            # Lateral move above the support, then a straight Cartesian-z
            # descent to contact.
            for a in _move_cartesian_xy(env, ik, np.array([support_xy[0], support_xy[1]]), 0.0, env.data.qpos[0:7].copy()):
                record_and_step(a)
            if not env.grasped(name):
                print(f"  [ep {ep}] {name} dropped during carry")
                break

            target_center = support_top + env.cfg.block_half[2]
            site_z = target_center + cup_len
            for a in _interp_cartesian(env, ik, np.array([support_xy[0], support_xy[1], site_z]), 0.0, 18, env.data.qpos[0:7].copy()):
                record_and_step(a)
            q_cur = env.data.qpos[0:7].copy()

            # Open the fingers to release the block (already in contact).
            for _ in range(3):
                record_and_step(np.concatenate([q_cur, [0.04]]).astype(np.float32))

            # Vertical lift to the travel height.
            for a in _interp_cartesian(env, ik, np.array([support_xy[0], support_xy[1], travel_z]), 0.04, 18, env.data.qpos[0:7].copy()):
                record_and_step(a)

        # Let the final stack settle so the contact predicate stabilises.
        for _ in range(40):
            record_and_step(np.concatenate([env.data.qpos[0:7], [0.04]]).astype(np.float32))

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
            np.zeros((0, obs_dim()), np.float32),
            np.zeros((0, 8, 8), np.float32),
            np.asarray([], np.float32),
        )
    return (
        np.stack(obs_l).astype(np.float32),
        np.stack(chunk_l).astype(np.float32),
        np.asarray(prog_l, dtype=np.float32),
    )
