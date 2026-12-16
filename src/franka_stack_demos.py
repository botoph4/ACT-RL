"""Path-planned full-trajectory demonstrations for three-block stacking.

Every episode performs the complete green -> red -> blue sequence without
curriculum stages.  Grasp and placement orientations are aligned with each
square block's yaw modulo 90 degrees.  The wrist rotates at a safe travel
height, while approach, descent, lift, and placement keep the flange vertical
and use the same IK branch.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .franka_stack_env import CUBE_NAMES, FrankaStackEnv, StackConfig, obs_dim


HOME_Q = np.array([0.0, 0.3, 0.0, -1.57079, 0.0, 2.0, -0.7853])

# Flange-down orientation: the gripper site points straight down in world z.
# We keep the yaw aligned with the Panda home configuration instead of adding
# an unnecessary 90-degree wrist rotation; this keeps the flange vertical
# while avoiding a discontinuous IK branch switch at the first descent.
_z_axis = np.array([0.0, 0.0, -1.0])
_x_axis = np.array([0.0, 1.0, 0.0])
_x_axis = _x_axis - _z_axis * float(_x_axis @ _z_axis)
_x_axis = _x_axis / np.linalg.norm(_x_axis)
_y_axis = np.cross(_z_axis, _x_axis)
R_DOWN = np.stack([_x_axis, _y_axis, _z_axis], axis=1)


def wrap_angle(angle: float) -> float:
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def down_rotation(yaw: float = 0.0) -> np.ndarray:
    """Flange-down pose rotated by ``yaw`` around world z."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot_z = np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return rot_z @ R_DOWN


def matrix_down_yaw(rotation: np.ndarray) -> float:
    """Extract the z-rotation of a flange-down gripper rotation matrix."""
    relative = np.asarray(rotation, dtype=np.float64) @ R_DOWN.T
    return float(np.arctan2(relative[1, 0], relative[0, 0]))


def aligned_square_yaw(target_yaw: float, current_yaw: float) -> float:
    """Nearest square-symmetric yaw to ``target_yaw`` from ``current_yaw``."""
    candidates = [
        wrap_angle(float(target_yaw) + k * np.pi / 2.0)
        for k in range(4)
    ]
    return min(
        candidates,
        key=lambda candidate: abs(wrap_angle(candidate - current_yaw)),
    )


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

    def solve_down(self, target_p, q0, yaw: float = 0.0):
        """IK to ``target_p`` with a yaw-aligned flange-down pose."""
        return self.solve(target_p, q0, target_R=down_rotation(yaw))


def _interp(env, q_target, gripper, steps):
    q_start = env.data.qpos[0:7].copy()
    for i in range(steps):
        alpha = (i + 1) / steps
        q = (1 - alpha) * q_start + alpha * q_target
        yield np.concatenate([q, [gripper]]).astype(np.float32)


def _move_cartesian_pose(
    env,
    ik,
    target_xyz,
    gripper,
    q_seed,
    target_R=None,
    max_step=None,
    min_steps=4,
):
    """Move in a straight Cartesian line while preserving the target pose.

    ``target_R`` is held constant along the line.  When omitted, the current
    orientation at ``q_seed`` is preserved.
    """
    start = env.gripper_pos().copy()
    target = np.asarray(target_xyz, dtype=np.float64)
    distance = float(np.linalg.norm(target - start))
    if max_step is None:
        if env.cfg.grasp_mode == "contact":
            max_step = 0.0075
        else:
            max_step = 0.02
    steps = max(int(min_steps), int(np.ceil(distance / float(max_step))))
    q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), ik.lo, ik.hi)
    if target_R is None:
        target_R = ik.forward(q)[1]
    for i in range(steps):
        alpha = (i + 1) / steps
        p = (1.0 - alpha) * start + alpha * target
        q = ik.solve(p, q, target_R=target_R)
        yield np.concatenate([q, [gripper]]).astype(np.float32)


def _rotate_down_yaw(
    ik,
    target_yaw: float,
    gripper,
    q_seed,
    min_steps: int | None = None,
    max_step_rad: float | None = None,
):
    """Rotate a downward gripper to ``target_yaw`` without translating it."""
    q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), ik.lo, ik.hi)
    target_p, current_R = ik.forward(q)
    if min_steps is None:
        if ik.env.cfg.grasp_mode == "contact":
            min_steps = 10
        else:
            min_steps = 6
    if max_step_rad is None:
        if ik.env.cfg.grasp_mode == "contact":
            max_step_rad = np.deg2rad(2.0)
        else:
            max_step_rad = np.deg2rad(12.0)
    current_yaw = matrix_down_yaw(current_R)
    delta = wrap_angle(float(target_yaw) - current_yaw)
    if abs(delta) < 1e-5:
        return
    steps = max(
        int(min_steps),
        int(np.ceil(abs(delta) / float(max_step_rad))),
    )
    for i in range(steps):
        alpha = (i + 1) / steps
        q = ik.solve(
            target_p,
            q,
            target_R=down_rotation(current_yaw + alpha * delta),
        )
        yield np.concatenate([q, [gripper]]).astype(np.float32)


def generate_stack_demos(
    n_episodes=5,
    seed=0,
    step_callback=None,
    frame_callback=None,
    episode_end_callback=None,
    config: StackConfig | None = None,
):
    """Generate scripted stacking demos.

    The trajectory always executes the full green -> red -> blue stacking task.
    ``frame_callback(env, obs, action, progress, episode, step)`` runs *before*
    ``env.step`` so a recorded camera frame is strictly aligned with the current
    observation and outgoing action.  ``step_callback(env, action)`` runs after
    the simulator step for live viewers.  ``episode_end_callback(episode, env,
    success)`` runs once the complete episode has settled.
    """
    obs_l, chunk_l, prog_l = [], [], []
    successes = 0
    env = FrankaStackEnv(config or StackConfig(), seed=seed)
    ik = StackIK(env)
    for ep in range(n_episodes):
        # Reuse one env/model across episodes so viewers can keep a single
        # window open; reset(seed=...) resets the full episode state.
        obs = env.reset(seed=seed + ep)
        obs_list, act_list, prog_list = [], [], []

        stack_x, stack_y = env.cfg.stack_xy
        # Centred suction: the block is attached upright at the centre of the
        # gripper, between the fingertips.
        travel_z = 0.30
        cup_len = env.cfg.block_half[2] + 0.02

        episode_step = 0

        def record_and_step(action):
            nonlocal episode_step
            nonlocal obs
            current_progress = env.progress()
            if frame_callback is not None:
                frame_callback(env, obs, action, current_progress, ep, episode_step)
            obs_list.append(obs)
            act_list.append(action)
            prog_list.append(current_progress)
            obs, _, _, _ = env.step(action)
            episode_step += 1
            if step_callback is not None:
                step_callback(env, action)

        # Start from a smooth flange-down home pose.  The original home pose is
        # within ~12 degrees of this orientation, so this short joint-space
        # transition avoids a large orientation snap before the first grasp.
        down_home = ik.solve_down(env.gripper_pos(), HOME_Q)
        home_steps = 16 if env.cfg.grasp_mode == "contact" else 8
        for a in _interp(env, down_home, 0.04, home_steps):
            record_and_step(a)

        for name in CUBE_NAMES:
            cube = env.cube_pos(name)
            cx, cy = float(cube[0]), float(cube[1])
            if env.cfg.grasp_mode == "contact":
                # Align the physical pad centres (not the wrist site) with the
                # cube centre.  The pads sit ~3.65 mm below the gripper site.
                mujoco.mj_forward(env.model, env.data)
                pad_mid_z = 0.5 * (
                    env.data.geom_xpos[env._left_pad][2]
                    + env.data.geom_xpos[env._right_pad][2]
                )
                site_pad_offset = float(env.gripper_pos()[2] - pad_mid_z)
                grasp_site_z = float(cube[2] + site_pad_offset)
            else:
                grasp_site_z = 2.0 * env.cfg.block_half[2] + 0.02
            current_R = ik.forward(env.data.qpos[0:7])[1]
            current_yaw = matrix_down_yaw(current_R)
            grasp_yaw = aligned_square_yaw(env.block_yaw(name), current_yaw)
            grasp_R = down_rotation(grasp_yaw)

            # Move above the block first; rotate the wrist only at safe height.
            for a in _move_cartesian_pose(
                env,
                ik,
                np.array([cx, cy, travel_z]),
                0.04,
                env.data.qpos[0:7].copy(),
                target_R=current_R,
            ):
                record_and_step(a)
            for a in _rotate_down_yaw(
                ik,
                grasp_yaw,
                0.04,
                env.data.qpos[0:7].copy(),
            ):
                record_and_step(a)

            # Straight Cartesian-z descent with the finger axis aligned to the
            # randomly rotated square block.
            last_descent = None
            for a in _move_cartesian_pose(
                env,
                ik,
                np.array([cx, cy, grasp_site_z]),
                0.04,
                env.data.qpos[0:7].copy(),
                target_R=grasp_R,
            ):
                last_descent = a.copy()
                record_and_step(a)

            if env.cfg.grasp_mode == "contact":
                assert last_descent is not None
                # Let the position servos settle at the grasp pose before
                # applying closing force, then hold closure for contact
                # confirmation.
                for _ in range(6):
                    record_and_step(
                        np.concatenate([last_descent[:7], [0.04]]).astype(np.float32)
                    )
                close_pose = last_descent[:7].copy()
                for _ in range(6):
                    record_and_step(
                        np.concatenate([close_pose, [0.0]]).astype(np.float32)
                    )
            else:
                record_and_step(
                    np.concatenate([env.data.qpos[0:7], [0.0]]).astype(np.float32)
                )
            if not env.grasped(name):
                print(
                    f"  [ep {ep}] {name} grasp failed at {cube[:2]} "
                    f"yaw_error={env.grasp_yaw_error(name):.4f}"
                )
                break

            # Straight Cartesian-z lift while preserving the aligned pose.
            last_lift = None
            for a in _move_cartesian_pose(
                env,
                ik,
                np.array([cx, cy, travel_z]),
                0.0,
                env.data.qpos[0:7].copy(),
                target_R=grasp_R,
            ):
                last_lift = a.copy()
                record_and_step(a)
            if env.cfg.grasp_mode == "contact":
                assert last_lift is not None
                for _ in range(6):
                    record_and_step(
                        np.concatenate([last_lift[:7], [0.0]]).astype(np.float32)
                    )

            # Where must this block end up?  The support is the table for
            # green and the block below for red/blue.
            below = {"green_box": None, "red_box": "green_box", "blue_box": "red_box"}[name]
            if below is None:
                support_xy = np.array([stack_x, stack_y], dtype=np.float64)
                support_top = 0.0
                placement_target_yaw = 0.0
            else:
                support_xy = env.cube_pos(below)[:2].astype(np.float64)
                support_top = float(env.cube_pos(below)[2]) + env.cfg.block_half[2]
                placement_target_yaw = env.block_yaw(below)

            current_yaw = matrix_down_yaw(ik.forward(env.data.qpos[0:7])[1])
            place_yaw = aligned_square_yaw(placement_target_yaw, current_yaw)
            place_R = down_rotation(place_yaw)
            # Align the carried block to the support while at travel height.
            for a in _rotate_down_yaw(
                ik,
                place_yaw,
                0.0,
                env.data.qpos[0:7].copy(),
            ):
                record_and_step(a)

            # Straight Cartesian lateral move above the support.
            last_lateral = None
            for a in _move_cartesian_pose(
                env,
                ik,
                np.array([support_xy[0], support_xy[1], travel_z]),
                0.0,
                env.data.qpos[0:7].copy(),
                target_R=place_R,
            ):
                last_lateral = a.copy()
                record_and_step(a)
            if env.cfg.grasp_mode == "contact":
                assert last_lateral is not None
                for _ in range(4):
                    record_and_step(
                        np.concatenate([last_lateral[:7], [0.0]]).astype(np.float32)
                    )
            if not env.grasped(name):
                print(f"  [ep {ep}] {name} dropped during carry")
                break

            target_center = support_top + env.cfg.block_half[2]
            if env.cfg.grasp_mode == "contact":
                mujoco.mj_forward(env.model, env.data)
                pad_mid_z = 0.5 * (
                    env.data.geom_xpos[env._left_pad][2]
                    + env.data.geom_xpos[env._right_pad][2]
                )
                # While carried, the pad midpoint should be at the cube centre.
                pad_to_cube_z = float(env.cube_pos(name)[2] - pad_mid_z)
                site_z = float(
                    target_center
                    + site_pad_offset
                    - pad_to_cube_z
                    + env.cfg.contact_placement_clearance
                )
            else:
                site_z = target_center + cup_len
            last_place = None
            for a in _move_cartesian_pose(
                env,
                ik,
                np.array([support_xy[0], support_xy[1], site_z]),
                0.0,
                env.data.qpos[0:7].copy(),
                target_R=place_R,
            ):
                last_place = a.copy()
                record_and_step(a)
            if env.cfg.grasp_mode == "contact":
                assert last_place is not None
                for _ in range(3):
                    record_and_step(
                        np.concatenate([last_place[:7], [0.0]]).astype(np.float32)
                    )
                release_pose = last_place[:7].copy()
                for _ in range(12):
                    record_and_step(
                        np.concatenate([release_pose, [0.04]]).astype(np.float32)
                    )
            else:
                q_cur = env.data.qpos[0:7].copy()
                record_and_step(
                    np.concatenate([q_cur, [0.04]]).astype(np.float32)
                )

            # Straight Cartesian-z retreat to the travel height.
            for a in _move_cartesian_pose(
                env,
                ik,
                np.array([support_xy[0], support_xy[1], travel_z]),
                0.04,
                env.data.qpos[0:7].copy(),
                target_R=place_R,
            ):
                record_and_step(a)

        # Let the final stack settle so the contact predicate stabilises.
        hold_q = env.data.ctrl[:7].copy()
        for _ in range(40):
            record_and_step(np.concatenate([hold_q, [0.04]]).astype(np.float32))

        ok = env.success()
        successes += int(ok)
        if episode_end_callback is not None:
            episode_end_callback(ep, env, ok)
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
