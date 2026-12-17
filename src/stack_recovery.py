"""Closed-loop scripted recovery chunks for off-demonstration DAgger states.

Nearest-demonstration actions are reliable only close to the recorded
manifold.  When a failed student trajectory is far from every demonstration,
this module computes a conservative next-milestone target from the current
simulator state with the same Cartesian IK planner used to generate the 300
demonstrations.  It turns a far failure state into an executable expert-action
chunk instead of discarding it or copying an unrelated demonstration action.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .franka_stack_demos import (
    StackIK,
    aligned_square_yaw,
    down_rotation,
    matrix_down_yaw,
    wrap_angle,
)
from .franka_stack_env import CUBE_NAMES, FrankaStackEnv
from .lerobot_stack_act import progress_stage_id


class ScriptedRecoveryPlanner:
    """Plan a safe recovery chunk from an arbitrary student state."""

    def __init__(
        self,
        env: FrankaStackEnv,
        *,
        chunk_size: int,
        max_cartesian_step: float = 0.0075,
        max_rotation_step: float = math.radians(2.0),
        travel_z: float = 0.30,
    ) -> None:
        self.env = env
        self.chunk_size = int(chunk_size)
        self.max_cartesian_step = float(max_cartesian_step)
        self.max_rotation_step = float(max_rotation_step)
        self.travel_z = float(travel_z)
        self.ik = StackIK(env)
        self._left_pad = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "left_finger_pad",
        )
        self._right_pad = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "right_finger_pad",
        )

    def action_chunk(self) -> np.ndarray:
        """Return ``(chunk_size, 8)`` absolute joint/gripper targets."""
        q_current = self.env.data.qpos[:7].copy()
        position, rotation = self.ik.forward(q_current)
        target_q, gripper, _reason = self._next_milestone(
            q_current,
            position,
            rotation,
        )
        return self._interpolate(q_current, target_q, gripper)

    def _interpolate(
        self,
        q_current: np.ndarray,
        q_target: np.ndarray,
        gripper: float,
    ) -> np.ndarray:
        start_position, start_R = self.ik.forward(q_current)
        target_position, target_R = self.ik.forward(q_target)
        position_delta = target_position - start_position
        relative_R = target_R @ start_R.T
        rotation_vector = self.ik._rotvec(relative_R)
        rotation_angle = float(np.linalg.norm(rotation_vector))
        translation_steps = int(
            math.ceil(
                float(np.linalg.norm(position_delta))
                / max(self.max_cartesian_step, 1e-9)
            )
        )
        rotation_steps = int(
            math.ceil(
                rotation_angle / max(self.max_rotation_step, 1e-9)
            )
        )
        total_steps = max(1, translation_steps, rotation_steps)
        q_seed = q_current.copy()
        actions = np.empty((self.chunk_size, 8), dtype=np.float32)
        for index in range(self.chunk_size):
            alpha = min(1.0, (index + 1) / total_steps)
            waypoint = start_position + alpha * position_delta
            waypoint_R = (
                self._rotation_exp(alpha * rotation_vector) @ start_R
            )
            q_seed = self.ik.solve(
                waypoint,
                q_seed,
                target_R=waypoint_R,
            )
            actions[index, :7] = q_seed
        actions[:, 7] = float(np.clip(gripper, 0.0, 0.04))
        return actions

    @staticmethod
    def _rotation_exp(rotation_vector: np.ndarray) -> np.ndarray:
        theta = float(np.linalg.norm(rotation_vector))
        skew = np.array(
            [
                [0.0, -rotation_vector[2], rotation_vector[1]],
                [rotation_vector[2], 0.0, -rotation_vector[0]],
                [-rotation_vector[1], rotation_vector[0], 0.0],
            ],
            dtype=np.float64,
        )
        if theta < 1e-8:
            return np.eye(3) + skew
        return (
            np.eye(3)
            + math.sin(theta) / theta * skew
            + (1.0 - math.cos(theta)) / (theta * theta) * (skew @ skew)
        )

    def _next_milestone(
        self,
        q_current: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
    ) -> tuple[np.ndarray, float, str]:
        progress = self.env.progress()
        stage = progress_stage_id(progress)
        if stage >= 3:
            return self._safe_hold(q_current, position, rotation, 0.04, "done")

        target_name = CUBE_NAMES[stage]
        held_name = next(
            (name for name in CUBE_NAMES if self.env.grasped(name)),
            None,
        )
        if held_name is not None and held_name != target_name:
            return self._relocate_wrong_block(
                q_current,
                position,
                rotation,
                held_name,
            )
        if held_name == target_name:
            return self._place_held_target(
                q_current,
                position,
                rotation,
                target_name,
            )
        return self._approach_target(
            q_current,
            position,
            rotation,
            target_name,
        )

    def _safe_hold(
        self,
        q_current: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        gripper: float,
        reason: str,
    ) -> tuple[np.ndarray, float, str]:
        if float(position[2]) < self.travel_z - 0.008:
            target_q = self.ik.solve(
                np.array([position[0], position[1], self.travel_z]),
                q_current,
                target_R=rotation,
            )
            return target_q, gripper, f"{reason}:lift"
        return q_current.copy(), gripper, reason

    def _support_pose(self, name: str) -> tuple[np.ndarray, float, float]:
        below = {"green_box": None, "red_box": "green_box", "blue_box": "red_box"}[name]
        if below is None:
            support_xy = np.asarray(self.env.cfg.stack_xy, dtype=np.float64)
            support_top = 0.0
            target_yaw = 0.0
        else:
            support_xy = self.env.cube_pos(below)[:2].astype(np.float64)
            support_top = float(self.env.cube_pos(below)[2]) + self.env.cfg.block_half[2]
            target_yaw = float(self.env.block_yaw(below))
        target_center_z = support_top + self.env.cfg.block_half[2]
        return support_xy, target_center_z, target_yaw

    def _place_held_target(
        self,
        q_current: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        name: str,
    ) -> tuple[np.ndarray, float, str]:
        support_xy, target_center_z, target_yaw = self._support_pose(name)
        current_yaw = matrix_down_yaw(rotation)
        place_yaw = aligned_square_yaw(target_yaw, current_yaw)
        place_R = down_rotation(place_yaw)
        xy_error = float(np.linalg.norm(position[:2] - support_xy))
        yaw_error = abs(wrap_angle(place_yaw - current_yaw))
        below_travel = float(position[2]) < self.travel_z - 0.008

        if below_travel and xy_error > 0.015:
            target_q = self.ik.solve(
                np.array([position[0], position[1], self.travel_z]),
                q_current,
                target_R=rotation,
            )
            return target_q, 0.0, "lift_held"

        if xy_error > 0.010:
            target_z = (
                float(position[2])
                if below_travel
                else self.travel_z
            )
            target_q = self.ik.solve(
                np.array([support_xy[0], support_xy[1], target_z]),
                q_current,
                target_R=place_R,
            )
            return target_q, 0.0, "carry_to_support"

        if yaw_error > math.radians(5.0):
            target_z = (
                self.travel_z
                if not below_travel
                else float(position[2])
            )
            target_q = self.ik.solve(
                np.array([support_xy[0], support_xy[1], target_z]),
                q_current,
                target_R=place_R,
            )
            return target_q, 0.0, "rotate_held"

        site_to_cube_z = float(position[2] - self.env.cube_pos(name)[2])
        site_z = (
            float(target_center_z)
            + site_to_cube_z
            + float(self.env.cfg.contact_placement_clearance)
        )
        if float(position[2]) > site_z + 0.002:
            target_q = self.ik.solve(
                np.array([support_xy[0], support_xy[1], site_z]),
                q_current,
                target_R=place_R,
            )
            return target_q, 0.0, "descend_place"
        return q_current.copy(), 0.04, "release"

    def _approach_target(
        self,
        q_current: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        name: str,
    ) -> tuple[np.ndarray, float, str]:
        if self._target_already_placed(name):
            return self._safe_hold(
                q_current,
                position,
                rotation,
                0.04,
                "wait_stage_advance",
            )
        cube = self.env.cube_pos(name)
        cube_xy = cube[:2].astype(np.float64)
        current_yaw = matrix_down_yaw(rotation)
        grasp_yaw = aligned_square_yaw(
            float(self.env.block_yaw(name)),
            current_yaw,
        )
        grasp_R = down_rotation(grasp_yaw)
        xy_error = float(np.linalg.norm(position[:2] - cube_xy))
        yaw_error = abs(wrap_angle(grasp_yaw - current_yaw))
        below_travel = float(position[2]) < self.travel_z - 0.015
        if below_travel:
            if xy_error > 0.025 or yaw_error > math.radians(15.0):
                target_q = self.ik.solve(
                    np.array([position[0], position[1], self.travel_z]),
                    q_current,
                    target_R=rotation,
                )
                return target_q, 0.04, "clear_lift"
            if xy_error > 0.005:
                target_q = self.ik.solve(
                    np.array(
                        [
                            cube_xy[0],
                            cube_xy[1],
                            float(position[2]),
                        ]
                    ),
                    q_current,
                    target_R=grasp_R,
                )
                return target_q, 0.04, "correct_xy"
            if yaw_error > math.radians(5.0):
                target_q = self.ik.solve(
                    np.array([cube_xy[0], cube_xy[1], float(position[2])]),
                    q_current,
                    target_R=grasp_R,
                )
                return target_q, 0.04, "correct_yaw"
        elif xy_error > 0.010:
            target_q = self.ik.solve(
                np.array([cube_xy[0], cube_xy[1], self.travel_z]),
                q_current,
                target_R=rotation,
            )
            return target_q, 0.04, "move_above_target"

        if not below_travel and yaw_error > math.radians(5.0):
            target_q = self.ik.solve(
                np.array([cube_xy[0], cube_xy[1], self.travel_z]),
                q_current,
                target_R=grasp_R,
            )
            return target_q, 0.04, "align_yaw"

        mujoco.mj_forward(self.env.model, self.env.data)
        pad_mid_z = 0.5 * (
            self.env.data.geom_xpos[self._left_pad][2]
            + self.env.data.geom_xpos[self._right_pad][2]
        )
        site_pad_offset = float(position[2] - pad_mid_z)
        grasp_site_z = float(cube[2] + site_pad_offset)
        if float(position[2]) > grasp_site_z + 0.002:
            target_q = self.ik.solve(
                np.array([cube_xy[0], cube_xy[1], grasp_site_z]),
                q_current,
                target_R=grasp_R,
            )
            return target_q, 0.04, "descend_grasp"
        return q_current.copy(), 0.0, "close_gripper"

    def _relocate_wrong_block(
        self,
        q_current: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        held_name: str,
    ) -> tuple[np.ndarray, float, str]:
        if self._target_already_placed(held_name):
            # Progress advances when contact is established, possibly before
            # the release command has finished opening the fingers.  Open at
            # the current pose instead of lifting a block already on the stack.
            return q_current.copy(), 0.04, "finish_release"
        if float(position[2]) < self.travel_z - 0.008:
            target_q = self.ik.solve(
                np.array([position[0], position[1], self.travel_z]),
                q_current,
                target_R=rotation,
            )
            return target_q, 0.0, "relocate:lift"

        slot_xy = self._free_slot(held_name)
        current_yaw = matrix_down_yaw(rotation)
        target_yaw = aligned_square_yaw(0.0, current_yaw)
        pose_R = down_rotation(target_yaw)
        xy_error = float(np.linalg.norm(position[:2] - slot_xy))
        if xy_error > 0.004:
            target_q = self.ik.solve(
                np.array([slot_xy[0], slot_xy[1], self.travel_z]),
                q_current,
                target_R=rotation,
            )
            return target_q, 0.0, "relocate:carry"
        if abs(wrap_angle(target_yaw - current_yaw)) > math.radians(5.0):
            target_q = self.ik.solve(
                np.array([slot_xy[0], slot_xy[1], self.travel_z]),
                q_current,
                target_R=pose_R,
            )
            return target_q, 0.0, "relocate:align"

        site_to_cube_z = float(position[2] - self.env.cube_pos(held_name)[2])
        site_z = (
            float(self.env.cfg.block_half[2])
            + site_to_cube_z
            + float(self.env.cfg.contact_placement_clearance)
        )
        if float(position[2]) > site_z + 0.002:
            target_q = self.ik.solve(
                np.array([slot_xy[0], slot_xy[1], site_z]),
                q_current,
                target_R=pose_R,
            )
            return target_q, 0.0, "relocate:descend"
        return q_current.copy(), 0.04, "relocate:release"

    def _free_slot(self, held_name: str) -> np.ndarray:
        others = [
            self.env.cube_pos(name)[:2]
            for name in CUBE_NAMES
            if name != held_name
        ]
        candidates = [
            np.asarray(slot, dtype=np.float64)
            for slot in self.env.cfg.slots
        ]
        candidates.append(np.asarray(self.env.cfg.stack_xy, dtype=np.float64))

        def clearance(candidate: np.ndarray) -> float:
            distances = [
                float(np.linalg.norm(candidate - other))
                for other in others
            ]
            distances.append(
                float(
                    np.linalg.norm(
                        candidate - np.asarray(self.env.cfg.stack_xy)
                    )
                )
            )
            return min(distances)

        # Do not select the stack itself even when it happens to be farthest.
        slot_candidates = candidates[:-1]
        return max(slot_candidates, key=clearance)

    def _target_already_placed(self, name: str) -> bool:
        if name == "green_box":
            return (
                self.env.cube_on_table(name)
                and float(
                    np.linalg.norm(
                        self.env.cube_pos(name)[:2]
                        - np.asarray(self.env.cfg.stack_xy)
                    )
                )
                < self.env.cfg.stack_xy_tol
            )
        below = "green_box" if name == "red_box" else "red_box"
        return self.env.cube_stacked_on(name, below)
