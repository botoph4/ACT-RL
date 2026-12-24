"""Three-block Franka stacking environment with wrist-camera support.

The environment provides kinematic 7-DoF arm targets, a centre grasp/release
command, randomized three-block layouts, contact-based whole-stack success,
stage-completion progress, and runtime injection of the wrist camera used by
the LeRobot dataset and ACT-RL pipeline.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
XML = str(ROOT / "assets" / "mujoco_menagerie" / "franka_emika_panda" / "franka_stack.xml")

CUBE_NAMES = ["green_box", "red_box", "blue_box"]
STACK_ORDER = ["green_box", "red_box", "blue_box"]
STACK_XY = (0.56, 0.08)

# Wrist camera attached to the Panda hand.  The pose is chosen so the image
# contains both finger pads and the block immediately below the gripper.
WRIST_CAMERA_NAME = "wrist"
WRIST_CAMERA_POS = (0.055, 0.0, 0.035)
WRIST_CAMERA_QUAT = (0.191519, 0.680676, 0.680676, 0.191519)
WRIST_CAMERA_FOVY = 75.0

THIRD_PERSON_CAMERA_NAME = "third_person"
THIRD_PERSON_CAMERA_POS = (0.70, -0.30, 0.44)
THIRD_PERSON_CAMERA_TARGET = (0.45, 0.06, 0.11)
THIRD_PERSON_CAMERA_FOVY = 50.0

GRIPPER_FORCE_SENSOR = "gripper_force"
GRIPPER_TORQUE_SENSOR = "gripper_torque"
GRIPPER_WRENCH_DIM = 6

OBSERVABLE_ENV_STATE_DIM = 7  # gripper (3) + known stack target (3) + grasped (1)

# Muted background colours deliberately avoid the red/green/blue block colours.
DEFAULT_BACKGROUND_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.20, 0.30, 0.43, 1.0),
    (0.40, 0.35, 0.29, 1.0),
    (0.17, 0.35, 0.33, 1.0),
    (0.34, 0.28, 0.40, 1.0),
    (0.43, 0.42, 0.38, 1.0),
    (0.28, 0.35, 0.25, 1.0),
)


@dataclass
class StackConfig:
    substeps: int = 5
    max_steps: int = 1200
    # "contact" uses real MuJoCo finger-pad contacts and friction.
    # "kinematic" preserves the old forced-centre attachment for legacy runs.
    grasp_mode: str = "contact"
    grasp_confirm_steps: int = 2
    contact_release_step: float = 0.004
    contact_placement_clearance: float = 0.002
    finger_friction: tuple[float, float, float] = (1.8, 1.4, 0.02)
    block_friction: tuple[float, float, float] = (1.4, 1.2, 0.02)
    contact_condim: int = 4
    # Half-extents of each 0.04 m block.  The grasp is a kinematic centre
    # attachment between the fingertips, so block stability does not depend on
    # finger-pad friction in this simulation.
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
    # Independent workspace sampling for broad initial-pose coverage.  When
    # enabled, three collision-free positions are sampled first and then
    # randomly permuted across the green/red/blue blocks.
    randomize_positions: bool = False
    position_x_range: tuple[float, float] = (0.34, 0.62)
    position_y_range: tuple[float, float] = (-0.07, 0.20)
    min_block_separation: float = 0.095
    min_stack_clearance: float = 0.090
    # Optional rz/yaw randomization.  New datasets enable this; keeping it
    # false preserves the original fixed-orientation layout for old scripts.
    randomize_yaw: bool = False
    yaw_range: tuple[float, float] = (-math.pi, math.pi)
    # Randomize the floor/background colour independently for every episode.
    randomize_background: bool = False
    background_colors: tuple[tuple[float, float, float, float], ...] = (
        DEFAULT_BACKGROUND_COLORS
    )
    # When False, observation.environment_state keeps the legacy 16-D schema.
    include_yaw: bool = True
    # When False, environment_state omits simulator-only exact block xyz/yaw.
    # It then contains only gripper xyz, known stack target xyz, and grasp flag.
    include_block_state: bool = True
    # A square has four equivalent grasp orientations separated by pi/2.
    # Enforce that the finger-separation axis is aligned with a cube side
    # before the kinematic centre grasp is allowed to attach.
    require_grasp_alignment: bool = True
    grasp_alignment_tol: float = math.radians(10.0)
    # Upper blocks must also be rotated into a square-symmetric alignment
    # with the supporting block, rather than merely contacting it off-axis.
    require_stack_alignment: bool = True
    stack_alignment_tol: float = math.radians(10.0)
    # Kept clear of all three pickup slots so the 95 mm open gripper cannot
    # brush an already placed tower while approaching the next block.
    stack_xy: tuple[float, float] = (0.54, 0.02)
    stack_xy_tol: float = 0.04
    stack_persist_steps: int = 20
    # Task reward.  The defaults preserve the original scripted-task reward;
    # RL scripts can lower the time cost and add velocity/acceleration terms.
    reward_time: float = 0.01
    # Full 8-D command jerk (gripper scaled to [0, 1]).
    reward_jerk: float = 0.01
    # Optional 7-arm-joint jerk term, excluding the binary gripper switch.
    reward_joint_jerk: float = 0.0
    reward_qvel: float = 0.0
    reward_qacc: float = 0.0
    reward_progress: float = 1.0
    reward_progress_gamma: float = 0.995
    success_bonus: float = 10.0


def env_state_dim(
    include_yaw: bool = True,
    include_block_state: bool = True,
) -> int:
    block_dims = 3 * 3 + (3 if include_yaw else 0) if include_block_state else 0
    return 3 + block_dims + 3 + 1


def obs_dim(include_yaw: bool = True, include_block_state: bool = True) -> int:
    return 7 + 1 + env_state_dim(include_yaw, include_block_state)


def action_dim() -> int:
    return 8


def load_stack_model(xml_path: str | None = None) -> mujoco.MjModel:
    """Load the stack scene and ensure the tracked wrist camera exists.

    The vendored ``mujoco_menagerie`` checkout is intentionally ignored by
    Git, so the camera is injected at runtime through ``MjSpec`` when the
    local Panda XML does not already define it.  This makes the recorded
    dataset reproducible from a clean checkout.
    """
    path = xml_path or XML
    model = mujoco.MjModel.from_xml_path(path)
    has_wrist = (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            WRIST_CAMERA_NAME,
        )
        >= 0
    )
    has_third = (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            THIRD_PERSON_CAMERA_NAME,
        )
        >= 0
    )
    wrench_sensors = (GRIPPER_FORCE_SENSOR, GRIPPER_TORQUE_SENSOR)
    has_wrench = all(
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SENSOR,
            name,
        )
        >= 0
        for name in wrench_sensors
    )
    if has_wrist and has_third and has_wrench:
        return model

    if not hasattr(mujoco, "MjSpec"):
        raise RuntimeError(
            f"MuJoCo scene has no '{WRIST_CAMERA_NAME}' camera and MjSpec is unavailable; "
            "install MuJoCo >= 3.3 to inject the wrist camera."
        )
    spec = mujoco.MjSpec.from_file(path)
    hand = spec.body("hand")
    if hand is None and not has_wrist:
        raise RuntimeError("Panda 'hand' body was not found in the stack scene")
    if not has_wrist:
        hand.add_camera(
            name=WRIST_CAMERA_NAME,
            pos=list(WRIST_CAMERA_POS),
            quat=list(WRIST_CAMERA_QUAT),
            fovy=WRIST_CAMERA_FOVY,
        )
    if not has_third:
        position = np.asarray(THIRD_PERSON_CAMERA_POS, dtype=np.float64)
        target = np.asarray(THIRD_PERSON_CAMERA_TARGET, dtype=np.float64)
        forward = target - position
        forward /= np.linalg.norm(forward)
        camera_z = -forward
        camera_x = np.cross(np.array([0.0, 0.0, 1.0]), camera_z)
        camera_x /= np.linalg.norm(camera_x)
        camera_y = np.cross(camera_z, camera_x)
        rotation = np.stack([camera_x, camera_y, camera_z], axis=1)
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
        spec.worldbody.add_camera(
            name=THIRD_PERSON_CAMERA_NAME,
            pos=list(THIRD_PERSON_CAMERA_POS),
            quat=quat.tolist(),
            fovy=THIRD_PERSON_CAMERA_FOVY,
        )
    if not has_wrench:
        if spec.site("gripper") is None:
            raise RuntimeError("Panda 'gripper' site was not found for wrench sensors")
        for name, sensor_type in (
            (GRIPPER_FORCE_SENSOR, mujoco.mjtSensor.mjSENS_FORCE),
            (GRIPPER_TORQUE_SENSOR, mujoco.mjtSensor.mjSENS_TORQUE),
        ):
            spec.add_sensor(
                name=name,
                type=sensor_type,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname="gripper",
            )
    return spec.compile()


class CameraRenderer:
    """Reusable offscreen renderer for a named MuJoCo camera."""

    def __init__(
        self,
        model: mujoco.MjModel,
        size: int = 128,
        camera_name: str = WRIST_CAMERA_NAME,
    ):
        self.size = int(size)
        self.camera_name = camera_name
        self.renderer = mujoco.Renderer(model, height=self.size, width=self.size)

    def render(self, data: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(data, camera=self.camera_name)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


class WristCameraRenderer(CameraRenderer):
    """Offscreen wrist-camera renderer for policy input."""

    def __init__(self, model: mujoco.MjModel, size: int = 128):
        super().__init__(model, size=size, camera_name=WRIST_CAMERA_NAME)


class ThirdPersonCameraRenderer(CameraRenderer):
    """Offscreen front-oblique camera covering the full workspace."""

    def __init__(self, model: mujoco.MjModel, size: int = 128):
        super().__init__(
            model,
            size=size,
            camera_name=THIRD_PERSON_CAMERA_NAME,
        )


class FrankaStackEnv:
    def __init__(
        self,
        config: StackConfig | None = None,
        seed: int = 0,
        model: mujoco.MjModel | None = None,
    ):
        self.cfg = config or StackConfig()
        if self.cfg.grasp_mode not in {"contact", "kinematic"}:
            raise ValueError(
                f"Unknown grasp_mode {self.cfg.grasp_mode!r}; "
                "expected 'contact' or 'kinematic'"
            )
        self.model = model if model is not None else load_stack_model()
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self._cube_bodies = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in CUBE_NAMES]
        self._cube_geoms = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in CUBE_NAMES]
        self._cube_geom_id = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in CUBE_NAMES}
        self._cube_body_id = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in CUBE_NAMES}
        self._hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._left_pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
        self._right_pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad")
        finger_bodies = {
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                "left_finger",
            ),
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                "right_finger",
            ),
        }
        finger_geoms = [
            geom_id
            for geom_id in range(self.model.ngeom)
            if int(self.model.geom_bodyid[geom_id]) in finger_bodies
            and int(self.model.geom_contype[geom_id]) + int(
                self.model.geom_conaffinity[geom_id]
            )
            > 0
        ]
        for geom_id in finger_geoms:
            self.model.geom_friction[geom_id] = np.asarray(
                self.cfg.finger_friction,
                dtype=np.float64,
            )
            self.model.geom_condim[geom_id] = int(self.cfg.contact_condim)
        for geom_id in self._cube_geoms:
            self.model.geom_friction[geom_id] = np.asarray(
                self.cfg.block_friction,
                dtype=np.float64,
            )
            self.model.geom_condim[geom_id] = int(self.cfg.contact_condim)
        self._floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._floor_original_rgba = self.model.geom_rgba[self._floor_id].copy()
        self._current_background_rgba = self._floor_original_rgba.copy()
        self._gripper_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
        self._wrench_sensor_adr: list[int] = []
        for sensor_name in (GRIPPER_FORCE_SENSOR, GRIPPER_TORQUE_SENSOR):
            sensor_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_SENSOR,
                sensor_name,
            )
            if sensor_id < 0 or int(self.model.sensor_dim[sensor_id]) != 3:
                raise RuntimeError(
                    f"invalid '{sensor_name}' sensor in stack model"
                )
            self._wrench_sensor_adr.append(int(self.model.sensor_adr[sensor_id]))
        # Kinematic suction: when a block is grasped, its pose is overridden
        # every step to follow the gripper rigidly (no contact solver involved).
        self._grasped_name: str | None = None
        self._grasp_rel_pos: np.ndarray | None = None
        self._grasp_rel_mat: np.ndarray | None = None
        self._contact_streak = {name: 0 for name in CUBE_NAMES}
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
        self.last_info: dict[str, object] = {}
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._apply_background()
        self.data.qpos[:] = self.home_qpos
        # Optionally sample independent broad workspace positions and randomly
        # permute which colour occupies each sampled position.  The legacy
        # fixed-slot mode remains unchanged for comparable benchmarks.
        if self.cfg.randomize_positions:
            positions = self._sample_random_positions()
        elif self.cfg.randomize:
            order = self.rng.permutation(len(self.cfg.slots))
            positions: list[tuple[float, float]] = []
            for k in order:
                sx, sy = self.cfg.slots[int(k)]
                jx = self.rng.uniform(-self.cfg.slot_jitter, self.cfg.slot_jitter) if self.cfg.randomize else 0.0
                jy = self.rng.uniform(-self.cfg.slot_jitter, self.cfg.slot_jitter) if self.cfg.randomize else 0.0
                x = float(sx + jx)
                y = float(sy + jy)
                positions.append((x, y))
        else:
            order = list(range(len(self.cfg.slots)))
            positions = [
                (
                    float(self.cfg.slots[int(k)][0]),
                    float(self.cfg.slots[int(k)][1]),
                )
                for k in order
            ]
        for name, (x, y) in zip(CUBE_NAMES, positions):
            if self.cfg.randomize_yaw and self.cfg.include_yaw:
                yaw = float(self.rng.uniform(*self.cfg.yaw_range))
            else:
                yaw = 0.0
            quat = np.array(
                [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)],
                dtype=np.float64,
            )
            qadr = self._cube_qposadr[name]
            self.data.qpos[qadr : qadr + 3] = [x, y, self.cfg.block_half[2]]
            self.data.qpos[qadr + 3 : qadr + 7] = quat
        self.data.qvel[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.ctrl[:] = self.home_ctrl
        self._grasped_name = None
        self._grasp_rel_pos = None
        self._grasp_rel_mat = None
        self._contact_streak = {name: 0 for name in CUBE_NAMES}
        self.t = 0
        self.last_action = self.home_ctrl.astype(np.float32).copy()
        self.last_info = {}
        self._stack_steps = 0
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        self._last_progress = self.progress()
        self._prev_qpos = self.data.qpos[0:7].copy()
        self._prev_dq = np.zeros(7, dtype=np.float64)
        self._prev_cmd_vel = np.zeros(8, dtype=np.float64)
        self._prev_cmd_acc = np.zeros(8, dtype=np.float64)
        self._prev_joint_vel = np.zeros(7, dtype=np.float64)
        self._prev_joint_acc = np.zeros(7, dtype=np.float64)
        return self.observe()

    def _sample_random_positions(self) -> list[tuple[float, float]]:
        x_low, x_high = self.cfg.position_x_range
        y_low, y_high = self.cfg.position_y_range
        if not x_low < x_high or not y_low < y_high:
            raise ValueError("position ranges must be non-empty")
        min_separation = float(self.cfg.min_block_separation)
        stack_xy = np.asarray(self.cfg.stack_xy, dtype=np.float64)
        min_clearance = float(self.cfg.min_stack_clearance)
        sampled: list[tuple[float, float]] = []
        for _ in range(10000):
            candidate = (
                float(self.rng.uniform(x_low, x_high)),
                float(self.rng.uniform(y_low, y_high)),
            )
            if (
                np.linalg.norm(
                    np.asarray(candidate) - stack_xy
                )
                < min_clearance
            ):
                continue
            if any(
                math.hypot(
                    candidate[0] - existing[0],
                    candidate[1] - existing[1],
                )
                < min_separation
                for existing in sampled
            ):
                continue
            sampled.append(candidate)
            if len(sampled) == len(CUBE_NAMES):
                break
        if len(sampled) != len(CUBE_NAMES):
            raise RuntimeError(
                "could not sample three non-overlapping block positions"
            )
        # Explicitly permute the three sampled locations across colour names.
        assignment = self.rng.permutation(len(CUBE_NAMES))
        return [sampled[int(index)] for index in assignment]

    def reset_with_block_poses(
        self,
        poses: dict[str, tuple[float, float, float]],
        *,
        seed: int | None = None,
    ) -> np.ndarray:
        """Reset the arm, then place all three blocks at explicit table poses.

        ``poses`` maps each block name to ``(x, y, yaw_rad)``.  The blocks are
        settled against the table before control starts; this is intended for
        interactive scene specification and evaluation, not for training data.
        """
        unknown = set(poses) - set(CUBE_NAMES)
        missing = set(CUBE_NAMES) - set(poses)
        if unknown or missing:
            raise ValueError(
                f"block pose keys must be {CUBE_NAMES}; "
                f"unknown={sorted(unknown)}, missing={sorted(missing)}"
            )
        self.reset(seed)
        for name in CUBE_NAMES:
            x, y, yaw = (float(value) for value in poses[name])
            if not np.isfinite([x, y, yaw]).all():
                raise ValueError(f"{name} pose contains a non-finite value")
            quat = np.array(
                [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)],
                dtype=np.float64,
            )
            qadr = self._cube_qposadr[name]
            self.data.qpos[qadr : qadr + 3] = [
                x,
                y,
                self.cfg.block_half[2],
            ]
            self.data.qpos[qadr + 3 : qadr + 7] = quat
        self.data.qvel[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.ctrl[:] = self.home_ctrl
        self._grasped_name = None
        self._grasp_rel_pos = None
        self._grasp_rel_mat = None
        self._contact_streak = {name: 0 for name in CUBE_NAMES}
        self.t = 0
        self._stack_steps = 0
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        self.last_action = self.home_ctrl.astype(np.float32).copy()
        self.last_info = {}
        self._last_progress = self.progress()
        self._prev_qpos = self.data.qpos[0:7].copy()
        self._prev_dq = np.zeros(7, dtype=np.float64)
        self._prev_cmd_vel = np.zeros(8, dtype=np.float64)
        self._prev_cmd_acc = np.zeros(8, dtype=np.float64)
        self._prev_joint_vel = np.zeros(7, dtype=np.float64)
        self._prev_joint_acc = np.zeros(7, dtype=np.float64)
        return self.observe()

    def _apply_background(
        self,
        color: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Set floor/background colour without perturbing dynamics."""
        if color is None:
            if not self.cfg.randomize_background:
                return
            colors = np.asarray(self.cfg.background_colors, dtype=np.float64)
            if colors.ndim != 2 or colors.shape[0] == 0 or colors.shape[1] != 4:
                raise ValueError(
                    "background_colors must be a non-empty list of RGBA tuples"
                )
            selected = colors[int(self.rng.integers(0, colors.shape[0]))]
        else:
            selected = np.asarray(color, dtype=np.float64)
        if selected.shape != (4,):
            raise ValueError(
                f"background colour must have shape (4,), got {selected.shape}"
            )
        # The stock scene uses a textured material on the floor. Clearing the
        # material makes geom_rgba authoritative and produces clear per-episode
        # visual diversity without changing contacts or object appearance.
        self.model.geom_matid[self._floor_id] = -1
        self.model.geom_rgba[self._floor_id] = selected
        self._current_background_rgba = selected.copy()

    def snapshot(self) -> dict[str, object]:
        """Capture the complete simulator and controller state for GRPO."""
        data = mujoco.MjData(self.model)
        mujoco.mj_copyData(data, self.model, self.data)
        return {
            "data": data,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "last_action": None if self.last_action is None else self.last_action.copy(),
            "t": int(self.t),
            "stack_steps": int(self._stack_steps),
            "last_progress": float(self._last_progress),
            "prev_qpos": self._prev_qpos.copy(),
            "prev_dq": self._prev_dq.copy(),
            "prev_cmd_vel": self._prev_cmd_vel.copy(),
            "prev_cmd_acc": self._prev_cmd_acc.copy(),
            "prev_joint_vel": self._prev_joint_vel.copy(),
            "prev_joint_acc": self._prev_joint_acc.copy(),
            "grasped_name": self._grasped_name,
            "grasp_rel_pos": (
                None if self._grasp_rel_pos is None else self._grasp_rel_pos.copy()
            ),
            "grasp_rel_mat": (
                None if self._grasp_rel_mat is None else self._grasp_rel_mat.copy()
            ),
            "contact_streak": {
                name: int(value) for name, value in self._contact_streak.items()
            },
            "background_rgba": self._current_background_rgba.copy(),
        }

    def restore(self, state: dict[str, object]) -> None:
        """Restore a state captured by :meth:`snapshot` without resetting RNG."""
        saved_data = state["data"]
        if not isinstance(saved_data, mujoco.MjData):
            raise ValueError("invalid FrankaStackEnv snapshot")
        mujoco.mj_copyData(self.data, self.model, saved_data)
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        last_action = state["last_action"]
        self.last_action = (
            None if last_action is None else np.asarray(last_action).copy()
        )
        self.t = int(state["t"])
        self._stack_steps = int(state["stack_steps"])
        self._last_progress = float(state["last_progress"])
        self._prev_qpos = np.asarray(state["prev_qpos"]).copy()
        self._prev_dq = np.asarray(state["prev_dq"]).copy()
        self._prev_cmd_vel = np.asarray(state["prev_cmd_vel"]).copy()
        self._prev_cmd_acc = np.asarray(state["prev_cmd_acc"]).copy()
        self._prev_joint_vel = np.asarray(state["prev_joint_vel"]).copy()
        self._prev_joint_acc = np.asarray(state["prev_joint_acc"]).copy()
        self._grasped_name = state["grasped_name"]
        rel_pos = state["grasp_rel_pos"]
        rel_mat = state["grasp_rel_mat"]
        self._grasp_rel_pos = None if rel_pos is None else np.asarray(rel_pos).copy()
        self._grasp_rel_mat = None if rel_mat is None else np.asarray(rel_mat).copy()
        saved_streak = state.get("contact_streak", {})
        self._contact_streak = {
            name: int(saved_streak.get(name, 0)) for name in CUBE_NAMES
        }
        saved_background = state.get("background_rgba")
        if (
            self.cfg.randomize_background
            and isinstance(saved_background, np.ndarray)
            and saved_background.shape == (4,)
        ):
            self._apply_background(tuple(saved_background.tolist()))

    def cube_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def gripper_pos(self) -> np.ndarray:
        return self.data.site("gripper").xpos.copy()

    def gripper_wrench(self) -> np.ndarray:
        """Return six-axis force/torque in the gripper site coordinate frame."""
        wrench = np.empty(GRIPPER_WRENCH_DIM, dtype=np.float32)
        for index, address in enumerate(self._wrench_sensor_adr):
            wrench[index * 3 : index * 3 + 3] = self.data.sensordata[
                address : address + 3
            ]
        return wrench

    def contact_and_lift_ready(
        self,
        gripper_command: float,
    ) -> tuple[float, float]:
        """Planner-derived labels for the two-output contact referee.

        ``contact`` means a finger pad is in contact with a block.
        ``lift_ready`` is true after stable grasp formation at a pickup slot,
        while the block is still near the table and before stack placement.
        """
        pad_contact = any(
            count > 0 for count in self._contact_streak.values()
        )
        contact = float(pad_contact or self._grasped_name is not None)
        lift_ready = 0.0
        if (
            contact > 0.5
            and self._grasped_name is not None
            and float(gripper_command) < 0.02
        ):
            cube_xy = self.cube_pos(self._grasped_name)[:2]
            at_pick_location = (
                float(
                    np.linalg.norm(
                        cube_xy
                        - np.asarray(self.cfg.stack_xy, dtype=np.float64)
                    )
                )
                > 0.07
            )
            near_grasp_height = float(self.gripper_pos()[2]) < 0.09
            lift_ready = float(at_pick_location and near_grasp_height)
        return contact, lift_ready

    def finger_open(self) -> float:
        return float((self.data.qpos[7] + self.data.qpos[8]) / 2.0)

    def block_yaw(self, name: str) -> float:
        """Current yaw (radians) of a block around world z."""
        rot = self.data.xmat[self._cube_body_id[name]].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def gripper_axis_yaw(self) -> float:
        """World yaw of the line connecting the two finger-pad centres."""
        left = self.data.geom_xpos[self._left_pad]
        right = self.data.geom_xpos[self._right_pad]
        axis = right[:2] - left[:2]
        return float(math.atan2(axis[1], axis[0]))

    @staticmethod
    def _wrap_period(angle: float, period: float) -> float:
        return (angle + 0.5 * period) % period - 0.5 * period

    def grasp_yaw_error(self, name: str) -> float:
        """Signed finger-axis/block-side mismatch modulo square symmetry."""
        return self._wrap_period(
            self.gripper_axis_yaw() - self.block_yaw(name),
            math.pi / 2.0,
        )

    def observe(self) -> np.ndarray:
        grasped_flag = 0.0 if self._grasped_name is None else 1.0
        values = [
            self.data.qpos[0:7],
            np.array([self.finger_open()], dtype=np.float32),
            self.gripper_pos(),
        ]
        if self.cfg.include_block_state:
            values.extend(self.cube_pos(n) for n in CUBE_NAMES)
        values.extend(
            [
                np.array([*self.cfg.stack_xy, 0.06], dtype=np.float32),
                np.array([grasped_flag], dtype=np.float32),
            ]
        )
        if self.cfg.include_yaw and self.cfg.include_block_state:
            values.append(
                np.array(
                    [self.block_yaw(n) for n in CUBE_NAMES],
                    dtype=np.float32,
                )
            )
        return np.concatenate(values).astype(np.float32)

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

    def pad_normal_forces(self, name: str) -> tuple[float, float]:
        """Sum positive normal contact force on both finger pads."""
        cube = self._cube_geom_id[name]
        left = right = 0.0
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact[: self.data.ncon]):
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if cube not in (g1, g2):
                continue
            other = g2 if g1 == cube else g1
            if other not in (self._left_pad, self._right_pad):
                continue
            mujoco.mj_contactForce(self.model, self.data, index, force)
            value = max(0.0, float(force[0]))
            if other == self._left_pad:
                left += value
            else:
                right += value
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
        if self.cfg.require_stack_alignment:
            relative_yaw = self._wrap_period(
                self.block_yaw(name) - self.block_yaw(below),
                math.pi / 2.0,
            )
            if abs(relative_yaw) > self.cfg.stack_alignment_tol:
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
        """Ordered task completion: green, then red on green, then blue on red."""
        green_placed = (
            self.cube_on_table("green_box")
            and np.linalg.norm(self.cube_pos("green_box")[:2] - np.asarray(self.cfg.stack_xy))
            < self.cfg.stack_xy_tol
        )
        if not green_placed:
            return 0.0
        red_stacked = self.cube_stacked_on("red_box", "green_box")
        if not red_stacked:
            return 0.3
        blue_stacked = self.cube_stacked_on("blue_box", "red_box")
        if not blue_stacked:
            return 0.6
        return 1.0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.asarray(action, dtype=np.float32)
        last = self.last_action if self.last_action is not None else a
        command_scale = np.ones(8, dtype=np.float32)
        command_scale[7] = 25.0
        cmd_vel = (a - last) * command_scale
        cmd_acc = cmd_vel - self._prev_cmd_vel.astype(np.float32)
        cmd_jerk = cmd_acc - self._prev_cmd_acc.astype(np.float32)
        cmd_vel_norm = float(np.linalg.norm(cmd_vel))
        cmd_acc_norm = float(np.linalg.norm(cmd_acc))
        cmd_jerk_norm = float(np.linalg.norm(cmd_jerk))
        joint_vel = a[:7] - last[:7]
        joint_acc = joint_vel - self._prev_joint_vel.astype(np.float32)
        joint_jerk = joint_acc - self._prev_joint_acc.astype(np.float32)
        joint_vel_norm = float(np.linalg.norm(joint_vel))
        joint_acc_norm = float(np.linalg.norm(joint_acc))
        joint_jerk_norm = float(np.linalg.norm(joint_jerk))
        prev_qpos = self.data.qpos[0:7].copy()

        # The arm always receives joint position targets.  In kinematic mode
        # it is teleported for legacy compatibility.  In contact mode it is
        # integrated by the high-gain position servos with inertial/gravity
        # bias compensation, preserving physically consistent pad velocity
        # so MuJoCo friction can carry a pinched block.
        arm_q = np.clip(a[0:7], self.model.jnt_range[:7, 0], self.model.jnt_range[:7, 1])
        finger_command = float(a[7])
        closing_command = finger_command < 0.02
        gripper_q = 0.0 if closing_command else 0.04
        mujoco.mj_forward(self.model, self.data)

        # Measure the geometry of a new close transition before advancing the
        # physics.  Orientation alignment is required in both grasp modes.
        grasp_event = False
        grasp_yaw_error = 0.0
        grasp_aligned = False
        best, best_d = None, 0.08
        if (
            self.cfg.grasp_mode == "contact"
            and closing_command
            and self._grasped_name is None
        ):
            for n in CUBE_NAMES:
                d = float(np.linalg.norm(self.cube_pos(n) - self.gripper_pos()))
                if d < best_d:
                    best, best_d = n, d
            if best is not None:
                grasp_event = bool(float(last[7]) >= 0.02)
                grasp_yaw_error = abs(self.grasp_yaw_error(best))
                grasp_aligned = (
                    not self.cfg.require_grasp_alignment
                    or grasp_yaw_error <= self.cfg.grasp_alignment_tol
                )

        if self.cfg.grasp_mode == "kinematic":
            # Legacy behaviour: force finger opening and attach the nearest
            # aligned cube rigidly.  This is retained only for old experiments.
            self.data.qpos[0:7] = arm_q
            self.data.qpos[7:9] = gripper_q
            self.data.qvel[:9] = 0.0
            self.data.ctrl[:8] = np.concatenate([arm_q, [gripper_q]])
            mujoco.mj_forward(self.model, self.data)
            if closing_command:
                if self._grasped_name is None:
                    best, best_d = None, 0.08
                    for n in CUBE_NAMES:
                        d = float(
                            np.linalg.norm(self.cube_pos(n) - self.gripper_pos())
                        )
                        if d < best_d:
                            best, best_d = n, d
                    if best is not None:
                        grasp_event = bool(float(last[7]) >= 0.02)
                        grasp_yaw_error = abs(self.grasp_yaw_error(best))
                        grasp_aligned = (
                            not self.cfg.require_grasp_alignment
                            or grasp_yaw_error <= self.cfg.grasp_alignment_tol
                        )
                if self._grasped_name is None and best is not None and grasp_aligned:
                    self._grasped_name = best
                    sp = self.gripper_pos()
                    sm = self.data.site_xmat[self._gripper_site_id].reshape(3, 3)
                    cup_len = self.cfg.block_half[2] + 0.02
                    bp = sp - np.array([0.0, 0.0, cup_len])
                    yaw = self.block_yaw(best)
                    block_rot = np.array(
                        [
                            [math.cos(yaw), -math.sin(yaw), 0.0],
                            [math.sin(yaw), math.cos(yaw), 0.0],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float64,
                    )
                    quat = np.empty(4)
                    mujoco.mju_mat2Quat(quat, block_rot.ravel())
                    qadr = self._cube_qposadr[best]
                    self.data.qpos[qadr : qadr + 3] = bp
                    self.data.qpos[qadr + 3 : qadr + 7] = quat
                    self._grasp_rel_pos = sm.T @ (bp - sp)
                    self._grasp_rel_mat = sm.T @ block_rot
            else:
                self._grasped_name = None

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
        else:
            # Contact mode: keep arm/finger state continuous and let MuJoCo's
            # position servos, contacts, friction, and object dynamics resolve
            # the grasp.  Gravity/inertial arm bias is cancelled so arm motion
            # remains kinematic from the controller's point of view.
            self.data.ctrl[:7] = arm_q
            if gripper_q >= 0.02:
                # Ramp opening targets so contact force is unloaded gradually;
                # snapping directly to 0.04 can catch and tilt a placed block.
                release_target = min(
                    0.04,
                    float(self.data.ctrl[7]) + self.cfg.contact_release_step,
                )
                self.data.ctrl[7] = release_target
            else:
                self.data.ctrl[7] = 0.0

        self.last_action = a.copy()
        self._prev_cmd_vel = cmd_vel.copy()
        self._prev_cmd_acc = cmd_acc.copy()
        self._prev_joint_vel = joint_vel.copy()
        self._prev_joint_acc = joint_acc.copy()
        for _ in range(self.cfg.substeps):
            if self.cfg.grasp_mode == "contact":
                self.data.ctrl[:7] = arm_q
                if gripper_q >= 0.02:
                    self.data.ctrl[7] = min(
                        0.04,
                        float(self.data.ctrl[7]) + self.cfg.contact_release_step,
                    )
                else:
                    self.data.ctrl[7] = 0.0
                mujoco.mj_forward(self.model, self.data)
                self.data.qfrc_applied[:] = 0.0
                self.data.qfrc_applied[:7] = self.data.qfrc_bias[:7]
            mujoco.mj_step(self.model, self.data)

        if self.cfg.grasp_mode == "contact":
            candidates: list[tuple[float, str]] = []
            for name in CUBE_NAMES:
                left_force, right_force = self.pad_normal_forces(name)
                if left_force > 0.05 and right_force > 0.05:
                    self._contact_streak[name] += 1
                else:
                    self._contact_streak[name] = 0
                if self._contact_streak[name] < self.cfg.grasp_confirm_steps:
                    continue
                if (
                    self.cfg.require_grasp_alignment
                    and abs(self.grasp_yaw_error(name)) > self.cfg.grasp_alignment_tol
                ):
                    continue
                left_pad = self.data.geom_xpos[self._left_pad]
                right_pad = self.data.geom_xpos[self._right_pad]
                pad_mid = 0.5 * (left_pad + right_pad)
                center_error = float(np.linalg.norm(self.cube_pos(name) - pad_mid))
                if center_error <= 2.0 * self.cfg.block_half[2]:
                    candidates.append((center_error, name))

            if self._grasped_name is not None:
                keep = self._contact_streak.get(self._grasped_name, 0) > 0
                if not keep:
                    self._grasped_name = None
            if self._grasped_name is None and closing_command and candidates:
                self._grasped_name = min(candidates)[1]
        if self.stacked():
            self._stack_steps += 1
        else:
            # Contact solvers can break/re-form a resting contact for a single
            # physics step.  Decay the persistence counter instead of wiping
            # it, while a real fall still clears it within the 20-step window.
            self._stack_steps = max(0, self._stack_steps - 1)
        self.t += 1
        progress = self.progress()
        dt = float(self.model.opt.timestep) * int(self.cfg.substeps)
        dq = self.data.qpos[0:7] - prev_qpos
        joint_vel_norm = float(np.linalg.norm(dq) / max(dt, 1e-9))
        joint_acc_norm = float(np.linalg.norm(dq - self._prev_dq) / max(dt * dt, 1e-9))
        self._prev_dq = dq

        time_cost = -self.cfg.reward_time
        jerk_cost = (
            -self.cfg.reward_jerk * cmd_jerk_norm
            - self.cfg.reward_joint_jerk * joint_jerk_norm
        )
        motion_cost = (
            -self.cfg.reward_qvel * joint_vel_norm
            - self.cfg.reward_qacc * joint_acc_norm
        )
        # Potential-based task shaping.  With gamma below one this is a
        # discounted potential difference rather than an unnormalised bonus.
        progress_reward = self.cfg.reward_progress * (
            self.cfg.reward_progress_gamma * progress
            - self._last_progress
        )
        success_reward = self.cfg.success_bonus if self.success() else 0.0
        reward = (
            time_cost
            + jerk_cost
            + motion_cost
            + progress_reward
            + success_reward
        )
        self._last_progress = progress
        done = self.success() or self.t >= self.cfg.max_steps
        info = {
            "progress": progress,
            "jerk": cmd_jerk_norm,
            "action_first_diff": float(np.linalg.norm(a - last)),
            "command_vel_norm": cmd_vel_norm,
            "command_acc_norm": cmd_acc_norm,
            "command_jerk_norm": cmd_jerk_norm,
            "joint_command_vel_norm": joint_vel_norm,
            "joint_command_acc_norm": joint_acc_norm,
            "joint_command_jerk_norm": joint_jerk_norm,
            "qvel_norm": joint_vel_norm,
            "qacc_norm": joint_acc_norm,
            "success": self.success(),
            "grasped": self._grasped_name,
            "grasp_event": grasp_event,
            "grasp_yaw_error_rad": grasp_yaw_error,
            "grasp_aligned": grasp_aligned,
            "reward_time_component": float(time_cost),
            "reward_jerk_component": float(jerk_cost),
            "reward_motion_component": float(motion_cost),
            "reward_progress_component": float(progress_reward),
            "reward_success_component": float(success_reward),
        }
        self.last_info = info
        return self.observe(), reward, done, info


class FrankaStackVectorEnv:
    """A batch of ``FrankaStackEnv`` instances for chunk-level RL rollouts."""

    def __init__(self, n_envs: int = 24, config: StackConfig | None = None, seed: int = 0):
        self.cfg = config or StackConfig()
        self.n = n_envs
        self.seed = seed
        # Background randomisation mutates visual model fields, so each worker
        # needs its own MjModel when that option is active.  Physics-only runs
        # retain the cheaper shared-model path.
        if self.cfg.randomize_background:
            self.models = [load_stack_model() for _ in range(n_envs)]
        else:
            shared_model = load_stack_model()
            self.models = [shared_model for _ in range(n_envs)]
        # Keep ``model`` as a compatibility alias for callers that use it when
        # no per-worker visual state is required.
        self.model = self.models[0]
        self.envs = [
            FrankaStackEnv(self.cfg, seed=seed + i, model=self.models[i])
            for i in range(n_envs)
        ]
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

    def snapshot(self) -> dict[str, object]:
        """Capture all worker states and episode counters for GRPO groups."""
        return {
            "envs": [env.snapshot() for env in self.envs],
            "done": self.done.copy(),
            "t": self.t.copy(),
            "episodes": int(self.episodes),
            "episode_successes": int(self.episode_successes),
        }

    def restore(self, state: dict[str, object]) -> None:
        """Restore a snapshot created by :meth:`snapshot`."""
        saved_envs = state["envs"]
        if not isinstance(saved_envs, list) or len(saved_envs) != self.n:
            raise ValueError("invalid FrankaStackVectorEnv snapshot")
        for env, saved_env in zip(self.envs, saved_envs):
            env.restore(saved_env)
        self.done = np.asarray(state["done"], dtype=bool).copy()
        self.t = np.asarray(state["t"], dtype=np.int64).copy()
        self.episodes = int(state["episodes"])
        self.episode_successes = int(state["episode_successes"])

    def observe(self) -> np.ndarray:
        return np.stack([env.observe() for env in self.envs]).astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.float32)
        obs = np.empty(
            (
                self.n,
                obs_dim(
                    self.cfg.include_yaw,
                    self.cfg.include_block_state,
                ),
            ),
            dtype=np.float32,
        )
        reward = np.zeros(self.n, dtype=np.float32)
        jerk = np.zeros(self.n, dtype=np.float32)
        cmd_vel = np.zeros(self.n, dtype=np.float32)
        cmd_acc = np.zeros(self.n, dtype=np.float32)
        joint_cmd_vel = np.zeros(self.n, dtype=np.float32)
        joint_cmd_acc = np.zeros(self.n, dtype=np.float32)
        joint_cmd_jerk = np.zeros(self.n, dtype=np.float32)
        qvel = np.zeros(self.n, dtype=np.float32)
        qacc = np.zeros(self.n, dtype=np.float32)
        progress = np.zeros(self.n, dtype=np.float32)
        time_reward = np.zeros(self.n, dtype=np.float32)
        jerk_reward = np.zeros(self.n, dtype=np.float32)
        motion_reward = np.zeros(self.n, dtype=np.float32)
        progress_reward = np.zeros(self.n, dtype=np.float32)
        success_reward = np.zeros(self.n, dtype=np.float32)
        success = np.zeros(self.n, dtype=np.float32)
        for i, env in enumerate(self.envs):
            if self.done[i]:
                obs[i] = env.observe()
                progress[i] = env.progress()
                continue
            next_obs, rew, done, info = env.step(actions[i])
            obs[i] = next_obs
            reward[i] = rew
            jerk[i] = info["jerk"]
            cmd_vel[i] = info["command_vel_norm"]
            cmd_acc[i] = info["command_acc_norm"]
            joint_cmd_vel[i] = info["joint_command_vel_norm"]
            joint_cmd_acc[i] = info["joint_command_acc_norm"]
            joint_cmd_jerk[i] = info["joint_command_jerk_norm"]
            qvel[i] = info["qvel_norm"]
            qacc[i] = info["qacc_norm"]
            progress[i] = info["progress"]
            time_reward[i] = info["reward_time_component"]
            jerk_reward[i] = info["reward_jerk_component"]
            motion_reward[i] = info["reward_motion_component"]
            progress_reward[i] = info["reward_progress_component"]
            success_reward[i] = info["reward_success_component"]
            success[i] = float(info["success"])
            self.t[i] += 1
            if done:
                self.done[i] = True
                self.episodes += 1
                self.episode_successes += int(info["success"])
        return (
            obs,
            reward,
            self.done.copy(),
            {
                "jerk": jerk,
                "command_vel_norm": cmd_vel,
                "command_acc_norm": cmd_acc,
                "joint_command_vel_norm": joint_cmd_vel,
                "joint_command_acc_norm": joint_cmd_acc,
                "joint_command_jerk_norm": joint_cmd_jerk,
                "qvel_norm": qvel,
                "qacc_norm": qacc,
                "progress": progress,
                "success": success,
                "reward_time_component": time_reward,
                "reward_jerk_component": jerk_reward,
                "reward_motion_component": motion_reward,
                "reward_progress_component": progress_reward,
                "reward_success_component": success_reward,
            },
        )
