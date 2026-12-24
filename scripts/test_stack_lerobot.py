#!/usr/bin/env python3
"""CPU smoke tests for wrist-camera stacking data and ACT-RL modules."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from src.franka_stack_demos import HOME_Q, StackIK, generate_stack_demos
from src.franka_stack_env import (
    CUBE_NAMES,
    OBSERVABLE_ENV_STATE_DIM,
    THIRD_PERSON_CAMERA_NAME,
    XML,
    FrankaStackEnv,
    StackConfig,
    WRIST_CAMERA_NAME,
    ThirdPersonCameraRenderer,
    WristCameraRenderer,
    env_state_dim,
    load_stack_model,
    obs_dim,
)
from src.lerobot_stack_act import (
    CHUNK,
    DaggerSamples,
    IMAGE_KEY,
    PROGRESS_KEY,
    THIRD_PERSON_IMAGE_KEY,
    LeRobotWristChunkActor,
    StackDatasetArrays,
    StackProgressHead,
    WristProgressHead,
    _make_bc_batch,
    _make_dagger_batch,
    _optimise_bc_batch,
    build_stack_act_config,
    load_stack_dataset,
    make_reference_mean,
    raw_obs_to_policy_batch,
    train_bc,
    train_progress_head,
)
from src.stack_recap_grpo import StackRecapGRPOTrainer
from src.stack_referee import (
    RefereePrediction,
    SequentialRefereeGate,
    VisualReferee,
    progress_to_stage,
    third_person_stack_geometry,
)
from src.stack_chunk_controller import (
    ChunkExecutionConfig,
    ChunkedActionController,
    cross_chunk_acceleration_loss,
)
from src.stack_contact_referee import (
    ContactLiftGate,
    ContactPrediction,
    WrenchContactReferee,
    build_wrench_windows,
)
from src.stack_recovery import ScriptedRecoveryPlanner
from src.stack_rl import FrankaStackWristVectorEnv, chunk_smoothness_loss
from src.stack_image_augment import ImageAugmentConfig, augment_wrist_images
from scripts.view_franka_stack_lerobot_rl import (
    dual_camera_overlay_rects,
    resize_square_rgb,
    sync_viewer,
    wrist_overlay_rect,
)


def test_wrist_camera_is_deterministic() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = load_stack_model()
    assert WRIST_CAMERA_NAME is not None
    obs, actions, progress = [], [], []
    grasp_errors: list[float] = []
    grasp_modes: set[str] = set()
    previous_gripper = 0.04

    def record_step(env, action) -> None:
        nonlocal previous_gripper
        if float(action[7]) < 0.02 and previous_gripper >= 0.02:
            name = CUBE_NAMES[len(grasp_errors)]
            grasp_errors.append(abs(env.grasp_yaw_error(name)))
        previous_gripper = float(action[7])

    def capture(env, observation, action, value, episode, step):
        grasp_modes.add(env.cfg.grasp_mode)
        obs.append(observation.copy())
        actions.append(action.copy())
        progress.append(float(value))

    generate_stack_demos(
        n_episodes=1,
        seed=0,
        config=StackConfig(randomize=True, randomize_yaw=True, include_yaw=True),
        frame_callback=capture,
        step_callback=record_step,
    )
    assert len(obs) > 180
    assert grasp_modes == {"contact"}
    assert len(grasp_errors) == 3
    assert max(grasp_errors) < np.deg2rad(10.0)
    assert np.stack(obs).shape[1] == 27
    assert np.stack(actions).shape[1:] == (8,)
    assert {0.0, 0.3, 0.6, 1.0}.issubset(set(round(p, 1) for p in progress))
    joint_steps = np.linalg.norm(np.diff(np.stack(actions)[:, :7], axis=0), axis=1)
    assert float(joint_steps.max()) < 0.3, "demo has an IK branch jump"

    frames = []
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(2):
        renderer = WristCameraRenderer(model, 64)
        frames.append(renderer.render(data))
        renderer.close()
    assert frames[0].shape == (64, 64, 3)
    assert np.array_equal(frames[0], frames[1])
    assert float(frames[0].std()) > 5.0

    env = FrankaStackEnv(
        StackConfig(randomize=True, randomize_yaw=True, include_yaw=True),
        seed=7,
        model=model,
    )
    env.reset(seed=7)
    assert any(abs(env.block_yaw(name)) > 1e-4 for name in ("green_box", "red_box", "blue_box"))
    snapshot = env.snapshot()
    action = np.zeros(8, dtype=np.float32)
    action[7] = 0.04
    obs_a, reward_a, done_a, _ = env.step(action)
    env.restore(snapshot)
    obs_b, reward_b, done_b, _ = env.step(action)
    assert np.allclose(obs_a, obs_b)
    assert reward_a == reward_b and done_a == done_b
    return frames[0], np.stack(obs), np.stack(actions)


def test_grasp_alignment_is_enforced() -> None:
    model = load_stack_model()
    cfg = StackConfig(
        randomize=True,
        randomize_yaw=True,
        include_yaw=True,
        require_grasp_alignment=True,
        grasp_alignment_tol=np.deg2rad(10.0),
        grasp_mode="kinematic",
    )
    env = FrankaStackEnv(cfg, seed=7, model=model)
    env.reset(seed=7)

    def square_distance_to_zero(yaw: float) -> float:
        return abs((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)

    name = max(CUBE_NAMES, key=lambda item: square_distance_to_zero(env.block_yaw(item)))
    assert square_distance_to_zero(env.block_yaw(name)) > cfg.grasp_alignment_tol
    cube = env.cube_pos(name)
    grasp_site_z = 2.0 * cfg.block_half[2] + 0.02
    ik = StackIK(env)
    q_above = ik.solve_down(np.array([cube[0], cube[1], 0.30]), HOME_Q, yaw=0.0)
    q_misaligned = ik.solve_down(
        np.array([cube[0], cube[1], grasp_site_z]),
        q_above,
        yaw=0.0,
    )
    env.last_action = np.concatenate([q_misaligned, [0.04]]).astype(np.float32)
    _, _, _, rejected = env.step(
        np.concatenate([q_misaligned, [0.0]]).astype(np.float32)
    )
    assert not env.grasped(name)
    assert rejected["grasp_event"] and not rejected["grasp_aligned"]
    assert rejected["grasp_yaw_error_rad"] > cfg.grasp_alignment_tol

    aligned_yaw = float(
        (env.block_yaw(name) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    )
    q_aligned = ik.solve_down(
        np.array([cube[0], cube[1], grasp_site_z]),
        q_above,
        yaw=aligned_yaw,
    )
    env.reset(seed=7)
    env.last_action = np.concatenate([q_aligned, [0.04]]).astype(np.float32)
    _, _, _, accepted = env.step(
        np.concatenate([q_aligned, [0.0]]).astype(np.float32)
    )
    assert env.grasped(name)
    assert accepted["grasp_event"] and accepted["grasp_aligned"]
    assert accepted["grasp_yaw_error_rad"] <= cfg.grasp_alignment_tol


def test_lerobot_roundtrip(image: np.ndarray, obs: np.ndarray, actions: np.ndarray) -> Path:
    parent = Path(tempfile.mkdtemp(prefix="actrl_stack_test_"))
    root = parent / "dataset"
    features = {
        OBS_STATE: {"dtype": "float32", "shape": (8,), "names": None},
        OBS_ENV_STATE: {"dtype": "float32", "shape": (19,), "names": None},
        IMAGE_KEY: {
            "dtype": "video",
            "shape": (64, 64, 3),
            "names": ["height", "width", "channels"],
        },
        PROGRESS_KEY: {"dtype": "float32", "shape": (1,), "names": None},
        "action": {"dtype": "float32", "shape": (8,), "names": None},
    }
    ds = LeRobotDataset.create(
        repo_id="local/actrl_unit_test",
        fps=40,
        features=features,
        root=root,
        robot_type="franka",
        use_videos=True,
    )
    for i in range(8):
        ds.add_frame(
            {
                OBS_STATE: torch.from_numpy(obs[i % len(obs), :8]).float(),
                OBS_ENV_STATE: torch.from_numpy(obs[i % len(obs), 8:27]).float(),
                IMAGE_KEY: image,
                PROGRESS_KEY: torch.tensor([i / 7.0], dtype=torch.float32),
                "action": torch.from_numpy(actions[i % len(actions)]).float(),
                "task": "unit test stacking",
            }
        )
    ds.save_episode()
    ds.finalize()

    loaded = LeRobotDataset(repo_id="local/actrl_unit_test", root=root)
    assert len(loaded) == 8
    item = loaded[0]
    assert tuple(item[IMAGE_KEY].shape) == (3, 64, 64)
    assert item[IMAGE_KEY].min() >= 0.0 and item[IMAGE_KEY].max() <= 1.0
    arrays = load_stack_dataset(root, "local/actrl_unit_test", image_size=64)
    assert arrays.frame_count == 8
    assert arrays.sample_count == 8
    assert arrays.images.dtype == torch.uint8
    return root


def test_runtime_camera_injection() -> None:
    source = Path(XML).parent
    temp = Path(tempfile.mkdtemp(prefix="actrl_camera_test_"))
    for name in ("franka_stack.xml", "mjx_scene.xml", "mjx_panda.xml"):
        text = (source / name).read_text()
        if name == "mjx_panda.xml":
            text = re.sub(r'\s*<camera name="wrist"[^>]*/>', "", text)
        (temp / name).write_text(text)
    (temp / "assets").symlink_to((source / "assets").resolve(), target_is_directory=True)

    model = load_stack_model(str(temp / "franka_stack.xml"))
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA_NAME)
    assert camera_id >= 0
    third_camera_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        THIRD_PERSON_CAMERA_NAME,
    )
    assert third_camera_id >= 0
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = WristCameraRenderer(model, 64)
    frame = renderer.render(data)
    renderer.close()
    assert frame.shape == (64, 64, 3)
    third_renderer = ThirdPersonCameraRenderer(model, 64)
    third_frame = third_renderer.render(data)
    third_renderer.close()
    assert third_frame.shape == (64, 64, 3)
    assert float(third_frame.std()) > 5.0


def test_observable_environment_state() -> None:
    assert OBSERVABLE_ENV_STATE_DIM == 7
    assert env_state_dim(include_yaw=True, include_block_state=False) == 7
    assert obs_dim(include_yaw=True, include_block_state=False) == 15
    env = FrankaStackEnv(
        StackConfig(
            randomize=True,
            randomize_yaw=True,
            include_block_state=False,
            include_yaw=True,
            grasp_mode="contact",
        ),
        seed=31,
    )
    observation = env.reset(seed=31)
    assert observation.shape == (15,)
    env_state = observation[8:]
    assert env_state.shape == (7,)
    assert np.allclose(env_state[:3], env.gripper_pos())
    assert np.allclose(env_state[3:6], [*env.cfg.stack_xy, 0.06])
    assert env_state[6] == 0.0
    for geom_name in ("left_finger_pad", "right_finger_pad"):
        geom_id = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_name,
        )
        assert np.allclose(
            env.model.geom_friction[geom_id],
            env.cfg.finger_friction,
        )
        assert int(env.model.geom_condim[geom_id]) == env.cfg.contact_condim
    for geom_name in CUBE_NAMES:
        geom_id = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_name,
        )
        assert np.allclose(
            env.model.geom_friction[geom_id],
            env.cfg.block_friction,
        )
        assert int(env.model.geom_condim[geom_id]) == env.cfg.contact_condim
    action = np.zeros(8, dtype=np.float32)
    action[7] = 0.04
    _, reward, _, info = env.step(action)
    component_keys = (
        "reward_time_component",
        "reward_jerk_component",
        "reward_motion_component",
        "reward_progress_component",
        "reward_success_component",
    )
    assert all(key in info for key in component_keys)
    assert np.isclose(
        reward,
        sum(float(info[key]) for key in component_keys),
    )


def test_manual_block_pose_ui_validation() -> None:
    env = FrankaStackEnv(
        StackConfig(
            randomize=False,
            randomize_yaw=False,
            include_yaw=True,
            include_block_state=False,
        ),
        seed=0,
    )
    poses = {
        "green_box": (0.36, 0.13, 0.0),
        "red_box": (0.36, 0.01, np.pi / 4.0),
        "blue_box": (0.48, 0.13, -np.pi / 6.0),
    }
    observation = env.reset_with_block_poses(poses, seed=17)
    assert observation.shape == (15,)
    for name, (x, y, yaw) in poses.items():
        assert np.linalg.norm(env.cube_pos(name)[:2] - [x, y]) < 0.01
        assert abs(env.cube_pos(name)[2] - env.cfg.block_half[2]) < 0.005
        error = (env.block_yaw(name) - yaw + np.pi / 4.0) % (
            np.pi / 2.0
        ) - np.pi / 4.0
        assert abs(error) < np.deg2rad(3.0)

    from scripts.view_franka_stack_manual_ui import parse_manual_poses

    payload = {
        "blocks": {
            "green_box": {"x": 0.36, "y": 0.13, "yaw": 0.0},
            "red_box": {"x": 0.36, "y": 0.01, "yaw": 45.0},
            "blue_box": {"x": 0.48, "y": 0.13, "yaw": -30.0},
        }
    }
    parsed = parse_manual_poses(payload)
    assert abs(parsed["red_box"][2] - np.deg2rad(45.0)) < 1e-9
    payload["blocks"]["blue_box"].update({"x": 0.36, "y": 0.02})
    try:
        parse_manual_poses(payload)
    except ValueError as exc:
        assert "apart" in str(exc)
    else:
        raise AssertionError("overlapping manual poses must be rejected")


def test_broad_random_block_distribution() -> None:
    cfg = StackConfig(
        randomize=True,
        randomize_positions=True,
        position_x_range=(0.34, 0.62),
        position_y_range=(-0.07, 0.20),
        min_block_separation=0.095,
        min_stack_clearance=0.090,
        randomize_yaw=True,
        include_yaw=True,
        include_block_state=False,
    )
    env = FrankaStackEnv(cfg, seed=0)
    permutations: set[tuple[str, ...]] = set()
    for seed in range(60):
        env.reset(seed=seed)
        positions = {
            name: env.cube_pos(name)[:2].copy() for name in CUBE_NAMES
        }
        for name, position in positions.items():
            assert 0.335 <= position[0] <= 0.625, (seed, name, position)
            assert -0.075 <= position[1] <= 0.205, (seed, name, position)
            assert (
                np.linalg.norm(
                    position - np.asarray(cfg.stack_xy)
                )
                >= cfg.min_stack_clearance - 0.005
            )
        names = list(CUBE_NAMES)
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                assert (
                    np.linalg.norm(
                        positions[first] - positions[second]
                    )
                    >= cfg.min_block_separation - 0.005
                )
        spatial_order = tuple(
            sorted(
                names,
                key=lambda name: (
                    float(positions[name][0]),
                    float(positions[name][1]),
                ),
            )
        )
        permutations.add(spatial_order)
    assert len(permutations) == 6


def test_dual_view_progress_head_and_act(
    image: np.ndarray,
    obs: np.ndarray,
    actions: np.ndarray,
) -> Path:
    parent = Path(tempfile.mkdtemp(prefix="actrl_dualview_unit_test_"))
    root = parent / "dataset"
    features = {
        OBS_STATE: {"dtype": "float32", "shape": (8,), "names": None},
        OBS_ENV_STATE: {"dtype": "float32", "shape": (7,), "names": None},
        IMAGE_KEY: {
            "dtype": "video",
            "shape": (64, 64, 3),
            "names": ["height", "width", "channels"],
        },
        THIRD_PERSON_IMAGE_KEY: {
            "dtype": "video",
            "shape": (64, 64, 3),
            "names": ["height", "width", "channels"],
        },
        PROGRESS_KEY: {"dtype": "float32", "shape": (1,), "names": None},
        "action": {"dtype": "float32", "shape": (8,), "names": None},
    }
    dataset = LeRobotDataset.create(
        repo_id="local/actrl_dualview_unit_test",
        fps=40,
        features=features,
        root=root,
        robot_type="franka",
        use_videos=True,
    )
    third_image = np.roll(image, shift=17, axis=1)
    env_state = np.array([0.30, 0.10, 0.24, 0.54, 0.02, 0.06, 0.0])
    progress_values = [0.0, 0.0, 0.3, 0.3, 0.6, 0.6, 1.0, 1.0]
    for i in range(8):
        dataset.add_frame(
            {
                OBS_STATE: torch.from_numpy(obs[i, :8]).float(),
                OBS_ENV_STATE: torch.from_numpy(env_state).float(),
                IMAGE_KEY: image,
                THIRD_PERSON_IMAGE_KEY: third_image,
                PROGRESS_KEY: torch.tensor(
                    [progress_values[i]],
                    dtype=torch.float32,
                ),
                "action": torch.from_numpy(actions[i]).float(),
                "task": "dual-view unit test stacking",
            }
        )
    dataset.save_episode()
    dataset.finalize()

    arrays = load_stack_dataset(
        root,
        "local/actrl_dualview_unit_test",
        image_size=64,
    )
    assert arrays.env_states.shape == (8, 7)
    assert arrays.third_person_images is not None
    assert arrays.third_person_images.shape == arrays.images.shape

    head, history = train_progress_head(
        arrays,
        use_env_state=False,
        device="cpu",
        epochs=1,
        batch_size=4,
        image_augment=ImageAugmentConfig().scaled(0.25),
    )
    assert len(history) == 1 and np.isfinite(history[0])
    sample_ids = torch.arange(2)
    bc_batch = _make_bc_batch(
        arrays,
        sample_ids,
        "cpu",
        condition_on_progress=True,
        progress_head=head,
        use_predicted_progress=True,
    )
    starts = arrays.chunk_indices[sample_ids, 0]
    head_raw = {
        OBS_STATE: arrays.states[starts],
        IMAGE_KEY: arrays.images[starts],
        THIRD_PERSON_IMAGE_KEY: arrays.third_person_images[starts],
    }
    with torch.no_grad():
        predicted = head(head_raw).reshape(2, 1)
    assert bc_batch[OBS_ENV_STATE].shape == (2, 7 + 5)
    assert torch.allclose(bc_batch[OBS_ENV_STATE][:, 7:8], predicted)
    assert not torch.allclose(
        bc_batch[OBS_ENV_STATE][:, 7:8],
        arrays.progress[starts],
    )

    config = build_stack_act_config(
        "cpu",
        image_size=64,
        use_env_state=True,
        env_state_dim=7,
        condition_on_progress=True,
        use_third_person=True,
        use_vae=False,
    )
    policy = ACTPolicy(config)
    policy.eval()
    with torch.no_grad():
        actions_hat, _ = policy.model(bc_batch)
    assert actions_hat.shape == (2, config.chunk_size, 8)
    assert len(bc_batch["observation.images"]) == 2

    progress_head = StackProgressHead(
        use_env_state=False,
        env_state_dim=7,
        use_third_person=True,
    )
    progress = progress_head(head_raw)
    assert progress.shape == (2, 1)
    assert bool(((progress >= 0.0) & (progress <= 1.0)).all())
    return root


def test_act_rl_actor_smoke() -> None:
    constant = torch.ones(2, 8, 8)
    assert float(chunk_smoothness_loss(constant)) == 0.0
    accelerating = constant.clone()
    accelerating[:, :, :7] = torch.arange(8).view(1, 8, 1) ** 2
    assert float(chunk_smoothness_loss(accelerating)) > 0.0
    progress_raw = {
        OBS_STATE: torch.zeros(1, 8),
        OBS_ENV_STATE: torch.zeros(1, 19),
        IMAGE_KEY: torch.rand(1, 3, 64, 64),
        PROGRESS_KEY: torch.tensor([[0.6]]),
    }
    progress_batch = raw_obs_to_policy_batch(
        progress_raw,
        device="cpu",
        condition_on_progress=True,
    )
    assert progress_batch[OBS_ENV_STATE].shape == (1, 24)
    assert torch.allclose(
        progress_batch[OBS_ENV_STATE][0, -5:],
        torch.tensor([0.6, 0.0, 0.0, 1.0, 0.0]),
    )
    env = FrankaStackEnv(
        StackConfig(
            randomize=True,
            randomize_yaw=True,
            include_yaw=True,
            grasp_mode="contact",
        ),
        seed=23,
    )
    env.reset(seed=23)
    planner = ScriptedRecoveryPlanner(env, chunk_size=8)
    recovery = planner.action_chunk()
    assert recovery.shape == (8, 8)
    assert np.isfinite(recovery).all()
    assert float(np.max(np.abs(np.diff(recovery[:, :7], axis=0)))) <= 0.0351
    assert np.all(
        (np.abs(recovery[:, 7]) < 1e-6)
        | (np.abs(recovery[:, 7] - 0.04) < 1e-6)
    )

    policy = ACTPolicy(build_stack_act_config("cpu", image_size=64, use_vae=False))
    policy.eval()
    prefix_projector = torch.nn.Linear(
        8,
        int(policy.model.config.dim_model),
    )
    reference = make_reference_mean(
        policy,
        "cpu",
        prefix_projector=prefix_projector,
    )
    actor = LeRobotWristChunkActor(
        policy,
        device="cpu",
        ref_mean_fn=reference,
        joint_max_deviation=0.006,
        gripper_max_deviation=0.08,
    )
    actor.model.prefix_proj.load_state_dict(prefix_projector.state_dict())
    raw_obs = {
        OBS_STATE: torch.zeros(2, 8),
        OBS_ENV_STATE: torch.zeros(2, 19),
        IMAGE_KEY: torch.rand(2, 3, 64, 64),
    }
    batch = raw_obs_to_policy_batch(raw_obs, device="cpu")
    with torch.no_grad():
        expected = reference(batch)
        actual = actor.mean(batch)
    assert actual.shape == (2, CHUNK, 8)
    assert torch.allclose(actual, expected, atol=1e-6)
    with torch.no_grad():
        prefixed = actor.mean(
            batch,
            prefix=expected[:, :4],
            prefix_len=4,
        )
    assert prefixed.shape == (2, CHUNK, 8)
    assert torch.isfinite(prefixed).all()
    assert float(actor.trust_region_loss(actual, expected)) < 1e-6
    base_std = actor._std().detach().view(1, 1, 8)
    closed_std = actor._std_for_batch(
        {OBS_STATE: torch.zeros(2, 8)},
        torch.zeros(2, CHUNK, 8),
    )
    open_state = torch.zeros(2, 8)
    open_state[:, 7] = 0.04
    open_std = actor._std_for_batch(
        {OBS_STATE: open_state},
        torch.zeros(2, CHUNK, 8),
    )
    assert float(closed_std.detach()[0, 0, 0]) < float(base_std[0, 0, 0])
    assert float(closed_std.detach()[0, 0, 7]) < float(
        open_std.detach()[0, 0, 7]
    )

    target = torch.zeros(2, 6, 8)
    loss = torch.nn.functional.mse_loss(actor.mean(batch)[:, :6], target)
    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    samples, logp = actor.sample(batch, 6)
    assert samples.shape == (2, 6, 8)
    assert logp.shape == (2,) and torch.isfinite(logp).all()


def test_viewer_overlay_layout() -> None:
    viewport = SimpleNamespace(width=1200, height=900)
    rect = wrist_overlay_rect(viewport, 320)
    assert (rect.left, rect.bottom, rect.width, rect.height) == (864, 16, 320, 320)
    wrist_rect, third_rect = dual_camera_overlay_rects(viewport, 320)
    assert (wrist_rect.left, wrist_rect.bottom, wrist_rect.width) == (532, 16, 320)
    assert (third_rect.left, third_rect.bottom, third_rect.width) == (864, 16, 320)
    sample = np.zeros((320, 320, 3), dtype=np.uint8)
    assert resize_square_rgb(sample, 192).shape == (192, 192, 3)

    class FakeViewer:
        def __init__(self):
            self.viewport = viewport
            self.images = None
            self.texts = None

        def set_images(self, value):
            self.images = value

        def set_texts(self, value):
            self.texts = value

        def sync(self):
            pass

    renderer = SimpleNamespace(render=lambda _data: sample)
    third_renderer = SimpleNamespace(render=lambda _data: sample + 1)
    env = SimpleNamespace(
        progress=lambda: 0.3,
        _grasped_name="red_box",
        data=None,
    )
    viewer = FakeViewer()
    sync_viewer(
        viewer,
        env,
        policy="act",
        episode=1,
        episodes=3,
        steps=42,
        predicted_progress=0.31,
        wrist_renderer=renderer,
        third_person_renderer=third_renderer,
        success=False,
    )
    assert isinstance(viewer.images, list)
    assert len(viewer.images) == 2
    assert viewer.images[0][0].left == 532
    assert viewer.images[1][0].left == 864
    assert viewer.images[0][1].shape == (320, 320, 3)
    assert viewer.images[1][1].shape == (320, 320, 3)
    grid_positions = [item[1] for item in viewer.texts]
    assert len(grid_positions) == len(set(grid_positions)) == 3
    assert set(grid_positions) == {
        mujoco.mjtGridPos.mjGRID_TOPLEFT,
        mujoco.mjtGridPos.mjGRID_TOPRIGHT,
        mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
    }


def test_background_and_image_augmentation() -> None:
    palette = (
        (0.15, 0.25, 0.45, 1.0),
        (0.45, 0.35, 0.20, 1.0),
        (0.20, 0.42, 0.30, 1.0),
        (0.38, 0.22, 0.38, 1.0),
    )
    env = FrankaStackEnv(
        StackConfig(
            randomize=True,
            randomize_yaw=True,
            include_yaw=True,
            grasp_mode="contact",
            randomize_background=True,
            background_colors=palette,
        ),
        seed=0,
    )
    env.reset(seed=0)
    first_color = env.model.geom_rgba[env._floor_id].copy()
    seen = {tuple(np.round(first_color, 6).tolist())}
    for seed in range(1, 12):
        env.reset(seed=seed)
        seen.add(
            tuple(
                np.round(env.model.geom_rgba[env._floor_id], 6).tolist()
            )
        )
    assert len(seen) >= 2
    snapshot = env.snapshot()
    saved_color = env.model.geom_rgba[env._floor_id].copy()
    env.reset(seed=999)
    env.restore(snapshot)
    assert np.allclose(env.model.geom_rgba[env._floor_id], saved_color)

    torch.manual_seed(7)
    images = torch.rand(4, 3, 64, 64)
    config = ImageAugmentConfig().scaled(1.0)
    augmented = augment_wrist_images(images, config)
    assert augmented.shape == images.shape
    assert torch.isfinite(augmented).all()
    assert float(augmented.min()) >= 0.0 and float(augmented.max()) <= 1.0
    assert not torch.allclose(augmented, images, atol=1e-4)
    assert float((augmented - images).abs().mean()) < 0.35
    assert augment_wrist_images(images, None) is images

    vector = FrankaStackWristVectorEnv(
        n_envs=3,
        config=StackConfig(
            randomize=True,
            randomize_yaw=True,
            include_yaw=True,
            grasp_mode="contact",
            randomize_background=True,
            background_colors=palette,
        ),
        seed=17,
        image_size=32,
        use_third_person=True,
    )
    try:
        vector_colors = {
            tuple(
                np.round(
                    env.model.geom_rgba[env._floor_id],
                    6,
                ).tolist()
            )
            for env in vector.envs
        }
        assert len(vector_colors) >= 2
        rendered = vector.observe_batch()[IMAGE_KEY]
        assert rendered.shape == (3, 3, 32, 32)
        assert rendered.dtype == np.uint8
        rendered_third = vector.observe_batch()[THIRD_PERSON_IMAGE_KEY]
        assert rendered_third.shape == (3, 3, 32, 32)
        assert rendered_third.dtype == np.uint8
    finally:
        vector.close()


def test_advantage_conditioning_and_recap_grpo(dataset_root: Path) -> None:
    policy = ACTPolicy(build_stack_act_config("cpu", image_size=64, use_vae=False))
    policy.eval()
    prefix_projector = torch.nn.Linear(
        8,
        int(policy.model.config.dim_model),
    )
    reference = make_reference_mean(
        policy,
        "cpu",
        prefix_projector=prefix_projector,
    )
    actor = LeRobotWristChunkActor(
        policy,
        device="cpu",
        ref_mean_fn=reference,
        joint_max_deviation=0.006,
        gripper_max_deviation=0.08,
        num_advantage_classes=3,
    ).eval()
    actor.model.prefix_proj.load_state_dict(prefix_projector.state_dict())
    raw_obs = {
        OBS_STATE: torch.zeros(2, 8),
        OBS_ENV_STATE: torch.zeros(2, 19),
        IMAGE_KEY: torch.rand(2, 3, 64, 64),
    }
    batch = raw_obs_to_policy_batch(raw_obs, device="cpu")
    with torch.no_grad():
        neutral = actor.mean(batch, advantage_class=actor.neutral_advantage_class)
        positive_initial = actor.mean(
            batch,
            advantage_class=actor.positive_advantage_class,
        )
    assert torch.allclose(neutral, positive_initial, atol=1e-7)
    with torch.no_grad():
        actor.advantage_embedding.weight[actor.positive_advantage_class].fill_(0.05)
    positive = actor.mean(batch, advantage_class=actor.positive_advantage_class)
    assert not torch.allclose(neutral, positive)
    loss = actor.mean(
        batch,
        advantage_class=torch.tensor([2, 2]),
    ).sum()
    loss.backward()
    assert actor.advantage_embedding.weight.grad is not None
    assert torch.isfinite(actor.advantage_embedding.weight.grad).all()

    data = load_stack_dataset(dataset_root, "local/actrl_unit_test", image_size=64)
    env = FrankaStackWristVectorEnv(
        n_envs=2,
        config=StackConfig(randomize=True, randomize_yaw=True, include_yaw=True),
        seed=19,
        image_size=64,
    )
    trainer = StackRecapGRPOTrainer(
        actor=actor,
        env=env,
        ref_mean_fn=reference,
        device="cpu",
        chunk_steps=6,
        horizon=1,
        actor_lr=1e-6,
        value_lr=1e-3,
        behavior_loss_weight=0.2,
        smoothness_loss_weight=1.0,
        boundary_smoothness_weight=2.0,
        boundary_prefix_steps=4,
        replay_capacity=64,
        progress_head=WristProgressHead(
            use_env_state=True,
            env_state_dim=19,
        ),
        use_predicted_progress=True,
        image_augment=ImageAugmentConfig().scaled(0.25),
        seed=0,
    )
    try:
        demo_count = trainer.add_demonstrations(data, limit=4)
        assert demo_count > 0
        stats = trainer.train_step(
            value_epochs=1,
            value_batch_size=4,
            recap_epochs=1,
            recap_batch_size=4,
            grpo_epochs=1,
            group_size=2,
            group_rollout_chunks=1,
        )
    finally:
        env.close()
    required = {
        "mean_reward",
        "value_loss",
        "recap_action_loss",
        "grpo_policy_loss",
        "grpo_clipped_fraction",
        "recap_smoothness_loss",
        "recap_boundary_smoothness_loss",
        "grpo_smoothness_loss",
        "grpo_boundary_smoothness_loss",
        "grpo_group_reward_std",
        "grpo_group_success_rate",
        "grpo_group_progress_reward_std",
        "grpo_group_cost_reward_std",
        "grpo_group_task_signal_ratio",
        "grpo_task_active_group_fraction",
        "grpo_active_task_signal_ratio",
    }
    assert required.issubset(stats)
    assert all(torch.isfinite(torch.tensor(value)) for value in stats.values())
    assert len(trainer.replay) >= demo_count
    try:
        trainer.collect_groups(group_size=2, rollout_chunks=2)
    except NotImplementedError as exc:
        assert "one action chunk" in str(exc)
    else:
        raise AssertionError("multi-chunk GRPO must fail explicitly")

    episode_env = FrankaStackWristVectorEnv(
        n_envs=2,
        config=StackConfig(
            randomize=True,
            randomize_yaw=True,
            include_yaw=True,
            max_steps=24,
        ),
        seed=29,
        image_size=64,
    )
    episode_trainer = StackRecapGRPOTrainer(
        actor=actor,
        env=episode_env,
        ref_mean_fn=reference,
        device="cpu",
        chunk_steps=6,
        horizon=1,
        replay_capacity=64,
        progress_head=WristProgressHead(
            use_env_state=True,
            env_state_dim=19,
        ),
        use_predicted_progress=True,
        image_augment=ImageAugmentConfig().scaled(0.25),
        full_episode_groups=True,
        seed=0,
    )
    try:
        full_groups = episode_trainer.collect_episode_groups(group_size=2)
        assert full_groups["actions"].ndim == 3
        assert full_groups["row_advantages"].shape[0] == full_groups["actions"].shape[0]
        full_stats = episode_trainer.grpo_update(
            full_groups,
            group_size=2,
            epochs=1,
            batch_size=8,
        )
        assert "grpo_full_episode_chunks" not in full_stats
        assert all(torch.isfinite(torch.tensor(value)) for value in full_stats.values())
    finally:
        episode_env.close()


def test_chunk_controller_and_boundary_loss() -> None:
    assert CHUNK == 16
    config = ChunkExecutionConfig(
        chunk_size=16,
        exec_horizon=8,
        overlap_steps=4,
        joint_smoothing_alpha=1.0,
    )
    controller = ChunkedActionController(
        config,
        initial_action=np.arange(8, dtype=np.float32),
    )
    first = np.repeat(
        np.arange(16, dtype=np.float32)[:, None],
        8,
        axis=1,
    )
    controller.commit_prediction(first)
    for _ in range(8):
        controller.pop_action()
    prefix, prefix_len = controller.prefix_for_prediction(
        use_prefix_conditioning=True,
    )
    assert prefix_len == 4
    assert prefix is not None
    assert np.allclose(prefix[:, 0], np.arange(8, 12))

    second = np.full((16, 8), 20.0, dtype=np.float32)
    controller.commit_prediction(second)
    emitted = np.stack([controller.pop_action() for _ in range(8)])
    assert np.allclose(emitted[:4, 0], np.arange(8, 12))
    assert np.allclose(emitted[4:, 0], [14.0, 16.5, 18.5, 20.0])

    smooth_config = ChunkExecutionConfig(
        chunk_size=16,
        exec_horizon=8,
        overlap_steps=4,
        joint_smoothing_alpha=0.5,
    )
    smooth = ChunkedActionController(
        smooth_config,
        initial_action=np.zeros(8, dtype=np.float32),
    )
    smooth.commit_prediction(np.ones((16, 8), dtype=np.float32))
    assert np.allclose(smooth.pop_action()[:7], 0.5)
    assert np.allclose(smooth.pop_action()[:7], 0.75)

    prefix = torch.zeros(1, 16, 8)
    prediction = torch.zeros(1, 16, 8)
    prediction[0, 4, :7] = 0.1
    prediction[0, 5, :7] = 0.2
    loss = cross_chunk_acceleration_loss(prediction, prefix, 4)
    assert float(loss) > 0.0


def test_ordered_task_progress() -> None:
    env = FrankaStackEnv(StackConfig(randomize=False), seed=0)
    env.reset(seed=0)
    state = {
        "green": False,
        "pairs": set(),
    }
    target = np.asarray(
        [*env.cfg.stack_xy, env.cfg.block_half[2]],
        dtype=np.float64,
    )
    env.cube_on_table = lambda name: bool(
        name == "green_box" and state["green"]
    )
    env.cube_pos = lambda name: target.copy()
    env.cube_stacked_on = lambda name, below: (name, below) in state["pairs"]

    assert env.progress() == 0.0

    state["green"] = True
    assert env.progress() == 0.3

    # Blue on red is not task progress until red is correctly on green.
    state["pairs"] = {("blue_box", "red_box")}
    assert env.progress() == 0.3
    assert not env.stacked()

    state["pairs"] = {("red_box", "green_box")}
    assert env.progress() == 0.6
    assert not env.stacked()

    state["pairs"] = {
        ("red_box", "green_box"),
        ("blue_box", "red_box"),
    }
    assert env.progress() == 1.0
    assert env.stacked()

    # A full-looking upper stack is still 0 when the base green block moved.
    state["green"] = False
    assert env.progress() == 0.0
    assert not env.stacked()


def test_visual_referee_and_sequential_gate() -> None:
    torch.manual_seed(0)
    referee = VisualReferee().eval()
    wrist = torch.rand(1, 3, 32, 32)
    third = torch.rand(1, 3, 32, 32)
    raw_a = {
        IMAGE_KEY: wrist,
        THIRD_PERSON_IMAGE_KEY: third,
        OBS_STATE: torch.zeros(1, 8),
        OBS_ENV_STATE: torch.zeros(1, 7),
        PROGRESS_KEY: torch.tensor([[0.0]]),
    }
    raw_b = dict(raw_a)
    raw_b[OBS_STATE] = torch.rand(1, 8)
    raw_b[OBS_ENV_STATE] = torch.rand(1, 7)
    raw_b[PROGRESS_KEY] = torch.tensor([[1.0]])
    with torch.no_grad():
        assert torch.allclose(referee(raw_a), referee(raw_b))
    prediction = referee.predict(raw_a)
    assert prediction.probabilities.shape == (1, 4)
    assert prediction.stage.shape == (1,)

    geometry_image = torch.zeros(1, 3, 32, 32)
    geometry_image[:, 2, 10, 12:17] = 1.0
    geometry_image[:, 0, 13, 12:17] = 1.0
    geometry_image[:, 1, 15, 12:17] = 1.0
    assert third_person_stack_geometry(geometry_image).item()
    misaligned_image = geometry_image.clone()
    misaligned_image[:, :, :, 12:17] = 0.0
    misaligned_image[:, 2, 10, 2:7] = 1.0
    misaligned_image[:, 0, 13, 12:17] = 1.0
    misaligned_image[:, 1, 15, 12:17] = 1.0
    assert not third_person_stack_geometry(misaligned_image).item()

    labels = progress_to_stage(torch.tensor([0.0, 0.3, 0.6, 1.0]))
    assert labels.tolist() == [0, 1, 2, 3]

    gate = SequentialRefereeGate(
        confirm_updates=2,
        completion_threshold=0.9,
    )
    assert gate.update(1).stage == 0
    assert gate.update(1).stage == 1
    # Blue cannot be accepted before the red stage was confirmed.
    assert gate.update(3).stage == 1
    assert gate.update(2).stage == 1
    assert gate.update(2).stage == 2
    assert gate.update(3, completion_probability=0.8).stage == 2
    assert gate.update(3, completion_probability=0.95).stage == 2
    final = gate.update(3, completion_probability=0.95)
    assert final.stage == 3 and final.complete
    assert final.score == 1.0

    # The wrist still showing the final held block must not veto a confident
    # third-person completion detection.
    gate = SequentialRefereeGate(
        confirm_updates=2,
        completion_threshold=0.99,
    )
    gate.update(1)
    gate.update(1)
    gate.update(2)
    gate.update(2)
    prediction = RefereePrediction(
        logits=torch.zeros(1, 4),
        probabilities=torch.tensor([[0.01, 0.01, 0.97, 0.01]]),
        expected_score=torch.tensor([0.6]),
        stage=torch.tensor([2]),
        third_person_geometry_complete=torch.tensor([True]),
    )
    assert gate.update(prediction).stage == 2
    final = gate.update(prediction)
    assert final.stage == 3 and final.complete

    # A confident completion branch cannot skip the penultimate fused stage.
    gate = SequentialRefereeGate(
        confirm_updates=2,
        completion_threshold=0.9,
    )
    gate.update(1)
    gate.update(1)
    gate.update(2)
    gate.update(2)
    regressed = RefereePrediction(
        logits=torch.zeros(1, 4),
        probabilities=torch.tensor([[0.01, 0.97, 0.01, 0.01]]),
        expected_score=torch.tensor([0.3]),
        stage=torch.tensor([1]),
        third_person_geometry_complete=torch.tensor([True]),
    )
    assert gate.update(regressed).stage == 2
    assert not gate.update(regressed).complete


def test_wrench_contact_referee_and_lift_gate() -> None:
    env = FrankaStackEnv(StackConfig(randomize=False), seed=0)
    env.reset(seed=0)
    wrench = env.gripper_wrench()
    assert wrench.shape == (6,)
    assert np.isfinite(wrench).all()

    sequence = torch.arange(5 * 6, dtype=torch.float32).reshape(5, 6)
    windows = build_wrench_windows(
        sequence,
        [5],
        window=4,
    )
    assert windows.shape == (5, 4, 6)
    assert torch.equal(windows[0, 0], sequence[0])
    assert torch.equal(windows[-1, -1], sequence[-1])

    model = WrenchContactReferee(window=4).eval()
    with torch.no_grad():
        logits = model(windows)
        prediction = model.predict(windows[:1])
    assert logits.shape == (5, 2)
    assert prediction.contact_probability.shape == (1,)
    assert prediction.lift_ready_probability.shape == (1,)

    gate = ContactLiftGate(
        contact_threshold=0.8,
        lift_threshold=0.8,
        confirm_updates=2,
    )
    contact_only = ContactPrediction(
        logits=torch.zeros(1, 2),
        contact_probability=torch.tensor([0.95]),
        lift_ready_probability=torch.tensor([0.2]),
    )
    both = ContactPrediction(
        logits=torch.zeros(1, 2),
        contact_probability=torch.tensor([0.95]),
        lift_ready_probability=torch.tensor([0.95]),
    )
    gate.update(contact_only)
    assert not gate.lift_requested
    gate.update(both)
    assert not gate.lift_requested
    gate.update(both)
    assert gate.lift_requested

    vector = FrankaStackWristVectorEnv(
        n_envs=2,
        config=StackConfig(randomize=False, randomize_background=False),
        seed=0,
        image_size=32,
        contact_referee=model,
        contact_window=4,
    )
    try:
        observation = vector.observe_batch()
        assert observation[OBS_STATE].shape == (2, 10)
        snapshot = vector.snapshot()
        vector.step(torch.zeros(2, 8).numpy())
        vector.restore(snapshot)
        restored = vector.observe_batch()
        assert restored[OBS_STATE].shape == (2, 10)
    finally:
        vector.close()


def test_bc_prefix_conditioning_gradient() -> None:
    policy = ACTPolicy(
        build_stack_act_config(
            "cpu",
            image_size=32,
            use_vae=False,
            chunk_size=16,
            exec_horizon=8,
        )
    )
    prefix_projector = torch.nn.Linear(
        8,
        int(policy.model.config.dim_model),
    )
    raw = {
        OBS_STATE: torch.zeros(2, 8),
        OBS_ENV_STATE: torch.zeros(2, 19),
        IMAGE_KEY: torch.rand(2, 3, 32, 32),
    }
    actions = torch.zeros(2, 16, 8)
    actions[..., 7] = 0.04
    batch = raw_obs_to_policy_batch(
        raw,
        device="cpu",
        actions=actions,
        action_is_pad=torch.zeros(2, 16, dtype=torch.bool),
    )
    optimizer = torch.optim.AdamW(
        [
            *policy.parameters(),
            *prefix_projector.parameters(),
        ],
        lr=1e-4,
    )
    losses = _optimise_bc_batch(
        policy,
        optimizer,
        batch,
        torch.ones(2),
        grad_clip=1.0,
        device="cpu",
        prefix_projector=prefix_projector,
        prefix_max_len=4,
        prefix_probability=1.0,
        prefix_self_probability=0.3,
        prefix_weight=1.0,
        boundary_weight=2.0,
    )
    assert len(losses) == 5
    assert all(np.isfinite(value) for value in losses)
    assert prefix_projector.weight.grad is not None
    assert torch.isfinite(prefix_projector.weight.grad).all()

    empty = StackDatasetArrays(
        states=torch.empty(0, 8),
        env_states=torch.empty(0, 19),
        images=torch.empty(0, 3, 32, 32, dtype=torch.uint8),
        progress=torch.empty(0, 1),
        actions=torch.empty(0, 16, 8),
        chunk_indices=torch.empty(0, 16, dtype=torch.long),
        chunk_mask=torch.empty(0, 16, dtype=torch.bool),
        episode_lengths=[],
        fps=40,
        image_size=32,
        episode_count=0,
        third_person_images=None,
    )
    train_bc(
        policy,
        empty,
        epochs=0,
        prefix_projector=prefix_projector,
        prefix_max_len=4,
        prefix_probability=1.0,
        boundary_weight=2.0,
    )


def test_dagger_predicted_progress_batch() -> None:
    torch.manual_seed(0)
    samples = DaggerSamples(
        states=torch.rand(2, 8),
        env_states=torch.rand(2, 7),
        images=torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8),
        actions=torch.randn(2, 16, 8),
        progress=torch.tensor([[0.0], [0.0]]),
        third_person_images=torch.randint(
            0,
            256,
            (2, 3, 32, 32),
            dtype=torch.uint8,
        ),
    )
    progress_head = WristProgressHead(
        use_env_state=False,
        env_state_dim=7,
        use_third_person=True,
    ).eval()
    ids = torch.tensor([0, 1])
    batch = _make_dagger_batch(
        samples,
        ids,
        "cpu",
        condition_on_progress=True,
        progress_head=progress_head,
        use_predicted_progress=True,
    )
    with torch.no_grad():
        head_obs = {
            OBS_STATE: samples.states,
            OBS_ENV_STATE: samples.env_states,
            IMAGE_KEY: samples.images.float() / 255.0,
            THIRD_PERSON_IMAGE_KEY: (
                samples.third_person_images.float() / 255.0
            ),
        }
        expected = progress_head(head_obs).reshape(-1)
    conditioned_progress = batch[OBS_ENV_STATE][:, 7]
    assert torch.allclose(conditioned_progress, expected)
    assert not torch.allclose(
        conditioned_progress,
        samples.progress.reshape(-1),
    )


def main() -> None:
    image, obs, actions = test_wrist_camera_is_deterministic()
    print("PASS wrist camera / full-trajectory demo")
    test_grasp_alignment_is_enforced()
    print("PASS yaw-aligned planning / misaligned grasp rejection")
    test_runtime_camera_injection()
    print("PASS runtime wrist/third-person camera injection")
    test_observable_environment_state()
    print("PASS 7-D observable environment state without block xyz/yaw")
    test_manual_block_pose_ui_validation()
    print("PASS manual block placement and UI pose validation")
    test_broad_random_block_distribution()
    print("PASS broad workspace randomization and all colour permutations")
    dataset_root = test_lerobot_roundtrip(image, obs, actions)
    print("PASS LeRobot 0.7 dataset round-trip / chunk loader")
    test_dual_view_progress_head_and_act(image, obs, actions)
    print("PASS dual-view progress-head supervision / ACT condition path")
    test_act_rl_actor_smoke()
    print("PASS ACT-RL actor forward / backward")
    test_chunk_controller_and_boundary_loss()
    print("PASS 16/8 chunk queue / overlap blend / causal filter / boundary loss")
    test_ordered_task_progress()
    print("PASS task progress requires ordered green -> red -> blue stacking")
    test_visual_referee_and_sequential_gate()
    print("PASS image-only referee / ordered confidence gate")
    test_wrench_contact_referee_and_lift_gate()
    print("PASS wrench contact referee / two-output automatic lift gate")
    test_bc_prefix_conditioning_gradient()
    print("PASS BC committed-prefix / self-prefix / boundary objective")
    test_dagger_predicted_progress_batch()
    print("PASS DAgger samples use visual progress-head conditioning")
    test_viewer_overlay_layout()
    print("PASS non-overlapping viewer overlays / bottom-right wrist camera")
    test_background_and_image_augmentation()
    print("PASS per-episode background randomization / wrist image augmentation")
    test_advantage_conditioning_and_recap_grpo(dataset_root)
    print("PASS advantage conditioning / RECAP replay / GRPO group step")
    print("all stack LeRobot tests passed")


if __name__ == "__main__":
    main()
