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

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from src.franka_stack_demos import generate_stack_demos
from src.franka_stack_env import (
    XML,
    StackConfig,
    WRIST_CAMERA_NAME,
    WristCameraRenderer,
    load_stack_model,
)
from src.lerobot_stack_act import (
    IMAGE_KEY,
    PROGRESS_KEY,
    LeRobotWristChunkActor,
    build_stack_act_config,
    load_stack_dataset,
    make_reference_mean,
    raw_obs_to_policy_batch,
)


def test_wrist_camera_is_deterministic() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = load_stack_model()
    assert WRIST_CAMERA_NAME is not None
    obs, actions, progress = [], [], []

    def capture(env, observation, action, value, episode, step):
        obs.append(observation.copy())
        actions.append(action.copy())
        progress.append(float(value))

    generate_stack_demos(
        n_episodes=1,
        seed=0,
        config=StackConfig(randomize=True),
        frame_callback=capture,
    )
    assert len(obs) > 180
    assert np.stack(obs).shape[1] == 24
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
    return frames[0], np.stack(obs), np.stack(actions)


def test_lerobot_roundtrip(image: np.ndarray, obs: np.ndarray, actions: np.ndarray) -> Path:
    parent = Path(tempfile.mkdtemp(prefix="actrl_stack_test_"))
    root = parent / "dataset"
    features = {
        OBS_STATE: {"dtype": "float32", "shape": (8,), "names": None},
        OBS_ENV_STATE: {"dtype": "float32", "shape": (16,), "names": None},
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
    for i in range(4):
        ds.add_frame(
            {
                OBS_STATE: torch.from_numpy(obs[i, :8]).float(),
                OBS_ENV_STATE: torch.from_numpy(obs[i, 8:24]).float(),
                IMAGE_KEY: image,
                PROGRESS_KEY: torch.tensor([i / 3.0], dtype=torch.float32),
                "action": torch.from_numpy(actions[i]).float(),
                "task": "unit test stacking",
            }
        )
    ds.save_episode()
    ds.finalize()

    loaded = LeRobotDataset(repo_id="local/actrl_unit_test", root=root)
    assert len(loaded) == 4
    item = loaded[0]
    assert tuple(item[IMAGE_KEY].shape) == (3, 64, 64)
    assert item[IMAGE_KEY].min() >= 0.0 and item[IMAGE_KEY].max() <= 1.0
    arrays = load_stack_dataset(root, "local/actrl_unit_test", image_size=64)
    assert arrays.frame_count == 4
    assert arrays.sample_count == 4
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
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = WristCameraRenderer(model, 64)
    frame = renderer.render(data)
    renderer.close()
    assert frame.shape == (64, 64, 3)


def test_act_rl_actor_smoke() -> None:
    policy = ACTPolicy(build_stack_act_config("cpu", image_size=64, use_vae=False))
    policy.eval()
    reference = make_reference_mean(policy, "cpu")
    actor = LeRobotWristChunkActor(
        policy,
        device="cpu",
        ref_mean_fn=reference,
        joint_max_deviation=0.006,
        gripper_max_deviation=0.08,
    )
    raw_obs = {
        OBS_STATE: torch.zeros(2, 8),
        OBS_ENV_STATE: torch.zeros(2, 16),
        IMAGE_KEY: torch.rand(2, 3, 64, 64),
    }
    batch = raw_obs_to_policy_batch(raw_obs, device="cpu")
    with torch.no_grad():
        expected = reference(batch)
        actual = actor.mean(batch)
    assert actual.shape == (2, 8, 8)
    assert torch.allclose(actual, expected, atol=1e-6)

    target = torch.zeros(2, 6, 8)
    loss = torch.nn.functional.mse_loss(actor.mean(batch)[:, :6], target)
    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    samples, logp = actor.sample(batch, 6)
    assert samples.shape == (2, 6, 8)
    assert logp.shape == (2,) and torch.isfinite(logp).all()


def main() -> None:
    image, obs, actions = test_wrist_camera_is_deterministic()
    print("PASS wrist camera / full-trajectory demo")
    test_runtime_camera_injection()
    print("PASS runtime wrist-camera injection without XML camera")
    test_lerobot_roundtrip(image, obs, actions)
    print("PASS LeRobot 0.7 dataset round-trip / chunk loader")
    test_act_rl_actor_smoke()
    print("PASS ACT-RL actor forward / backward")
    print("all stack LeRobot tests passed")


if __name__ == "__main__":
    main()
