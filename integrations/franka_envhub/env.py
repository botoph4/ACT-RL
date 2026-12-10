"""Local EnvHub module wrapping the ACT-RL Franka pick environment.

Usage:
    lerobot-eval \
        --policy.path=<checkpoint> \
        --env.type=envhub \
        --env.hub_path=/path/to/this/directory \
        --env.use_native_batch=true \
        --env.trust_remote_code=true
"""

from __future__ import annotations

import os
import sys

import gymnasium as gym
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.franka_pick_env import FrankaConfig, FrankaPickEnv  # noqa: E402


class FrankaPickGym(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20, "canonical_observations": True}

    def __init__(self, seed: int = 0, width: int = 640, height: int = 480):
        super().__init__()
        self.cfg = FrankaConfig()
        self.env = FrankaPickEnv(self.cfg, seed=seed)
        self.task = "reach the cube and close the gripper"
        self._max_episode_steps = self.cfg.max_steps
        self.action_space = gym.spaces.Box(
            low=self.env.model.actuator_ctrlrange[:, 0].astype(np.float32),
            high=self.env.model.actuator_ctrlrange[:, 1].astype(np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Dict(
            {
                "observation.state": gym.spaces.Box(-np.inf, np.inf, (8,), np.float32),
                "observation.environment_state": gym.spaces.Box(-np.inf, np.inf, (9,), np.float32),
            }
        )
        self.renderer = mujoco.Renderer(self.env.model, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.35, 0.0, 0.22]
        self.camera.distance = 1.1
        self.camera.azimuth = 135.0
        self.camera.elevation = -22.0
        self._elapsed = 0

    def _obs_dict(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "observation.state": obs[:8].astype(np.float32),
            "observation.environment_state": obs[8:].astype(np.float32),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs = self.env.reset(seed=seed)
        self._elapsed = 0
        return self._obs_dict(obs), {"is_success": False}

    def step(self, action: np.ndarray):
        obs, reward, done, info = self.env.step(action)
        self._elapsed += 1
        terminated = bool(done and info["success"])
        truncated = bool(done and not terminated)
        return (
            self._obs_dict(obs),
            float(reward),
            terminated,
            truncated,
            {"is_success": bool(info["success"]), "progress": float(info["progress"])},
        )

    def render(self):
        self.renderer.update_scene(self.env.data, camera=self.camera)
        return self.renderer.render()

    def task_description(self) -> str:
        return self.task

    def close(self):
        self.renderer.close()


def make_env(n_envs: int = 1, use_async_envs: bool = False, seed: int = 0, **kwargs):
    venv = gym.vector.SyncVectorEnv([lambda i=i: FrankaPickGym(seed=seed + i) for i in range(n_envs)])
    venv.metadata = dict(venv.metadata)
    venv.metadata["canonical_observations"] = True
    venv.metadata["render_fps"] = 20
    return venv
