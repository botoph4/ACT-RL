"""Gymnasium wrapper around FrankaPickEnv for LeRobot env/rollout integration."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .franka_pick_env import FrankaConfig, FrankaPickEnv, action_dim, obs_dim


class FrankaPickGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: FrankaConfig | None = None, seed: int | None = None):
        super().__init__()
        self._cfg = config or FrankaConfig()
        self._seed = 0 if seed is None else seed
        self._env = FrankaPickEnv(self._cfg, seed=self._seed)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim(),), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim(),), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._env = FrankaPickEnv(self._cfg, seed=seed)
        obs = self._env.reset()
        return obs.astype(np.float32), {}

    def step(self, action):
        obs, reward, done, info = self._env.step(np.asarray(action, dtype=np.float32))
        terminated = bool(done)
        truncated = False
        return obs.astype(np.float32), float(reward), terminated, truncated, info
