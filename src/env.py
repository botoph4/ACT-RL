"""Minimal 2D point-mass manipulation benchmark for ACT-RL feasibility study.

The "robot" is a damped point mass controlled by 2D acceleration commands.
The task is a sequence of reach subtasks. This is intentionally simple: it keeps
the experiment fast and self-contained while still exposing the exact properties
we care about (chunking, action smoothness, speed, and a 0-1 progress signal).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class EnvConfig:
    dt: float = 0.05
    damping: float = 0.92
    max_acc: float = 4.0
    max_vel: float = 1.6
    reach_radius: float = 0.06
    workspace: tuple[float, float] = (-1.0, 1.0)
    max_steps: int = 160
    subtask_targets: tuple[tuple[float, float], ...] = ((0.65, -0.45), (0.65, 0.55))


def obs_dim() -> int:
    # x, y, vx, vy, target_x, target_y, subtask_id
    return 7


def action_dim() -> int:
    return 2


@dataclass
class EnvState:
    pos: np.ndarray
    vel: np.ndarray
    subtask_idx: int
    t: int
    done: bool = False
    last_action: np.ndarray | None = None
    subtask_start_pos: np.ndarray | None = None


class PointMassEnv:
    """A single vectorized-compatible environment instance."""

    def __init__(self, config: EnvConfig | None = None, seed: int = 0, auto_advance: bool = True):
        self.cfg = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.targets = [np.asarray(t, dtype=np.float32) for t in self.cfg.subtask_targets]
        self.auto_advance = auto_advance
        self.reset()

    def reset(self) -> np.ndarray:
        pos = self.rng.uniform(-0.75, -0.25, size=(2,)).astype(np.float32)
        vel = np.zeros(2, dtype=np.float32)
        self.state = EnvState(
            pos=pos,
            vel=vel,
            subtask_idx=0,
            t=0,
            last_action=None,
            subtask_start_pos=pos.copy(),
        )
        return self.observe()

    def observe(self) -> np.ndarray:
        target = self.targets[self.state.subtask_idx]
        return np.concatenate(
            [
                self.state.pos,
                self.state.vel,
                target,
                np.asarray([float(self.state.subtask_idx)], dtype=np.float32),
            ]
        ).astype(np.float32)

    def progress(self) -> float:
        target = self.targets[self.state.subtask_idx]
        start = self.state.subtask_start_pos
        d0 = float(np.linalg.norm(target - start))
        d = float(np.linalg.norm(target - self.state.pos))
        if d0 < 1e-8:
            return 1.0
        return float(np.clip(1.0 - d / d0, 0.0, 1.0))

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        action = np.asarray(action, dtype=np.float32)
        cfg = self.cfg
        a = np.clip(action, -cfg.max_acc, cfg.max_acc)

        prev_pos = self.state.pos.copy()
        prev_vel = self.state.vel.copy()

        vel = prev_vel + a * cfg.dt
        vel *= cfg.damping
        vel = np.clip(vel, -cfg.max_vel, cfg.max_vel)
        pos = prev_pos + vel * cfg.dt

        # Jerk proxy: change in commanded acceleration.
        jerk = 0.0 if self.state.last_action is None else float(np.linalg.norm(a - self.state.last_action))
        self.state.last_action = a.copy()
        self.state.pos = pos
        self.state.vel = vel
        self.state.t += 1

        target = self.targets[self.state.subtask_idx]
        dist = float(np.linalg.norm(target - pos))
        reached = dist < cfg.reach_radius

        prev_progress = self.progress_from(pos=prev_pos)
        # Recompute progress after moving.
        new_progress = self.progress()
        progress_gain = max(0.0, new_progress - prev_progress)

        reward = 0.0
        reward -= 0.01  # time cost: reward speed
        reward -= 0.002 * jerk
        reward -= 0.001 * float(np.linalg.norm(a))
        reward += 1.0 * progress_gain

        info: dict = {
            "reached": reached,
            "progress": new_progress,
            "jerk": jerk,
            "acc_norm": float(np.linalg.norm(a)),
        }

        if reached:
            reward += 3.0
            if self.auto_advance and self.state.subtask_idx + 1 < len(self.targets):
                self.state.subtask_idx += 1
                self.state.subtask_start_pos = pos.copy()
                info["advanced"] = True
            elif self.auto_advance:
                self.state.done = True
                reward += 5.0
            else:
                # When auto-advance is disabled, leave advancement to the caller.
                pass

        out_of_bounds = bool((np.abs(pos) > cfg.workspace[1]).any())
        if out_of_bounds:
            reward -= 1.0
            self.state.done = True

        if self.state.t >= cfg.max_steps:
            self.state.done = True

        return self.observe(), reward, self.state.done, info

    def progress_from(self, pos: np.ndarray) -> float:
        """Progress evaluated at an arbitrary position for reward shaping."""
        target = self.targets[self.state.subtask_idx]
        start = self.state.subtask_start_pos
        d0 = float(np.linalg.norm(target - start))
        d = float(np.linalg.norm(target - pos))
        if d0 < 1e-8:
            return 1.0
        return float(np.clip(1.0 - d / d0, 0.0, 1.0))


@dataclass
class DemoStyle:
    name: str
    kp: float
    kd: float
    acc_scale: float
    curve: float = 0.0
    noise: float = 0.0


DEMO_STYLES = [
    DemoStyle("slow", kp=5.0, kd=2.5, acc_scale=0.55),
    DemoStyle("fast", kp=15.0, kd=5.0, acc_scale=1.0),
]


def rollout_demonstration(
    cfg: EnvConfig,
    style: DemoStyle,
    seed: int,
    controller: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray] | None = None,
    chunk_size: int = 8,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[int]]:
    """Generate one full episode and return aligned (obs, chunk, progress) samples."""
    env = PointMassEnv(cfg, seed=seed)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    prog_list: list[float] = []

    done = False
    obs = env.reset()
    while not done:
        obs_list.append(obs)
        target = env.targets[env.state.subtask_idx]
        err = target - env.state.pos
        if style.curve:
            perp = np.array([-err[1], err[0]], dtype=np.float32)
            err = err + style.curve * perp / (float(np.linalg.norm(err)) + 0.2)
        acc = style.kp * err - style.kd * env.state.vel
        acc *= style.acc_scale
        if style.noise:
            acc += env.rng.normal(0.0, style.noise, size=(2,)).astype(np.float32)
        acc = np.clip(acc, -cfg.max_acc, cfg.max_acc)
        act_list.append(acc)
        prog_list.append(env.progress())
        obs, _, done, _ = env.step(acc)

    chunks: list[np.ndarray] = []
    chunk_prog: list[float] = []
    chunk_obs: list[np.ndarray] = []
    K = chunk_size
    for t in range(len(obs_list) - K):
        chunk = np.stack(act_list[t : t + K]).astype(np.float32)
        chunks.append(chunk)
        chunk_prog.append(prog_list[t])
        chunk_obs.append(obs_list[t])
    return chunk_obs, chunks, chunk_prog, [len(obs_list)]


def make_dataset(n_episodes: int, seed: int = 0, cfg: EnvConfig | None = None, chunk_size: int = 8):
    cfg = cfg or EnvConfig()
    rng = np.random.default_rng(seed)
    obs_l, chunk_l, prog_l = [], [], []
    for i in range(n_episodes):
        style = DEMO_STYLES[int(rng.integers(0, len(DEMO_STYLES)))]
        obs_c, chunks_c, prog_c, _ = rollout_demonstration(cfg, style, seed=seed + i, chunk_size=chunk_size)
        obs_l.extend(obs_c)
        chunk_l.extend(chunks_c)
        prog_l.extend(prog_c)
    return (
        np.stack(obs_l).astype(np.float32),
        np.stack(chunk_l).astype(np.float32),
        np.asarray(prog_l, dtype=np.float32),
    )
