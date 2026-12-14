"""Chunk-level PPO post-training for a pretrained action-chunking policy.

This is a compact, readable implementation of the PAC-ACT-style recipe:
the actor is an ACT decoder initialized from the pretrained model (CVAE latent
removed), and a lightweight state-value critic is trained together with PPO and
a behavior-prior penalty that keeps the mean action close to the frozen ACT
reference policy.

``ChunkPPOTrainer`` is policy- and environment-agnostic.  The actor needs to
expose ``mean(obs)``, ``sample(obs, c)``, ``log_prob(obs, actions)`` and
``parameters()`` on flat observation tensors, the environment needs to expose
``n``, ``reset_done()``, ``observe()`` and ``step(actions)``.  Passing the
``act``/``cfg`` pair keeps the original PointMass setup as the default.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .act_model import ACTVAE
from .env import EnvConfig, obs_dim, action_dim


class GaussianChunkActor(nn.Module):
    def __init__(
        self,
        act: ACTVAE,
        init_std: float = 0.05,
        ref_mean_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        max_deviation: float | None = None,
    ):
        super().__init__()
        self.obs_net = copy.deepcopy(act.obs_net)
        self.cond_proj = copy.deepcopy(act.cond_proj)
        self.step_emb = nn.Parameter(act.step_emb.detach().clone())
        self.dec = copy.deepcopy(act.dec)
        self.head = copy.deepcopy(act.head)
        self.gripper_head = copy.deepcopy(act.gripper_head) if act.gripper_head is not None else None
        self.split_gripper = act.split_gripper
        self.latent_dim = act.mu.out_features
        self.hidden_dim = act.step_emb.shape[-1]
        self.action_dim = act.action_dim
        self.log_std = nn.Parameter(torch.full((act.action_dim,), math.log(init_std)))
        self.ref_mean_fn = ref_mean_fn
        self.max_deviation = max_deviation
        # The trainer freezes the reference before building the actor in the
        # PointMass path; deepcopy preserves requires_grad, so re-enable it.
        self.requires_grad_(True)

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        h_obs = self.obs_net(obs)
        z = torch.zeros(obs.shape[0], self.latent_dim, device=obs.device)
        cond = self.cond_proj(torch.cat([h_obs, z], dim=-1))
        queries = self.step_emb.unsqueeze(0) + cond.unsqueeze(1)
        out = self.dec(queries)
        actions = self.head(out)
        if self.gripper_head is not None:
            gripper = 0.04 * torch.sigmoid(self.gripper_head(out))
            actions = torch.cat([actions, gripper], dim=-1)
        if self.ref_mean_fn is not None and self.max_deviation is not None:
            with torch.no_grad():
                reference = self.ref_mean_fn(obs)
            actions = reference + (actions - reference).clamp(
                -self.max_deviation, self.max_deviation
            )
        return actions

    def sample(self, obs: torch.Tensor, c: int) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean(obs)[:, :c]
        std = self.log_std.exp().clamp(min=1e-3, max=1.0)
        dist = Normal(mean, std)
        sample = dist.rsample()
        logp = dist.log_prob(sample).sum(dim=(-1, -2))
        return sample, logp

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mean = self.mean(obs)[:, : action.shape[1]]
        std = self.log_std.exp().clamp(min=1e-3, max=1.0)
        return Normal(mean, std).log_prob(action).sum(dim=(-1, -2))


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class VectorizedEnv:
    """NumPy-vectorized batch of PointMassEnv instances."""

    def __init__(self, n_envs: int, cfg: EnvConfig | None = None, seed: int = 0):
        self.n = n_envs
        self.cfg = cfg or EnvConfig()
        self.targets = np.asarray(self.cfg.subtask_targets, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((n_envs, 2), dtype=np.float32)
        self.vel = np.zeros((n_envs, 2), dtype=np.float32)
        self.sub = np.zeros(n_envs, dtype=np.int64)
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.done = np.zeros(n_envs, dtype=bool)
        self.success = np.zeros(n_envs, dtype=bool)
        self.start_pos = np.zeros((n_envs, 2), dtype=np.float32)
        self.last_action = np.full((n_envs, 2), np.nan, dtype=np.float32)
        self.reset_all()

    def reset_all(self) -> None:
        self.pos = self.rng.uniform(-0.75, -0.25, size=(self.n, 2)).astype(np.float32)
        self.vel = np.zeros((self.n, 2), dtype=np.float32)
        self.sub = np.zeros(self.n, dtype=np.int64)
        self.t = np.zeros(self.n, dtype=np.int64)
        self.done = np.zeros(self.n, dtype=bool)
        self.success = np.zeros(self.n, dtype=bool)
        self.start_pos = self.pos.copy()
        self.last_action = np.full((self.n, 2), np.nan, dtype=np.float32)

    def reset_done(self) -> None:
        idx = np.where(self.done)[0]
        if len(idx) == 0:
            return
        self.pos[idx] = self.rng.uniform(-0.75, -0.25, size=(len(idx), 2)).astype(np.float32)
        self.vel[idx] = 0.0
        self.sub[idx] = 0
        self.t[idx] = 0
        self.done[idx] = False
        self.success[idx] = False
        self.start_pos[idx] = self.pos[idx].copy()
        self.last_action[idx] = np.nan

    def snapshot(self) -> dict[str, np.ndarray]:
        """Capture the complete environment state for grouped candidate rollouts."""
        return {
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "sub": self.sub.copy(),
            "t": self.t.copy(),
            "done": self.done.copy(),
            "success": self.success.copy(),
            "start_pos": self.start_pos.copy(),
            "last_action": self.last_action.copy(),
        }

    def restore(self, state: dict[str, np.ndarray]) -> None:
        """Restore a snapshot created by :meth:`snapshot`."""
        self.pos = state["pos"].copy()
        self.vel = state["vel"].copy()
        self.sub = state["sub"].copy()
        self.t = state["t"].copy()
        self.done = state["done"].copy()
        self.success = state["success"].copy()
        self.start_pos = state["start_pos"].copy()
        self.last_action = state["last_action"].copy()

    def observe(self) -> np.ndarray:
        tgt = self.targets[self.sub]
        return np.concatenate(
            [self.pos, self.vel, tgt, self.sub[:, None].astype(np.float32)], axis=1
        )

    def _progress(self, pos: np.ndarray) -> np.ndarray:
        tgt = self.targets[self.sub]
        start = self.start_pos
        d0 = np.linalg.norm(tgt - start, axis=1)
        d = np.linalg.norm(tgt - pos, axis=1)
        out = np.ones(self.n, dtype=np.float32)
        m = d0 > 1e-8
        out[m] = np.clip(1.0 - d[m] / d0[m], 0.0, 1.0)
        return out

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        a = np.clip(actions, -self.cfg.max_acc, self.cfg.max_acc).astype(np.float32)
        active = ~self.done

        jerk = np.zeros(self.n, dtype=np.float32)
        prev_action_valid = ~np.isnan(self.last_action).any(axis=1)
        jerk = np.where(active & prev_action_valid, np.linalg.norm(a - self.last_action, axis=1), 0.0).astype(np.float32)

        prev_pos = self.pos.copy()

        vel = self.vel + a * self.cfg.dt
        vel = vel * self.cfg.damping
        vel = np.clip(vel, -self.cfg.max_vel, self.cfg.max_vel)
        pos = self.pos + vel * self.cfg.dt

        self.vel[active] = vel[active]
        self.pos[active] = pos[active]
        self.last_action[active] = a[active]
        self.t[active] += 1

        old_prog = self._progress(prev_pos)
        new_prog = self._progress(self.pos)
        gain = np.maximum(0.0, new_prog - old_prog)

        rew = np.zeros(self.n, dtype=np.float32)
        rew -= 0.03
        rew -= 0.10 * jerk
        rew -= 0.02 * np.linalg.norm(a, axis=1)
        rew += 1.0 * gain

        tgt = self.targets[self.sub]
        dist = np.linalg.norm(tgt - self.pos, axis=1)
        reached = dist < self.cfg.reach_radius

        advanced = np.zeros(self.n, dtype=bool)
        for i in np.where(active & reached)[0]:
            rew[i] += 3.0
            if self.sub[i] + 1 < len(self.targets):
                self.sub[i] += 1
                self.start_pos[i] = self.pos[i].copy()
                advanced[i] = True
            else:
                self.done[i] = True
                self.success[i] = True
                rew[i] += 5.0

        out_of_bounds = (np.abs(self.pos) > self.cfg.workspace[1]).any(axis=1)
        oob_done = active & out_of_bounds
        rew[oob_done] -= 1.0
        self.done[oob_done] = True

        timeout = self.t >= self.cfg.max_steps
        self.done[active & timeout] = True

        info = {"progress": new_prog, "reached": reached, "jerk": jerk}
        return self.observe(), rew, self.done.copy(), info


class ChunkPPOTrainer:
    def __init__(
        self,
        act: ACTVAE | None = None,
        cfg: EnvConfig | None = None,
        device: torch.device | str = "cpu",
        n_envs: int = 64,
        chunk_steps: int = 6,
        horizon: int = 24,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        behavior_penalty: float = 0.5,
        *,
        actor: nn.Module | None = None,
        env: Any | None = None,
        ref_mean_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        critic_obs_dim: int | None = None,
        learning_rate: float = 1e-3,
        behavior_loss_weight: float = 0.5,
    ):
        self.device = torch.device(device)
        self.c = chunk_steps
        self.horizon = horizon
        self.gamma = gamma
        self.lam = gae_lambda
        self.clip_eps = clip_eps
        self.behavior_penalty = behavior_penalty
        self.behavior_loss_weight = behavior_loss_weight

        if actor is None:
            if act is None:
                raise ValueError("pass actor=... (or act=... for the default PointMass actor)")
            self.act = act.to(self.device).eval()
            for p in self.act.parameters():
                p.requires_grad_(False)
            actor = GaussianChunkActor(self.act)
            if ref_mean_fn is None:
                latent_dim = self.act.mu.out_features
                ref = self.act

                def ref_mean_fn(obs: torch.Tensor) -> torch.Tensor:
                    z = torch.zeros(obs.shape[0], latent_dim, device=obs.device)
                    return ref.decode(obs, z)

            if critic_obs_dim is None:
                critic_obs_dim = obs_dim()
            if env is None:
                env = VectorizedEnv(n_envs, cfg or EnvConfig())
        else:
            self.act = None
            if ref_mean_fn is None:
                raise ValueError("ref_mean_fn is required when a custom actor is supplied")
            if critic_obs_dim is None:
                raise ValueError("critic_obs_dim is required when a custom actor is supplied")
            if env is None:
                raise ValueError("env is required when a custom actor is supplied")

        assert actor is not None and env is not None and ref_mean_fn is not None and critic_obs_dim is not None
        self.actor = actor.to(self.device)
        self.ref_mean_fn = ref_mean_fn
        self.critic = Critic(critic_obs_dim, hidden=128).to(self.device)
        self.env = env
        self.n_envs = env.n
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=learning_rate
        )

    def collect(self) -> dict[str, torch.Tensor]:
        self.env.reset_done()
        obs_list, act_list, logp_list, rew_list = [], [], [], []
        next_obs_list, done_list = [], []
        ref_mean_list = []
        for _ in range(self.horizon):
            obs = torch.from_numpy(self.env.observe()).float().to(self.device)
            with torch.no_grad():
                actions, logp = self.actor.sample(obs, self.c)
                ref_mean = self.ref_mean_fn(obs)[:, : self.c]
            act_np = actions.detach().cpu().numpy()
            chunk_reward = np.zeros(self.n_envs, dtype=np.float32)
            for k in range(self.c):
                next_obs, rew, done, _ = self.env.step(act_np[:, k])
                chunk_reward += rew
                if k == self.c - 1:
                    final_next = next_obs
                    final_done = done
            # Behavior-prior penalty on the sampled mean (penalize drift from ACT).
            mean_now = self.actor.mean(obs)[:, : self.c]
            penalty = self.behavior_penalty * ((mean_now - ref_mean) ** 2).mean(dim=(-1, -2))
            chunk_reward -= penalty.detach().cpu().numpy()

            obs_list.append(obs)
            act_list.append(actions.detach())
            logp_list.append(logp)
            rew_list.append(torch.from_numpy(chunk_reward).float().to(self.device))
            next_obs_list.append(torch.from_numpy(final_next).float().to(self.device))
            done_list.append(torch.from_numpy(final_done).bool().to(self.device))
            ref_mean_list.append(ref_mean)
            self.env.reset_done()

        def stack(tensors):
            return torch.stack(tensors) if isinstance(tensors[0], torch.Tensor) else torch.tensor(np.array(tensors))

        return {
            "obs": torch.stack(obs_list),
            "actions": torch.stack(act_list),
            "logp": torch.stack(logp_list),
            "reward": torch.stack(rew_list),
            "next_obs": torch.stack(next_obs_list),
            "done": torch.stack(done_list),
            "ref_mean": torch.stack(ref_mean_list),
        }

    def compute_gae(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        rew = batch["reward"]  # [T, N]
        done = batch["done"].float()
        with torch.no_grad():
            v = self.critic(batch["obs"])
            v_next = self.critic(batch["next_obs"])
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        gae = torch.zeros(self.n_envs, device=self.device)
        for t in reversed(range(T)):
            delta = rew[t] + self.gamma ** self.c * v_next[t] * (1 - done[t]) - v[t]
            gae = delta + self.gamma ** self.c * self.lam * (1 - done[t]) * gae
            adv[t] = gae
        return adv

    def update(self, batch: dict[str, torch.Tensor], adv: torch.Tensor, epochs: int = 4, batch_size: int = 512):
        T, N = batch["reward"].shape
        obs = batch["obs"].reshape(T * N, -1)
        actions = batch["actions"].reshape(T * N, self.c, -1)
        old_logp = batch["logp"].reshape(T * N)
        ref_mean = batch["ref_mean"].reshape(T * N, self.c, -1)
        adv_flat = adv.reshape(T * N)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        total = T * N
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "behavior_mse": 0.0, "mean_adv": float(adv_flat.mean().item())}
        for _ in range(epochs):
            perm = torch.randperm(total, device=self.device)
            for i in range(0, total, batch_size):
                idx = perm[i : i + batch_size]
                o, a, lp, rm = obs[idx], actions[idx], old_logp[idx], ref_mean[idx]
                mean = self.actor.mean(o)[:, : self.c]
                std = self.actor.log_std.exp().clamp(min=1e-3, max=1.0)
                dist = Normal(mean, std)
                new_logp = dist.log_prob(a).sum(dim=(-1, -2))
                ratio = torch.exp(new_logp - lp.detach())
                a_adv = adv_flat[idx]
                surr1 = ratio * a_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * a_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                behavior_mse = ((mean - rm) ** 2).mean(dim=(-1, -2)).mean()
                value = self.critic(o)
                value_loss = ((value - (a_adv.detach() + value.detach())) ** 2).mean()
                loss = policy_loss + 0.5 * value_loss + self.behavior_loss_weight * behavior_mse
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 1.0)
                self.opt.step()
                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["behavior_mse"] += float(behavior_mse.item())
        return stats

    def train_step(self, epochs: int = 4, batch_size: int = 512) -> dict[str, float]:
        batch = self.collect()
        mean_reward = float(batch["reward"].mean().item())
        adv = self.compute_gae(batch)
        stats = self.update(batch, adv, epochs=epochs, batch_size=batch_size)
        stats["mean_reward"] = mean_reward
        return stats
