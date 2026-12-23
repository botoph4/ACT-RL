"""Chunk-level PPO post-training for wrist-image ACT on block stacking."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from .franka_stack_env import (
    FrankaStackVectorEnv,
    ThirdPersonCameraRenderer,
    WristCameraRenderer,
)
from .lerobot_stack_act import (
    ACTION_DIM,
    ENV_STATE_DIM,
    IMAGE_KEY,
    PROGRESS_KEY,
    ROBOT_STATE_DIM,
    STATE_SCALE,
    THIRD_PERSON_IMAGE_KEY,
    raw_obs_to_policy_batch,
    unscale_actions,
)
from .stack_chunk_controller import cross_chunk_acceleration_loss


def chunk_smoothness_loss(actions: torch.Tensor) -> torch.Tensor:
    """Penalize within-chunk joint acceleration without slowing steady motion."""
    joints = actions[..., :7]
    if joints.shape[-2] < 3:
        return joints.new_zeros(())
    velocity = joints[..., 1:, :] - joints[..., :-1, :]
    acceleration = velocity[..., 1:, :] - velocity[..., :-1, :]
    return acceleration.square().mean()


class FrankaStackWristVectorEnv(FrankaStackVectorEnv):
    """Stack vector env with on-demand wrist rendering at chunk boundaries."""

    def __init__(
        self,
        n_envs: int,
        config=None,
        seed: int = 0,
        image_size: int = 64,
        use_third_person: bool = False,
        contact_referee=None,
        contact_window: int = 16,
    ):
        super().__init__(n_envs=n_envs, config=config, seed=seed)
        self.image_size = int(image_size)
        self.use_third_person = bool(use_third_person)
        self.contact_referee = contact_referee
        self.contact_window = int(contact_window)
        self.wrench_history = [
            deque(
                [env.gripper_wrench().copy()] * self.contact_window,
                maxlen=self.contact_window,
            )
            for env in self.envs
        ]
        self.renderers = [
            WristCameraRenderer(model, size=self.image_size)
            for model in self.models
        ]
        self.third_person_renderers = (
            [
                ThirdPersonCameraRenderer(model, size=self.image_size)
                for model in self.models
            ]
            if self.use_third_person
            else []
        )

    def observe_batch(self) -> dict[str, np.ndarray]:
        obs = self.observe()
        images = []
        third_person_images = []
        for env, renderer in zip(self.envs, self.renderers):
            rgb = renderer.render(env.data)
            images.append(np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1).copy())
        if self.third_person_renderers:
            for env, renderer in zip(
                self.envs,
                self.third_person_renderers,
            ):
                rgb = renderer.render(env.data)
                third_person_images.append(
                    np.asarray(rgb, dtype=np.uint8)
                    .transpose(2, 0, 1)
                    .copy()
                )
        robot_state = obs[:, :ROBOT_STATE_DIM].astype(np.float32, copy=True)
        if self.contact_referee is not None:
            windows = torch.from_numpy(
                np.stack(
                    [np.asarray(history, dtype=np.float32) for history in self.wrench_history]
                )
            ).to(next(self.contact_referee.parameters()).device)
            prediction = self.contact_referee.predict(windows)
            contact = (
                prediction.contact_probability >= 0.5
            ).float().cpu().numpy()[:, None]
            lift_ready = (
                prediction.lift_ready_probability >= 0.5
            ).float().cpu().numpy()[:, None]
            robot_state = np.concatenate(
                [robot_state, contact, lift_ready],
                axis=1,
            )
        observation = {
            OBS_STATE: robot_state,
            OBS_ENV_STATE: obs[:, ROBOT_STATE_DIM:].astype(np.float32, copy=True),
            IMAGE_KEY: np.stack(images, axis=0).astype(np.uint8),
            PROGRESS_KEY: np.asarray([[env.progress()] for env in self.envs], dtype=np.float32),
        }
        if third_person_images:
            observation[THIRD_PERSON_IMAGE_KEY] = np.stack(
                third_person_images,
                axis=0,
            ).astype(np.uint8)
        return observation

    def step(self, actions: np.ndarray):
        result = super().step(actions)
        for history, env in zip(self.wrench_history, self.envs):
            history.append(env.gripper_wrench().copy())
        return result

    def reset_done(self) -> None:
        done_before = self.done.copy()
        super().reset_done()
        for index in np.flatnonzero(done_before):
            wrench = self.envs[int(index)].gripper_wrench().copy()
            self.wrench_history[int(index)] = deque(
                [wrench] * self.contact_window,
                maxlen=self.contact_window,
            )

    def snapshot(self) -> dict[str, object]:
        state = super().snapshot()
        state["wrench_history"] = [
            np.asarray(history, dtype=np.float32).copy()
            for history in self.wrench_history
        ]
        return state

    def restore(self, state: dict[str, object]) -> None:
        super().restore(state)
        histories = state.get("wrench_history")
        if histories is not None:
            self.wrench_history = [
                deque(
                    [row.copy() for row in np.asarray(history, dtype=np.float32)],
                    maxlen=self.contact_window,
                )
                for history in histories
            ]

    def close(self) -> None:
        for renderer in self.renderers:
            renderer.close()
        for renderer in self.third_person_renderers:
            renderer.close()


def obs_numpy_to_tensors(obs: dict[str, np.ndarray], device: str | torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in obs.items():
        if key.startswith("observation.images."):
            out[key] = torch.from_numpy(value).to(device=device).float() / 255.0
        else:
            out[key] = torch.from_numpy(value).to(device=device).float()
    return out


def _conditioned_policy_batch(
    raw_obs: dict[str, torch.Tensor],
    *,
    device: str | torch.device,
    condition_on_progress: bool,
    progress_head: nn.Module | None,
    use_predicted_progress: bool,
) -> dict[str, torch.Tensor]:
    if use_predicted_progress:
        if progress_head is None:
            raise ValueError(
                "use_predicted_progress requires a supervised progress_head"
            )
        head_obs = {
            key: value.to(device) for key, value in raw_obs.items()
        }
        with torch.no_grad():
            predicted = progress_head(head_obs).reshape(-1, 1)
        raw_obs = dict(raw_obs)
        raw_obs[PROGRESS_KEY] = predicted.to(device)
    return raw_obs_to_policy_batch(
        raw_obs,
        device=device,
        condition_on_progress=condition_on_progress,
    )


def critic_features(raw_obs: dict[str, torch.Tensor]) -> torch.Tensor:
    state = (
        raw_obs[OBS_STATE][..., :ROBOT_STATE_DIM].float()
        * STATE_SCALE.to(raw_obs[OBS_STATE].device)
    )
    env_state = raw_obs[OBS_ENV_STATE].float()
    progress = raw_obs.get(PROGRESS_KEY)
    if progress is None:
        progress = torch.zeros((state.shape[0], 1), dtype=state.dtype, device=state.device)
    else:
        progress = progress.float().reshape(state.shape[0], 1)
    return torch.cat([state, env_state, progress], dim=-1)


class StackCritic(nn.Module):
    """Privileged vector critic used only during RL training."""

    def __init__(
        self,
        input_dim: int = ROBOT_STATE_DIM + ENV_STATE_DIM + 1,
        hidden: int = 128,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, raw_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(critic_features(raw_obs)).squeeze(-1)


class StackPPOTrainer:
    """Chunk-level PPO for a frozen-BC-clamped Gaussian ACT actor."""

    def __init__(
        self,
        *,
        actor: nn.Module,
        env: FrankaStackWristVectorEnv,
        ref_mean_fn,
        device: str | torch.device = "cpu",
        chunk_steps: int = 6,
        horizon: int = 8,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        behavior_penalty: float = 0.0,
        behavior_loss_weight: float = 0.1,
        actor_lr: float = 1e-5,
        critic_lr: float = 3e-4,
        value_coef: float = 0.5,
        env_state_dim: int | None = None,
        smoothness_loss_weight: float = 0.0,
        boundary_smoothness_weight: float = 0.0,
        boundary_prefix_steps: int = 0,
        condition_on_progress: bool = False,
        progress_head: nn.Module | None = None,
        use_predicted_progress: bool = False,
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.env = env
        self.ref_mean_fn = ref_mean_fn
        if env_state_dim is None:
            env_state_dim = int(env.observe().shape[1] - ROBOT_STATE_DIM)
        self.env_state_dim = int(env_state_dim)
        self.c = int(chunk_steps)
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.lam = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.behavior_penalty = float(behavior_penalty)
        self.behavior_loss_weight = float(behavior_loss_weight)
        self.value_coef = float(value_coef)
        self.smoothness_loss_weight = float(smoothness_loss_weight)
        self.boundary_smoothness_weight = float(boundary_smoothness_weight)
        self.boundary_prefix_steps = int(boundary_prefix_steps)
        self.condition_on_progress = bool(condition_on_progress)
        self.progress_head = progress_head
        self.use_predicted_progress = bool(use_predicted_progress)

        self.critic = StackCritic(
            input_dim=ROBOT_STATE_DIM + self.env_state_dim + 1
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.actor.parameters(), "lr": actor_lr},
                {"params": self.critic.parameters(), "lr": critic_lr},
            ]
        )

    @staticmethod
    def _stack_obs(obs_list: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {key: torch.stack([obs[key] for obs in obs_list], dim=0) for key in obs_list[0]}

    @staticmethod
    def _flatten_obs(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch, steps = next(iter(obs.values())).shape[:2]
        return {key: value.reshape(batch * steps, *value.shape[2:]) for key, value in obs.items()}

    @torch.no_grad()
    def _clamped_mean_and_reference(
        self, policy_batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_mean = self.actor.mean_raw(policy_batch)[:, : self.c]
        reference = self.ref_mean_fn(policy_batch)[:, : self.c]
        deviation = (raw_mean - reference).clamp(
            -self.actor.max_deviation, self.actor.max_deviation
        )
        return reference + deviation, reference

    def collect(self) -> dict[str, torch.Tensor]:
        self.env.reset_done()
        obs_list: list[dict[str, torch.Tensor]] = []
        next_obs_list: list[dict[str, torch.Tensor]] = []
        action_list: list[torch.Tensor] = []
        logp_list: list[torch.Tensor] = []
        reward_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []
        ref_mean_list: list[torch.Tensor] = []

        for _ in range(self.horizon):
            obs_t = obs_numpy_to_tensors(self.env.observe_batch(), self.device)
            policy_batch = _conditioned_policy_batch(
                obs_t,
                device=self.device,
                condition_on_progress=self.condition_on_progress,
                progress_head=self.progress_head,
                use_predicted_progress=self.use_predicted_progress,
            )

            with torch.no_grad():
                mean_scaled, ref_scaled = self._clamped_mean_and_reference(policy_batch)
                dist = Normal(mean_scaled, self.actor._std())
                actions_scaled = dist.rsample()
                logp = dist.log_prob(actions_scaled).sum(dim=(-1, -2))
            actions_raw = unscale_actions(actions_scaled)

            chunk_reward = np.zeros(self.env.n, dtype=np.float32)
            final_done = np.zeros(self.env.n, dtype=bool)
            for k in range(self.c):
                _, rew, done, _ = self.env.step(actions_raw[:, k].cpu().numpy())
                chunk_reward += rew
                if k == self.c - 1:
                    final_done = done

            penalty = self.behavior_penalty * ((mean_scaled - ref_scaled) ** 2).mean(dim=(-1, -2))
            chunk_reward -= penalty.detach().cpu().numpy()

            next_obs_t = obs_numpy_to_tensors(self.env.observe_batch(), self.device)
            obs_list.append(obs_t)
            next_obs_list.append(next_obs_t)
            action_list.append(actions_scaled.detach())
            logp_list.append(logp.detach())
            reward_list.append(torch.from_numpy(chunk_reward).to(self.device))
            done_list.append(torch.from_numpy(final_done).to(self.device))
            ref_mean_list.append(ref_scaled.detach())
            self.env.reset_done()

        return {
            "obs": self._stack_obs(obs_list),
            "next_obs": self._stack_obs(next_obs_list),
            "actions": torch.stack(action_list),
            "logp": torch.stack(logp_list),
            "reward": torch.stack(reward_list),
            "done": torch.stack(done_list).float(),
            "ref_mean": torch.stack(ref_mean_list),
        }

    def compute_gae(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        reward = batch["reward"]
        done = batch["done"].float()
        with torch.no_grad():
            values = self.critic(self._flatten_obs(batch["obs"])).reshape_as(reward)
            next_values = self.critic(self._flatten_obs(batch["next_obs"])).reshape_as(reward)
        gamma_c = self.gamma ** self.c
        advantage = torch.zeros_like(reward)
        gae = torch.zeros(self.env.n, dtype=reward.dtype, device=self.device)
        for t in reversed(range(self.horizon)):
            delta = (
                reward[t]
                + gamma_c * next_values[t] * (1.0 - done[t])
                - values[t]
            )
            gae = delta + gamma_c * self.lam * (1.0 - done[t]) * gae
            advantage[t] = gae
        returns = advantage + values
        return advantage, returns

    def update(
        self,
        batch: dict[str, torch.Tensor],
        advantage: torch.Tensor,
        returns: torch.Tensor,
        *,
        epochs: int = 3,
        batch_size: int = 256,
        update_actor: bool = True,
    ) -> dict[str, float]:
        obs = self._flatten_obs(batch["obs"])
        actions = batch["actions"].reshape(-1, self.c, ACTION_DIM)
        old_logp = batch["logp"].reshape(-1)
        ref_mean = batch["ref_mean"].reshape(-1, self.c, ACTION_DIM)
        adv_flat = advantage.reshape(-1)
        ret_flat = returns.reshape(-1)
        total = adv_flat.shape[0]

        stats = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "behavior_mse": 0.0,
            "smoothness_loss": 0.0,
            "boundary_smoothness_loss": 0.0,
        }
        update_batches = 0
        for _ in range(epochs):
            perm = torch.randperm(total, device=self.device)
            for i in range(0, total, batch_size):
                ids = perm[i : i + batch_size]
                mini_obs = {key: value[ids] for key, value in obs.items()}
                if update_actor:
                    policy_batch = _conditioned_policy_batch(
                        mini_obs,
                        device=self.device,
                        condition_on_progress=self.condition_on_progress,
                        progress_head=self.progress_head,
                        use_predicted_progress=self.use_predicted_progress,
                    )
                    raw_mean = self.actor.mean_raw(policy_batch)[:, : self.c]
                    mean = ref_mean[ids] + (raw_mean - ref_mean[ids]).clamp(
                        -self.actor.max_deviation, self.actor.max_deviation
                    )
                    dist = Normal(mean, self.actor._std())
                    new_logp = dist.log_prob(actions[ids]).sum(dim=(-1, -2))
                    ratio = torch.exp(new_logp - old_logp[ids])
                    adv = adv_flat[ids]
                    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
                    surrogate_1 = ratio * adv
                    surrogate_2 = torch.clamp(
                        ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps
                    ) * adv
                    policy_loss = -torch.minimum(surrogate_1, surrogate_2).mean()
                    behavior_mse = ((mean - ref_mean[ids]) ** 2).mean()
                    smoothness = chunk_smoothness_loss(mean)
                    prefix_len = min(
                        self.boundary_prefix_steps,
                        int(self.actor.model.config.chunk_size) - 2,
                        self.c,
                    )
                    if (
                        self.boundary_smoothness_weight > 0.0
                        and prefix_len >= 2
                    ):
                        with torch.no_grad():
                            reference_full = self.ref_mean_fn(policy_batch)
                        boundary_mean = self.actor.mean(
                            policy_batch,
                            prefix=reference_full,
                            prefix_len=prefix_len,
                        )
                        boundary_smoothness = (
                            cross_chunk_acceleration_loss(
                                boundary_mean,
                                reference_full,
                                prefix_len,
                            )
                        )
                    else:
                        boundary_smoothness = torch.zeros(
                            (),
                            device=self.device,
                        )
                else:
                    policy_loss = torch.zeros((), device=self.device)
                    behavior_mse = torch.zeros((), device=self.device)
                    smoothness = torch.zeros((), device=self.device)
                    boundary_smoothness = torch.zeros(
                        (),
                        device=self.device,
                    )
                value = self.critic(mini_obs)
                value_loss = F.mse_loss(value, ret_flat[ids])
                if update_actor:
                    loss = (
                        policy_loss
                        + self.value_coef * value_loss
                        + self.behavior_loss_weight * behavior_mse
                        + self.smoothness_loss_weight * smoothness
                        + self.boundary_smoothness_weight
                        * boundary_smoothness
                    )
                else:
                    loss = value_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if update_actor:
                    nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.optimizer.step()

                stats["policy_loss"] += float(policy_loss.detach().item())
                stats["value_loss"] += float(value_loss.detach().item())
                stats["behavior_mse"] += float(behavior_mse.detach().item())
                stats["smoothness_loss"] += float(smoothness.detach().item())
                stats["boundary_smoothness_loss"] += float(
                    boundary_smoothness.detach().item()
                )
                update_batches += 1

        for key in stats:
            stats[key] /= max(1, update_batches)
        return stats

    def train_step(
        self,
        *,
        epochs: int = 3,
        batch_size: int = 256,
        critic_only: bool = False,
        critic_epochs: int = 12,
        critic_batch_size: int = 64,
    ) -> dict[str, float]:
        batch = self.collect()
        advantage, returns = self.compute_gae(batch)

        # In a small-batch long-horizon task, 3-4 MLP steps per iteration are
        # nowhere near enough for the critic to learn the sparse success
        # return.  Train the value function first, then recompute GAE with the
        # improved critic before updating the actor.
        critic_stats = self.update(
            batch,
            advantage,
            returns,
            epochs=critic_epochs,
            batch_size=critic_batch_size,
            update_actor=False,
        )
        if critic_only:
            stats = critic_stats
        else:
            advantage, returns = self.compute_gae(batch)
            actor_stats = self.update(
                batch,
                advantage,
                returns,
                epochs=epochs,
                batch_size=batch_size,
                update_actor=True,
            )
            stats = actor_stats
            stats["value_loss"] = critic_stats["value_loss"]
        stats["mean_reward"] = float(batch["reward"].mean().item())
        stats["mean_advantage"] = float(advantage.mean().item())
        stats["train_success_rate"] = float(self.env.success_rate)
        stats["episodes"] = float(self.env.episodes)
        stats["critic_only"] = float(critic_only)
        return stats
