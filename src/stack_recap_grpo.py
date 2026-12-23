"""RECAP + GRPO post-training for wrist-image LeRobot ACT.

This adapts the repository's scalar-observation RECAP/GRPO recipe to the
three-block wrist-camera task while reusing its:

* ``classify_advantages`` (negative / neutral / positive conditioning labels);
* ``group_relative_advantages`` (per-snapshot GRPO standardization);
* ``grpo_surrogate_loss`` (clipped policy-ratio objective).

The replay buffer is image-aware and keeps rendered frames as ``uint8`` to
avoid storing a separate float copy for every demonstration/rollout row.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from .lerobot_stack_act import (
    ACTION_DIM,
    ACTION_SCALE,
    IMAGE_KEY,
    PROGRESS_KEY,
    ROBOT_STATE_DIM,
    StackDatasetArrays,
    THIRD_PERSON_IMAGE_KEY,
    LeRobotWristChunkActor,
    raw_obs_to_policy_batch,
    unscale_actions,
)
from .recap_grpo import (
    classify_advantages,
    group_relative_advantages,
    grpo_surrogate_loss,
)
from .stack_chunk_controller import cross_chunk_acceleration_loss
from .stack_image_augment import ImageAugmentConfig, augment_wrist_images
from .stack_rl import (
    FrankaStackWristVectorEnv,
    StackCritic,
    chunk_smoothness_loss,
)


CRITIC_KEYS = (OBS_STATE, OBS_ENV_STATE, PROGRESS_KEY)


def _augment_raw_obs(
    raw_obs: dict[str, torch.Tensor],
    image_augment: ImageAugmentConfig | None,
) -> dict[str, torch.Tensor]:
    if image_augment is None:
        return raw_obs
    augmented = dict(raw_obs)
    for key in (IMAGE_KEY, THIRD_PERSON_IMAGE_KEY):
        if key not in augmented or augmented[key] is None:
            continue
        images = augmented[key]
        if images.dtype == torch.uint8:
            images = images.float() / 255.0
        else:
            images = images.float()
        augmented[key] = augment_wrist_images(images, image_augment)
    return augmented


def _obs_numpy_to_raw(
    obs: dict[str, np.ndarray],
    device: str | torch.device,
) -> dict[str, torch.Tensor]:
    """Convert env numpy obs to raw tensors, keeping images as uint8."""
    raw: dict[str, torch.Tensor] = {}
    for key, value in obs.items():
        tensor = torch.from_numpy(np.asarray(value)).to(device)
        raw[key] = (
            tensor
            if key in (IMAGE_KEY, THIRD_PERSON_IMAGE_KEY)
            else tensor.float()
        )
    return raw


def _vector_obs(
    env: FrankaStackWristVectorEnv,
    device: str | torch.device,
    *,
    progress_head: nn.Module | None = None,
    use_predicted_progress: bool = False,
    image_augment: ImageAugmentConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Read critic inputs, using the same progress source as the actor."""
    raw_obs = _obs_numpy_to_raw(env.observe_batch(), device)
    raw_obs = _augment_raw_obs(raw_obs, image_augment)
    raw_obs = _resolve_progress_obs(
        raw_obs,
        device=device,
        progress_head=progress_head,
        use_predicted_progress=use_predicted_progress,
    )
    return {key: raw_obs[key] for key in CRITIC_KEYS}


def _stack_obs(obs_list: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([obs[key] for obs in obs_list], dim=0) for key in obs_list[0]}


def _flatten_obs(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Flatten the first two dimensions of a ``[groups, candidates, ...]`` dict."""
    first = next(iter(obs.values()))
    count = int(first.shape[0] * first.shape[1])
    return {key: value.reshape(count, *value.shape[2:]) for key, value in obs.items()}


def _resolve_progress_obs(
    raw_obs: dict[str, torch.Tensor],
    *,
    device: str | torch.device,
    progress_head: nn.Module | None,
    use_predicted_progress: bool,
) -> dict[str, torch.Tensor]:
    resolved = dict(raw_obs)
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
        resolved[PROGRESS_KEY] = predicted.to(device)
    return resolved


def _conditioned_policy_batch(
    raw_obs: dict[str, torch.Tensor],
    *,
    device: str | torch.device,
    condition_on_progress: bool,
    progress_head: nn.Module | None,
    use_predicted_progress: bool,
) -> dict[str, torch.Tensor]:
    raw_obs = _resolve_progress_obs(
        raw_obs,
        device=device,
        progress_head=progress_head,
        use_predicted_progress=use_predicted_progress,
    )
    return raw_obs_to_policy_batch(
        raw_obs,
        device=device,
        condition_on_progress=condition_on_progress,
    )


def _critic_values(
    critic: StackCritic,
    obs: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Evaluate a critic on vector fields only; returns ``[N]``."""
    vector = {key: obs[key] for key in CRITIC_KEYS if key in obs}
    return critic(vector)


class StackChunkReplayBuffer:
    """Image-aware chunk replay used by RECAP advantage conditioning."""

    def __init__(self, capacity: int = 16_000):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.rows: deque[dict[str, Any]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.rows)

    def add_batch(
        self,
        batch: dict[str, Any],
        advantage_class: torch.Tensor,
        *,
        source_id: int = 1,
    ) -> None:
        steps, envs = batch["reward"].shape
        labels = advantage_class.reshape(steps, envs)
        for t in range(steps):
            for n in range(envs):
                self.rows.append(
                    {
                        "obs": {
                            key: value[t, n].detach().cpu()
                            for key, value in batch["obs"].items()
                        },
                        "actions": batch["actions"][t, n].detach().cpu(),
                        "reward": batch["reward"][t, n].detach().cpu(),
                        "done": batch["done"][t, n].detach().cpu(),
                        "advantage_class": labels[t, n].detach().cpu(),
                        "source_id": torch.tensor(source_id, dtype=torch.long),
                    }
                )

    def add_group_batch(
        self,
        groups: dict[str, torch.Tensor],
        advantage_class: torch.Tensor,
        *,
        source_id: int = 2,
    ) -> None:
        group_count, candidates = groups["reward"].shape
        labels = advantage_class.reshape(group_count, candidates)
        for g in range(group_count):
            for i in range(candidates):
                self.rows.append(
                    {
                        "obs": {
                            key: value[g, i].detach().cpu()
                            for key, value in groups["obs"].items()
                        },
                        "actions": groups["actions"][g, i].detach().cpu(),
                        "reward": groups["reward"][g, i].detach().cpu(),
                        "done": groups["done"][g, i].detach().cpu(),
                        "advantage_class": labels[g, i].detach().cpu(),
                        "source_id": torch.tensor(source_id, dtype=torch.long),
                    }
                )

    def add_episode_batch(
        self,
        groups: dict[str, Any],
        advantage_class: torch.Tensor,
        *,
        source_id: int = 3,
    ) -> None:
        """Store every chunk from flattened full-episode GRPO trajectories."""
        labels = advantage_class.reshape(-1)
        row_rewards = groups["row_reward"].reshape(-1)
        row_done = groups["row_done"].reshape(-1)
        for i in range(int(labels.shape[0])):
            self.rows.append(
                {
                    "obs": {
                        key: value[i].detach().cpu()
                        for key, value in groups["obs"].items()
                    },
                    "actions": groups["actions"][i].detach().cpu(),
                    "reward": row_rewards[i].detach().cpu(),
                    "done": row_done[i].detach().cpu(),
                    "advantage_class": labels[i].detach().cpu(),
                    "source_id": torch.tensor(source_id, dtype=torch.long),
                }
            )

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.rows:
            raise ValueError("cannot sample from an empty replay buffer")
        count = min(int(batch_size), len(self.rows))
        indices = torch.randint(len(self.rows), (count,), generator=generator)
        rows = [self.rows[int(i)] for i in indices]
        obs = {
            key: torch.stack([row["obs"][key] for row in rows])
            for key in rows[0]["obs"]
        }
        return {
            "obs": obs,
            "actions": torch.stack([row["actions"] for row in rows]),
            "reward": torch.stack([row["reward"] for row in rows]),
            "done": torch.stack([row["done"] for row in rows]),
            "advantage_class": torch.stack([row["advantage_class"] for row in rows]),
            "source_id": torch.stack([row["source_id"] for row in rows]),
        }


class StackRecapGRPOTrainer:
    """Advantage-conditioned RECAP replay plus same-snapshot GRPO updates."""

    def __init__(
        self,
        *,
        actor: LeRobotWristChunkActor,
        env: FrankaStackWristVectorEnv,
        ref_mean_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
        device: str | torch.device = "cpu",
        chunk_steps: int = 6,
        horizon: int = 40,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        actor_lr: float = 5e-6,
        value_lr: float = 1e-3,
        behavior_loss_weight: float = 0.2,
        replay_capacity: int = 16_000,
        critic_hidden: int = 128,
        seed: int = 0,
        env_state_dim: int | None = None,
        smoothness_loss_weight: float = 0.0,
        boundary_smoothness_weight: float = 0.0,
        boundary_prefix_steps: int = 0,
        condition_on_progress: bool = False,
        progress_head: nn.Module | None = None,
        use_predicted_progress: bool = False,
        task_signal_gate: bool = False,
        full_episode_groups: bool = False,
        image_augment: ImageAugmentConfig | None = None,
    ):
        if getattr(actor, "num_advantage_classes", 0) < 3:
            raise ValueError(
                "StackRecapGRPOTrainer requires an actor with negative/neutral/positive "
                "advantage classes"
            )
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        # Policy-ratio estimates must stay deterministic; dropout is disabled
        # while parameters remain trainable.
        self.actor.eval()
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
        self.behavior_loss_weight = float(behavior_loss_weight)
        self.smoothness_loss_weight = float(smoothness_loss_weight)
        self.boundary_smoothness_weight = float(boundary_smoothness_weight)
        self.boundary_prefix_steps = int(boundary_prefix_steps)
        self.condition_on_progress = bool(condition_on_progress)
        self.progress_head = progress_head
        self.use_predicted_progress = bool(use_predicted_progress)
        self.task_signal_gate = bool(task_signal_gate)
        self.full_episode_groups = bool(full_episode_groups)
        self.image_augment = image_augment
        self.critic = StackCritic(
            input_dim=ROBOT_STATE_DIM + self.env_state_dim + 1,
            hidden=critic_hidden,
        ).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=value_lr)
        self.replay = StackChunkReplayBuffer(replay_capacity)
        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(seed)

    def add_demonstrations(
        self,
        data: StackDatasetArrays,
        *,
        advantage_class: int | None = None,
        limit: int | None = None,
    ) -> int:
        """Seed the replay with full-dataset demonstration chunks.

        Demonstrations default to the neutral advantage class (matching the
        existing ``run_franka_recap_grpo.py`` recipe), so RECAP learns a stable
        base policy while positive/negative classes are learned from rollouts.
        """
        valid = torch.nonzero(data.chunk_mask[:, : self.c].all(dim=1), as_tuple=False).squeeze(1)
        if len(valid) == 0:
            return 0
        if limit is not None and limit < len(valid):
            pick = torch.linspace(0, len(valid) - 1, int(limit)).round().long()
            valid = valid[pick]

        starts = data.chunk_indices[valid, 0]
        action_ids = data.chunk_indices[valid, : self.c]
        states = data.states[starts]
        if data.contact is not None and data.lift_ready is not None:
            states = torch.cat(
                [
                    states,
                    data.contact[starts],
                    data.lift_ready[starts],
                ],
                dim=-1,
            )
        raw_obs = {
            OBS_STATE: states,
            OBS_ENV_STATE: data.env_states[starts],
            IMAGE_KEY: data.images[starts],
            PROGRESS_KEY: data.progress[starts],
        }
        if data.third_person_images is not None:
            raw_obs[THIRD_PERSON_IMAGE_KEY] = (
                data.third_person_images[starts]
            )
        actions = data.actions[action_ids] * ACTION_SCALE
        label = (
            self.actor.neutral_advantage_class
            if advantage_class is None
            else int(advantage_class)
        )
        label_t = torch.tensor(label, dtype=torch.long)
        count = int(len(valid))
        for i in range(count):
            self.replay.rows.append(
                {
                    "obs": {
                        key: value[i].detach().cpu() for key, value in raw_obs.items()
                    },
                    "actions": actions[i].detach().cpu(),
                    "reward": torch.tensor(0.0),
                    "done": torch.tensor(False),
                    "advantage_class": label_t.clone(),
                    "source_id": torch.tensor(0, dtype=torch.long),
                }
            )
        return count

    def collect(self) -> dict[str, Any]:
        """Collect ordinary chunk rollouts for critic learning and RECAP."""
        self.env.reset_done()
        obs_raw = _augment_raw_obs(
            _obs_numpy_to_raw(self.env.observe_batch(), self.device),
            self.image_augment,
        )
        obs_list: list[dict[str, torch.Tensor]] = []
        next_obs_list: list[dict[str, torch.Tensor]] = []
        action_list: list[torch.Tensor] = []
        logp_list: list[torch.Tensor] = []
        reward_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []

        for _ in range(self.horizon):
            policy_obs = _resolve_progress_obs(
                obs_raw,
                device=self.device,
                progress_head=self.progress_head,
                use_predicted_progress=self.use_predicted_progress,
            )
            policy_batch = raw_obs_to_policy_batch(
                policy_obs,
                device=self.device,
                condition_on_progress=self.condition_on_progress,
            )
            with torch.no_grad():
                chunks, logp = self.actor.sample(
                    policy_batch,
                    self.c,
                    advantage_class=self.actor.neutral_advantage_class,
                )
            raw_actions = unscale_actions(chunks)
            chunk_reward = np.zeros(self.env.n, dtype=np.float32)
            final_done = np.zeros(self.env.n, dtype=bool)
            for k in range(self.c):
                _, reward, done, _ = self.env.step(raw_actions[:, k].cpu().numpy())
                chunk_reward += reward
                if k == self.c - 1:
                    final_done = done

            self.env.reset_done()
            obs_raw = _augment_raw_obs(
                _obs_numpy_to_raw(
                    self.env.observe_batch(),
                    self.device,
                ),
                self.image_augment,
            )
            next_policy_obs = _resolve_progress_obs(
                obs_raw,
                device=self.device,
                progress_head=self.progress_head,
                use_predicted_progress=self.use_predicted_progress,
            )
            next_vec = {key: next_policy_obs[key] for key in CRITIC_KEYS}
            obs_list.append(policy_obs)
            next_obs_list.append(next_vec)
            action_list.append(chunks.detach())
            logp_list.append(logp.detach())
            reward_list.append(torch.from_numpy(chunk_reward).to(self.device))
            done_list.append(torch.from_numpy(final_done).to(self.device))

        return {
            "obs": _stack_obs(obs_list),
            "next_obs": _stack_obs(next_obs_list),
            "actions": torch.stack(action_list),
            "logp": torch.stack(logp_list),
            "reward": torch.stack(reward_list),
            "done": torch.stack(done_list).float(),
        }

    def advantages(self, batch: dict[str, Any]) -> torch.Tensor:
        """Compute chunk-level GAE from vector critic observations."""
        reward = batch["reward"]
        done = batch["done"].float()
        with torch.no_grad():
            values = _critic_values(self.critic, _flatten_obs(batch["obs"])).reshape_as(
                reward
            )
            next_values = _critic_values(
                self.critic, _flatten_obs(batch["next_obs"])
            ).reshape_as(reward)
        gamma_chunk = self.gamma ** self.c
        advantage = torch.zeros_like(reward)
        running = torch.zeros(self.env.n, dtype=reward.dtype, device=self.device)
        for t in reversed(range(self.horizon)):
            not_done = 1.0 - done[t]
            delta = (
                reward[t] + gamma_chunk * next_values[t] * not_done - values[t]
            )
            running = delta + gamma_chunk * self.lam * not_done * running
            advantage[t] = running
        return advantage

    def update_value(
        self,
        batch: dict[str, Any],
        advantages: torch.Tensor,
        *,
        epochs: int = 12,
        batch_size: int = 64,
    ) -> float:
        """Fit the privileged critic on the current GAE targets."""
        vector_obs = {
            key: value.reshape(-1, *value.shape[2:])
            for key, value in batch["obs"].items()
            if key in CRITIC_KEYS
        }
        with torch.no_grad():
            old_value = _critic_values(self.critic, vector_obs).reshape_as(
                batch["reward"]
            )
            target = (old_value + advantages).reshape(-1)
        losses: list[float] = []
        for _ in range(epochs):
            permutation = torch.randperm(target.shape[0], device=self.device)
            for start in range(0, target.shape[0], batch_size):
                ids = permutation[start : start + batch_size]
                mini = {key: value[ids] for key, value in vector_obs.items()}
                value = _critic_values(self.critic, mini)
                loss = F.mse_loss(value, target[ids])
                self.value_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.value_opt.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def _actor_boundary_smoothness(
        self,
        policy_batch: dict[str, torch.Tensor],
        *,
        advantage_class: int | None,
    ) -> torch.Tensor:
        """Train the committed-prefix path and penalize its first boundary."""
        chunk_size = int(self.actor.model.config.chunk_size)
        prefix_len = min(
            self.boundary_prefix_steps,
            chunk_size - 2,
            self.c,
        )
        if self.boundary_smoothness_weight <= 0.0 or prefix_len < 2:
            return self.actor.log_std.new_zeros(())
        with torch.no_grad():
            reference_chunk = self.ref_mean_fn(policy_batch)
        conditioned = self.actor.mean(
            policy_batch,
            prefix=reference_chunk,
            prefix_len=prefix_len,
            advantage_class=advantage_class,
        )
        return cross_chunk_acceleration_loss(
            conditioned,
            reference_chunk,
            prefix_len,
        )

    def recap_update(
        self,
        *,
        epochs: int = 2,
        batch_size: int = 64,
        positive_weight: float = 1.0,
    ) -> dict[str, float]:
        """Advantage-conditioned imitation on the mixed replay."""
        if len(self.replay) == 0:
            return {
                "recap_action_loss": 0.0,
                "recap_behavior_loss": 0.0,
                "recap_positive_fraction": 0.0,
                "recap_smoothness_loss": 0.0,
                "recap_boundary_smoothness_loss": 0.0,
            }
        losses: list[float] = []
        anchors: list[float] = []
        positive_fractions: list[float] = []
        grad_norms: list[float] = []
        smoothness_losses: list[float] = []
        boundary_losses: list[float] = []
        for _ in range(epochs):
            batch = self.replay.sample(batch_size, self.rng)
            replay_obs = _augment_raw_obs(
                batch["obs"],
                self.image_augment,
            )
            policy_batch = _conditioned_policy_batch(
                replay_obs,
                device=self.device,
                condition_on_progress=self.condition_on_progress,
                progress_head=self.progress_head,
                use_predicted_progress=self.use_predicted_progress,
            )
            labels = batch["advantage_class"].to(self.device)
            actions = batch["actions"].to(self.device)

            predicted = self.actor.mean(policy_batch, advantage_class=labels)[
                :, : self.c
            ]
            weights = torch.ones_like(labels, dtype=predicted.dtype)
            weights = torch.where(
                labels == self.actor.positive_advantage_class,
                weights * positive_weight,
                weights,
            )
            per_sample = (predicted - actions).pow(2).mean(dim=(-1, -2))
            action_loss = (per_sample * weights).mean()

            with torch.no_grad():
                reference = self.ref_mean_fn(policy_batch)[:, : self.c]
            behavior_loss = self.actor.trust_region_loss(
                predicted,
                reference,
            )
            smoothness = chunk_smoothness_loss(predicted)
            boundary_smoothness = self._actor_boundary_smoothness(
                policy_batch,
                advantage_class=labels,
            )
            loss = (
                action_loss
                + self.behavior_loss_weight * behavior_loss
                + self.smoothness_loss_weight * smoothness
                + self.boundary_smoothness_weight * boundary_smoothness
            )

            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norms.append(
                float(nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0).item())
            )
            self.actor_opt.step()
            losses.append(float(loss.item()))
            anchors.append(float(behavior_loss.item()))
            smoothness_losses.append(float(smoothness.detach().item()))
            boundary_losses.append(
                float(boundary_smoothness.detach().item())
            )
            positive_fractions.append(
                float(
                    (labels == self.actor.positive_advantage_class).float().mean().item()
                )
            )
        return {
            "recap_action_loss": float(np.mean(losses)),
            "recap_behavior_loss": float(np.mean(anchors)),
            "recap_positive_fraction": float(np.mean(positive_fractions)),
            "recap_grad_norm": float(np.mean(grad_norms)),
            "recap_smoothness_loss": float(np.mean(smoothness_losses)),
            "recap_boundary_smoothness_loss": float(
                np.mean(boundary_losses)
            ),
        }

    def collect_groups(
        self,
        group_size: int = 4,
        rollout_chunks: int = 1,
    ) -> dict[str, Any]:
        """Sample candidates from identical frozen environment snapshots."""
        if group_size < 2:
            raise ValueError("GRPO requires group_size >= 2")
        if rollout_chunks != 1:
            raise NotImplementedError(
                "GRPO credit assignment currently supports exactly one action "
                "chunk per group; rollout_chunks > 1 previously assigned "
                "multi-chunk rewards only to the first chunk log-prob."
            )

        self.env.reset_done()
        snapshot = self.env.snapshot()
        base_obs_np = self.env.observe_batch()
        base_obs_raw = _augment_raw_obs(
            _obs_numpy_to_raw(base_obs_np, self.device),
            self.image_augment,
        )
        base_raw = _resolve_progress_obs(
            base_obs_raw,
            device=self.device,
            progress_head=self.progress_head,
            use_predicted_progress=self.use_predicted_progress,
        )
        policy_batch = raw_obs_to_policy_batch(
            base_raw,
            device=self.device,
            condition_on_progress=self.condition_on_progress,
        )

        all_actions: list[torch.Tensor] = []
        all_logp: list[torch.Tensor] = []
        all_reward: list[torch.Tensor] = []
        all_progress_reward: list[torch.Tensor] = []
        all_success_reward: list[torch.Tensor] = []
        all_cost_reward: list[torch.Tensor] = []
        all_success: list[torch.Tensor] = []
        all_next_vec: list[dict[str, torch.Tensor]] = []
        all_done: list[torch.Tensor] = []
        try:
            for _ in range(group_size):
                self.env.restore(snapshot)
                reward_sum = np.zeros(self.env.n, dtype=np.float32)
                progress_reward_sum = np.zeros(self.env.n, dtype=np.float32)
                success_reward_sum = np.zeros(self.env.n, dtype=np.float32)
                cost_reward_sum = np.zeros(self.env.n, dtype=np.float32)
                success_any = np.zeros(self.env.n, dtype=bool)
                done_any = np.zeros(self.env.n, dtype=bool)
                with torch.no_grad():
                    chunks, logp = self.actor.sample(
                        policy_batch,
                        self.c,
                        advantage_class=self.actor.positive_advantage_class,
                    )
                raw_actions = unscale_actions(chunks)
                for k in range(self.c):
                    _, reward, done, info = self.env.step(
                        raw_actions[:, k].cpu().numpy()
                    )
                    reward_sum += reward
                    progress_reward_sum += info["reward_progress_component"]
                    success_reward_sum += info["reward_success_component"]
                    cost_reward_sum += (
                        info["reward_time_component"]
                        + info["reward_jerk_component"]
                        + info["reward_motion_component"]
                    )
                    success_any |= info["success"] > 0.5
                    done_any |= done
                final_vec = _vector_obs(
                    self.env,
                    self.device,
                    progress_head=self.progress_head,
                    use_predicted_progress=self.use_predicted_progress,
                    image_augment=self.image_augment,
                )
                all_actions.append(chunks.detach())
                all_logp.append(logp.detach())
                all_reward.append(torch.from_numpy(reward_sum).to(self.device))
                all_progress_reward.append(
                    torch.from_numpy(progress_reward_sum).to(self.device)
                )
                all_success_reward.append(
                    torch.from_numpy(success_reward_sum).to(self.device)
                )
                all_cost_reward.append(
                    torch.from_numpy(cost_reward_sum).to(self.device)
                )
                all_success.append(
                    torch.from_numpy(success_any).to(self.device)
                )
                all_next_vec.append(final_vec)
                all_done.append(torch.from_numpy(done_any).to(self.device))
        finally:
            self.env.restore(snapshot)

        group_obs = {
            key: value.unsqueeze(1).expand(
                -1,
                group_size,
                *value.shape[1:],
            )
            for key, value in base_raw.items()
        }
        next_obs = {
            key: torch.stack([item[key] for item in all_next_vec], dim=1)
            for key in all_next_vec[0]
        }
        return {
            "obs": group_obs,
            "actions": torch.stack(all_actions, dim=1),
            "logp": torch.stack(all_logp, dim=1),
            "reward": torch.stack(all_reward, dim=1),
            "progress_reward": torch.stack(all_progress_reward, dim=1),
            "success_reward": torch.stack(all_success_reward, dim=1),
            "cost_reward": torch.stack(all_cost_reward, dim=1),
            "success": torch.stack(all_success, dim=1),
            "next_obs": next_obs,
            "done": torch.stack(all_done, dim=1),
        }

    def collect_episode_groups(
        self,
        group_size: int = 4,
    ) -> dict[str, Any]:
        """Run complete candidate episodes and flatten all trajectory chunks."""
        if group_size < 2:
            raise ValueError("GRPO requires group_size >= 2")
        self.env.reset_done()
        snapshot = self.env.snapshot()
        base_obs_np = self.env.observe_batch()
        base_obs_raw = _augment_raw_obs(
            _obs_numpy_to_raw(base_obs_np, self.device),
            self.image_augment,
        )
        base_raw = _resolve_progress_obs(
            base_obs_raw,
            device=self.device,
            progress_head=self.progress_head,
            use_predicted_progress=self.use_predicted_progress,
        )
        max_remaining_steps = max(
            1,
            max(
                int(env.cfg.max_steps) - int(self.env.t[i])
                for i, env in enumerate(self.env.envs)
            ),
        )
        max_chunks = (max_remaining_steps + self.c - 1) // self.c + 1

        returns = np.zeros((self.env.n, group_size), dtype=np.float32)
        progress_returns = np.zeros_like(returns)
        success_returns = np.zeros_like(returns)
        cost_returns = np.zeros_like(returns)
        episode_success = np.zeros((self.env.n, group_size), dtype=bool)

        obs_rows: dict[str, list[torch.Tensor]] = {}
        action_rows: list[torch.Tensor] = []
        logp_rows: list[torch.Tensor] = []
        reward_rows: list[torch.Tensor] = []
        done_rows: list[torch.Tensor] = []
        env_indices: list[int] = []
        candidate_indices: list[int] = []

        try:
            for candidate in range(group_size):
                self.env.restore(snapshot)
                obs_raw = base_raw
                candidate_return = np.zeros(self.env.n, dtype=np.float32)
                candidate_progress = np.zeros(self.env.n, dtype=np.float32)
                candidate_success = np.zeros(self.env.n, dtype=np.float32)
                candidate_cost = np.zeros(self.env.n, dtype=np.float32)
                candidate_success_event = np.zeros(self.env.n, dtype=bool)

                for _ in range(max_chunks):
                    active = ~self.env.done
                    if not bool(active.any()):
                        break
                    policy_batch = raw_obs_to_policy_batch(
                        obs_raw,
                        device=self.device,
                        condition_on_progress=self.condition_on_progress,
                    )
                    with torch.no_grad():
                        chunks, logp = self.actor.sample(
                            policy_batch,
                            self.c,
                            advantage_class=self.actor.positive_advantage_class,
                        )
                    raw_actions = unscale_actions(chunks)
                    chunk_rewards = np.zeros(self.env.n, dtype=np.float32)
                    chunk_progress = np.zeros(self.env.n, dtype=np.float32)
                    chunk_success_reward = np.zeros(
                        self.env.n,
                        dtype=np.float32,
                    )
                    chunk_cost = np.zeros(self.env.n, dtype=np.float32)
                    chunk_done = np.zeros(self.env.n, dtype=bool)
                    chunk_success = np.zeros(self.env.n, dtype=bool)
                    for k in range(self.c):
                        _, reward, done, info = self.env.step(
                            raw_actions[:, k].cpu().numpy()
                        )
                        chunk_rewards += reward
                        chunk_progress += info["reward_progress_component"]
                        chunk_success_reward += info["reward_success_component"]
                        chunk_cost += (
                            info["reward_time_component"]
                            + info["reward_jerk_component"]
                            + info["reward_motion_component"]
                        )
                        chunk_done |= done
                        chunk_success |= info["success"] > 0.5

                    active_indices = np.flatnonzero(active)
                    for env_index in active_indices.tolist():
                        for key, value in obs_raw.items():
                            obs_rows.setdefault(key, []).append(value[env_index])
                        action_rows.append(chunks[env_index].detach())
                        logp_rows.append(logp[env_index].detach())
                        reward_rows.append(
                            torch.tensor(
                                chunk_rewards[env_index],
                                device=self.device,
                                dtype=torch.float32,
                            )
                        )
                        done_rows.append(
                            torch.tensor(
                                chunk_done[env_index],
                                device=self.device,
                                dtype=torch.bool,
                            )
                        )
                        env_indices.append(env_index)
                        candidate_indices.append(candidate)

                    candidate_return[active] += chunk_rewards[active]
                    candidate_progress[active] += chunk_progress[active]
                    candidate_success[active] += chunk_success_reward[active]
                    candidate_cost[active] += chunk_cost[active]
                    candidate_success_event[active] |= chunk_success[active]
                    if bool(self.env.done.all()):
                        break
                    obs_raw = _resolve_progress_obs(
                        _augment_raw_obs(
                            _obs_numpy_to_raw(
                                self.env.observe_batch(),
                                self.device,
                            ),
                            self.image_augment,
                        ),
                        device=self.device,
                        progress_head=self.progress_head,
                        use_predicted_progress=self.use_predicted_progress,
                    )

                returns[:, candidate] = candidate_return
                progress_returns[:, candidate] = candidate_progress
                success_returns[:, candidate] = candidate_success
                cost_returns[:, candidate] = candidate_cost
                episode_success[:, candidate] = candidate_success_event
        finally:
            self.env.restore(snapshot)

        return_t = torch.from_numpy(returns).to(self.device)
        group_adv = group_relative_advantages(return_t, group_size)
        row_advantages = torch.stack(
            [
                group_adv[env_index, candidate_index]
                for env_index, candidate_index in zip(
                    env_indices,
                    candidate_indices,
                )
            ]
        )
        return {
            "obs": {
                key: torch.stack(values)
                for key, values in obs_rows.items()
            },
            "actions": torch.stack(action_rows),
            "logp": torch.stack(logp_rows),
            "row_reward": torch.stack(reward_rows),
            "row_done": torch.stack(done_rows),
            "row_advantages": row_advantages,
            "row_env_index": torch.tensor(
                env_indices,
                device=self.device,
                dtype=torch.long,
            ),
            "row_candidate_index": torch.tensor(
                candidate_indices,
                device=self.device,
                dtype=torch.long,
            ),
            "reward": return_t,
            "return": return_t,
            "progress_reward": torch.from_numpy(progress_returns).to(
                self.device
            ),
            "success_reward": torch.from_numpy(success_returns).to(
                self.device
            ),
            "cost_reward": torch.from_numpy(cost_returns).to(self.device),
            "success": torch.from_numpy(episode_success).to(self.device),
        }

    def grpo_update(
        self,
        groups: dict[str, Any],
        *,
        group_size: int,
        epochs: int = 2,
        batch_size: int = 64,
    ) -> dict[str, float]:
        group_adv = group_relative_advantages(groups["reward"], group_size)
        group_rewards = groups["reward"].float()
        group_total_var = group_rewards.var(dim=1, unbiased=False)
        task_var = (
            groups["progress_reward"].float().var(dim=1, unbiased=False)
            + groups["success_reward"].float().var(dim=1, unbiased=False)
        )
        task_signal_ratio = (
            task_var / (group_total_var + 1e-8)
        ).clamp(0.0, 1.0).mean()
        active_groups = task_var > 1e-8
        if self.task_signal_gate:
            # Cost-only groups contain no evidence that a candidate improved
            # progress or success; do not turn their relative jerk/time noise
            # into a policy gradient.
            group_adv = group_adv * active_groups[:, None].to(group_adv.dtype)
        active_fraction = active_groups.float().mean()
        active_task_ratio = (
            (task_var[active_groups] / (group_total_var[active_groups] + 1e-8))
            .clamp(0.0, 1.0)
            .mean()
            if bool(active_groups.any())
            else torch.zeros((), device=task_var.device)
        )
        row_trajectory_mode = "row_advantages" in groups
        obs = groups["obs"] if row_trajectory_mode else _flatten_obs(groups["obs"])
        actions = groups["actions"].reshape(-1, self.c, ACTION_DIM)
        old_logp = groups["logp"].reshape(-1)
        advantages = (
            groups["row_advantages"].reshape(-1)
            if row_trajectory_mode
            else group_adv.reshape(-1)
        )
        if row_trajectory_mode and self.task_signal_gate:
            advantages = advantages * active_groups[
                groups["row_env_index"]
            ].to(advantages.dtype)
        total = advantages.shape[0]

        losses: list[float] = []
        clipped_fractions: list[float] = []
        behavior_losses: list[float] = []
        ratios: list[float] = []
        grad_norms: list[float] = []
        smooth_losses: list[float] = []
        boundary_losses: list[float] = []
        for _ in range(epochs):
            permutation = torch.randperm(total, device=self.device)
            for start in range(0, total, batch_size):
                ids = permutation[start : start + batch_size]
                raw_mini = {key: value[ids] for key, value in obs.items()}
                policy_batch = _conditioned_policy_batch(
                    raw_mini,
                    device=self.device,
                    condition_on_progress=self.condition_on_progress,
                    progress_head=self.progress_head,
                    use_predicted_progress=self.use_predicted_progress,
                )
                new_logp = self.actor.log_prob(
                    policy_batch,
                    actions[ids],
                    advantage_class=self.actor.positive_advantage_class,
                )
                with torch.no_grad():
                    ratio = torch.exp(new_logp - old_logp[ids])
                    ratios.append(float(ratio.mean().item()))
                policy_loss, clipped = grpo_surrogate_loss(
                    new_logp,
                    old_logp[ids],
                    advantages[ids],
                    self.clip_eps,
                )
                with torch.no_grad():
                    reference = self.ref_mean_fn(policy_batch)[:, : self.c]
                conditioned_mean = self.actor.mean(
                    policy_batch,
                    advantage_class=self.actor.positive_advantage_class,
                )[:, : self.c]
                behavior_loss = self.actor.trust_region_loss(
                    conditioned_mean,
                    reference,
                )
                smoothness = chunk_smoothness_loss(conditioned_mean)
                boundary_smoothness = self._actor_boundary_smoothness(
                    policy_batch,
                    advantage_class=self.actor.positive_advantage_class,
                )
                loss = (
                    policy_loss
                    + self.behavior_loss_weight * behavior_loss
                    + self.smoothness_loss_weight * smoothness
                    + self.boundary_smoothness_weight * boundary_smoothness
                )

                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norms.append(
                    float(
                        nn.utils.clip_grad_norm_(
                            self.actor.parameters(), 1.0
                        ).item()
                    )
                )
                self.actor_opt.step()
                losses.append(float(policy_loss.item()))
                clipped_fractions.append(float(clipped.item()))
                behavior_losses.append(float(behavior_loss.item()))
                smooth_losses.append(float(smoothness.detach().item()))
                boundary_losses.append(
                    float(boundary_smoothness.detach().item())
                )
        return {
            "grpo_policy_loss": float(np.mean(losses)),
            "grpo_clipped_fraction": float(np.mean(clipped_fractions)),
            "grpo_behavior_loss": float(np.mean(behavior_losses)),
            "grpo_group_reward_std": float(
                group_rewards.std(dim=1, unbiased=False).mean().item()
            ),
            "grpo_group_success_rate": float(
                groups["success"].float().mean().item()
            ),
            "grpo_group_progress_reward_std": float(
                groups["progress_reward"].float()
                .std(dim=1, unbiased=False)
                .mean()
                .item()
            ),
            "grpo_group_cost_reward_std": float(
                groups["cost_reward"].float()
                .std(dim=1, unbiased=False)
                .mean()
                .item()
            ),
            "grpo_group_task_signal_ratio": float(task_signal_ratio.item()),
            "grpo_task_active_group_fraction": float(active_fraction.item()),
            "grpo_active_task_signal_ratio": float(active_task_ratio.item()),
            "grpo_ratio_mean": float(np.mean(ratios)),
            "grpo_advantage_abs_mean": float(advantages.abs().mean().item()),
            "grpo_actor_std": float(self.actor._std().mean().item()),
            "grpo_grad_norm": float(np.mean(grad_norms)),
            "grpo_smoothness_loss": float(np.mean(smooth_losses)),
            "grpo_boundary_smoothness_loss": float(
                np.mean(boundary_losses)
            ),
        }

    def train_step(
        self,
        *,
        value_epochs: int = 12,
        value_batch_size: int = 64,
        recap_epochs: int = 2,
        recap_batch_size: int = 64,
        grpo_epochs: int = 2,
        group_size: int = 4,
        group_rollout_chunks: int = 1,
        positive_weight: float = 1.0,
        use_recap: bool = True,
        use_grpo: bool = True,
    ) -> dict[str, float]:
        batch = self.collect()
        initial_advantage = self.advantages(batch)
        value_loss = self.update_value(
            batch,
            initial_advantage,
            epochs=value_epochs,
            batch_size=value_batch_size,
        )
        # Recompute advantages with the updated critic before assigning RECAP
        # negative/neutral/positive labels.
        advantage = self.advantages(batch)
        labels = classify_advantages(advantage)
        self.replay.add_batch(batch, labels, source_id=1)

        stats: dict[str, float] = {
            "mean_reward": float(batch["reward"].mean().item()),
            "value_loss": float(value_loss),
            "neutral_fraction": float(
                (labels == self.actor.neutral_advantage_class).float().mean().item()
            ),
            "positive_fraction": float(
                (labels == self.actor.positive_advantage_class).float().mean().item()
            ),
            "negative_fraction": float((labels == 0).float().mean().item()),
            "recap_action_loss": 0.0,
            "recap_behavior_loss": 0.0,
            "recap_positive_fraction": 0.0,
            "grpo_policy_loss": 0.0,
            "grpo_clipped_fraction": 0.0,
            "grpo_behavior_loss": 0.0,
            "recap_smoothness_loss": 0.0,
            "grpo_smoothness_loss": 0.0,
        }
        if use_recap:
            stats.update(
                self.recap_update(
                    epochs=recap_epochs,
                    batch_size=recap_batch_size,
                    positive_weight=positive_weight,
                )
            )
        if use_grpo:
            if self.full_episode_groups:
                groups = self.collect_episode_groups(group_size=group_size)
                row_labels = classify_advantages(groups["row_advantages"])
                self.replay.add_episode_batch(groups, row_labels, source_id=2)
            else:
                groups = self.collect_groups(
                    group_size=group_size,
                    rollout_chunks=group_rollout_chunks,
                )
                group_adv = group_relative_advantages(
                    groups["reward"],
                    group_size,
                )
                group_labels = classify_advantages(group_adv)
                self.replay.add_group_batch(groups, group_labels, source_id=2)
            stats.update(
                self.grpo_update(
                    groups,
                    group_size=group_size,
                    epochs=grpo_epochs,
                    batch_size=recap_batch_size,
                )
            )
            if self.full_episode_groups:
                stats["grpo_full_episode_chunks"] = float(
                    groups["actions"].shape[0]
                )
        stats["train_success_rate"] = float(self.env.success_rate)
        stats["episodes"] = float(self.env.episodes)
        return stats
