"""RECAP-style advantage conditioning plus GRPO refinement for ACT-RL.

The implementation keeps two learning signals separate:

* RECAP learns a state-value function from deployment/rollout outcomes and
  conditions the ACT chunk policy on normalized advantage classes.
* GRPO samples several candidate chunks from the same frozen environment
  snapshot, normalizes their rewards within each group, and applies a clipped
  policy-ratio update.

The actor must expose a Gaussian action-chunk policy.  In particular, GRPO is
only enabled when ``log_prob`` is meaningful; a deterministic ACT decoder
without a stochastic action head should not pretend to have a policy ratio.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .rl import Critic, GaussianChunkActor


class AdvantageConditionedChunkActor(GaussianChunkActor):
    """Gaussian chunk actor with an optional advantage-class embedding.

    Class ``0`` is negative advantage, class ``1`` is neutral, and the final
    class is positive advantage by default.  Passing
    ``advantage_class=None`` preserves the original ACT-RL behavior.
    """

    def __init__(
        self,
        act: nn.Module,
        init_std: float = 0.05,
        ref_mean_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        max_deviation: float | None = None,
        num_advantage_classes: int = 3,
    ):
        super().__init__(
            act=act,
            init_std=init_std,
            ref_mean_fn=ref_mean_fn,
            max_deviation=max_deviation,
        )
        if num_advantage_classes < 3:
            raise ValueError("num_advantage_classes must include negative, neutral and positive")
        self.num_advantage_classes = num_advantage_classes
        self.advantage_embedding = nn.Embedding(num_advantage_classes, self.hidden_dim)
        nn.init.zeros_(self.advantage_embedding.weight)

    @property
    def neutral_advantage_class(self) -> int:
        return (self.num_advantage_classes - 1) // 2

    @property
    def positive_advantage_class(self) -> int:
        return self.num_advantage_classes - 1

    def _class_tensor(
        self,
        advantage_class: int | torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if advantage_class is None:
            return None
        cls = torch.as_tensor(advantage_class, device=device, dtype=torch.long)
        if cls.ndim == 0:
            cls = cls.expand(batch_size)
        if cls.ndim != 1 or cls.shape[0] != batch_size:
            raise ValueError("advantage_class must be scalar or have shape [batch]")
        return cls.clamp(0, self.num_advantage_classes - 1)

    def mean(
        self,
        obs: torch.Tensor,
        advantage_class: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_obs = self.obs_net(obs)
        cls = self._class_tensor(advantage_class, obs.shape[0], obs.device)
        if cls is not None:
            h_obs = h_obs + self.advantage_embedding(cls)
        z = torch.zeros(obs.shape[0], self.latent_dim, device=obs.device)
        cond = self.cond_proj(torch.cat([h_obs, z], dim=-1))
        queries = self.step_emb.unsqueeze(0) + cond.unsqueeze(1)
        out = self.dec(queries)
        actions = self.head(out)
        if self.ref_mean_fn is not None and self.max_deviation is not None:
            with torch.no_grad():
                reference = self.ref_mean_fn(obs)
            actions = reference + (actions - reference).clamp(
                -self.max_deviation, self.max_deviation
            )
        return actions

    def sample(
        self,
        obs: torch.Tensor,
        c: int,
        advantage_class: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean(obs, advantage_class)[:, :c]
        std = self.log_std.exp().clamp(min=1e-3, max=1.0)
        dist = Normal(mean, std)
        sample = dist.rsample()
        logp = dist.log_prob(sample).sum(dim=(-1, -2))
        return sample, logp

    def log_prob(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        advantage_class: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        mean = self.mean(obs, advantage_class)[:, : action.shape[1]]
        std = self.log_std.exp().clamp(min=1e-3, max=1.0)
        return Normal(mean, std).log_prob(action).sum(dim=(-1, -2))


def classify_advantages(
    advantages: torch.Tensor,
    *,
    positive_threshold: float = 0.25,
    negative_threshold: float = -0.25,
    normalize: bool = True,
) -> torch.Tensor:
    """Map continuous advantages to negative/neutral/positive class indices."""
    adv = advantages.detach().float()
    if normalize:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    labels = torch.ones_like(adv, dtype=torch.long)
    labels = torch.where(adv >= positive_threshold, 2, labels)
    labels = torch.where(adv <= negative_threshold, 0, labels)
    return labels


def group_relative_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Normalize rewards inside each GRPO group.

    ``rewards`` may be ``[groups, group_size]`` or a flattened concatenation.
    A uniform group produces zero advantage and therefore no policy update.
    """
    if group_size < 2:
        raise ValueError("GRPO requires group_size >= 2")
    flat = rewards.reshape(-1)
    if flat.numel() % group_size:
        raise ValueError("rewards must contain a whole number of groups")
    groups = flat.reshape(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True, unbiased=False)
    return ((groups - mean) / (std + 1e-8)).reshape_as(rewards)


def grpo_surrogate_loss(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clipped GRPO objective and the clipped fraction for diagnostics."""
    ratio = torch.exp(new_log_prob - old_log_prob.detach())
    unclipped = ratio * advantages
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    clipped = clipped_ratio * advantages
    loss = -torch.minimum(unclipped, clipped).mean()
    clipped_fraction = (torch.abs(ratio - 1.0) > clip_epsilon).float().mean()
    return loss, clipped_fraction


class ChunkReplayBuffer:
    """Fixed-size replay for chunk-level RECAP transitions and GRPO groups."""

    def __init__(self, capacity: int = 100_000):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.rows: deque[dict[str, torch.Tensor]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.rows)

    def add_batch(
        self,
        batch: dict[str, torch.Tensor],
        advantage_class: torch.Tensor,
        *,
        source_id: int = 0,
    ) -> None:
        """Add a ``[T, N, ...]`` chunk-rollout batch."""
        steps, envs = batch["reward"].shape
        labels = advantage_class.reshape(steps, envs)
        for t in range(steps):
            for n in range(envs):
                self.rows.append(
                    {
                        "obs": batch["obs"][t, n].detach().cpu(),
                        "actions": batch["actions"][t, n].detach().cpu(),
                        "reward": batch["reward"][t, n].detach().cpu(),
                        "next_obs": batch["next_obs"][t, n].detach().cpu(),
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
        source_id: int = 1,
    ) -> None:
        """Add a ``[G, candidates, ...]`` GRPO group batch."""
        group_count, candidates = groups["reward"].shape
        labels = advantage_class.reshape(group_count, candidates)
        for g in range(group_count):
            for i in range(candidates):
                self.rows.append(
                    {
                        "obs": groups["obs"][g, i].detach().cpu(),
                        "actions": groups["actions"][g, i].detach().cpu(),
                        "reward": groups["reward"][g, i].detach().cpu(),
                        "next_obs": groups["next_obs"][g, i].detach().cpu(),
                        "done": groups["done"][g, i].detach().cpu(),
                        "advantage_class": labels[g, i].detach().cpu(),
                        "source_id": torch.tensor(source_id, dtype=torch.long),
                    }
                )

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self.rows:
            raise ValueError("cannot sample from an empty replay buffer")
        count = min(batch_size, len(self.rows))
        indices = torch.randint(len(self.rows), (count,), generator=generator)
        rows = [self.rows[int(i)] for i in indices]
        return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}


class RecapGRPOTrainer:
    """Combine RECAP value/advantage learning with optional GRPO refinement."""

    def __init__(
        self,
        *,
        actor: AdvantageConditionedChunkActor,
        env: Any,
        ref_mean_fn: Callable[[torch.Tensor], torch.Tensor],
        critic_obs_dim: int,
        device: torch.device | str = "cpu",
        chunk_steps: int = 6,
        horizon: int = 16,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        actor_lr: float = 1e-5,
        value_lr: float = 3e-4,
        behavior_loss_weight: float = 0.5,
        replay_capacity: int = 100_000,
        critic_hidden: int = 128,
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        # Policy-ratio estimates must be reproducible for the same observation.
        # Eval mode disables dropout but keeps parameters trainable.
        self.actor.eval()
        self.env = env
        self.ref_mean_fn = ref_mean_fn
        self.c = chunk_steps
        self.horizon = horizon
        self.gamma = gamma
        self.lam = gae_lambda
        self.clip_eps = clip_eps
        self.behavior_loss_weight = behavior_loss_weight
        self.critic = Critic(critic_obs_dim, hidden=critic_hidden).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=value_lr)
        self.replay = ChunkReplayBuffer(replay_capacity)
        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(0)

    def collect(self) -> dict[str, torch.Tensor]:
        """Collect ordinary chunk-level transitions for value/RECAP learning."""
        self.env.reset_done()
        observations: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        log_probs: list[torch.Tensor] = []
        rewards: list[torch.Tensor] = []
        next_observations: list[torch.Tensor] = []
        dones: list[torch.Tensor] = []
        progresses: list[np.ndarray] = []

        for _ in range(self.horizon):
            obs_np = self.env.observe()
            obs = torch.from_numpy(obs_np).float().to(self.device)
            with torch.no_grad():
                chunk, log_prob = self.actor.sample(
                    obs,
                    self.c,
                    self.actor.neutral_advantage_class,
                )
            chunk_np = chunk.detach().cpu().numpy()
            chunk_reward = np.zeros(self.env.n, dtype=np.float32)
            final_progress = np.zeros(self.env.n, dtype=np.float32)
            for k in range(self.c):
                next_obs, reward, done, info = self.env.step(chunk_np[:, k])
                chunk_reward += reward
                if "progress" in info:
                    final_progress = np.asarray(info["progress"], dtype=np.float32)
            observations.append(obs)
            actions.append(chunk.detach())
            log_probs.append(log_prob.detach())
            rewards.append(torch.from_numpy(chunk_reward).float().to(self.device))
            next_observations.append(
                torch.from_numpy(next_obs).float().to(self.device)
            )
            dones.append(torch.from_numpy(done).bool().to(self.device))
            progresses.append(final_progress)
            self.env.reset_done()

        return {
            "obs": torch.stack(observations),
            "actions": torch.stack(actions),
            "logp": torch.stack(log_probs),
            "reward": torch.stack(rewards),
            "next_obs": torch.stack(next_observations),
            "done": torch.stack(dones),
            "progress": torch.from_numpy(np.stack(progresses)).to(self.device),
        }

    def advantages(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Generalized advantage estimates at chunk boundaries."""
        with torch.no_grad():
            value = self.critic(batch["obs"])
            next_value = self.critic(batch["next_obs"])
        advantages = torch.zeros_like(batch["reward"])
        running = torch.zeros(self.env.n, device=self.device)
        gamma_chunk = self.gamma ** self.c
        for t in reversed(range(batch["reward"].shape[0])):
            not_done = 1.0 - batch["done"][t].float()
            delta = (
                batch["reward"][t]
                + gamma_chunk * next_value[t] * not_done
                - value[t]
            )
            running = delta + gamma_chunk * self.lam * not_done * running
            advantages[t] = running
        return advantages

    def update_value(
        self,
        batch: dict[str, torch.Tensor],
        advantages: torch.Tensor,
        *,
        epochs: int = 1,
        batch_size: int = 256,
    ) -> float:
        with torch.no_grad():
            old_value = self.critic(batch["obs"])
            target = old_value + advantages
        obs = batch["obs"].reshape(-1, batch["obs"].shape[-1])
        target = target.reshape(-1)
        losses: list[float] = []
        for _ in range(epochs):
            permutation = torch.randperm(obs.shape[0], device=self.device)
            for start in range(0, obs.shape[0], batch_size):
                idx = permutation[start : start + batch_size]
                value = self.critic(obs[idx])
                loss = nn.functional.mse_loss(value, target[idx])
                self.value_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.value_opt.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses))

    def ingest_batch(
        self,
        batch: dict[str, torch.Tensor],
        *,
        source_id: int = 0,
    ) -> torch.Tensor:
        """Add demonstration, correction or rollout data to the RECAP replay.

        ``source_id`` is caller-defined metadata (for example 0=demonstration,
        1=autonomous rollout, 2=human correction).
        """
        advantages = self.advantages(batch)
        labels = classify_advantages(advantages)
        self.replay.add_batch(batch, labels, source_id=source_id)
        return labels

    def add_demonstrations(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        *,
        advantage_class: int | None = None,
        source_id: int = 0,
    ) -> int:
        """Seed the replay with expert demonstrations.

        Demonstrations have no environment reward, so they are labelled by
        default with the positive advantage class instead of running the
        advantage classifier on missing rewards.  Actions are truncated to the
        actor's chunk length so replay rows stay shape-compatible with
        on-policy rollouts.
        """
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        act_t = torch.as_tensor(actions, dtype=torch.float32)
        if obs_t.ndim != 2 or act_t.ndim != 3:
            raise ValueError(
                "expected obs [N, obs_dim] and actions [N, chunk, action_dim]"
            )
        if act_t.shape[0] != obs_t.shape[0]:
            raise ValueError("obs and actions must contain the same number of samples")
        count = obs_t.shape[0]
        act_t = act_t[:, : self.c]
        label = (
            self.actor.positive_advantage_class
            if advantage_class is None
            else int(advantage_class)
        )
        labels = torch.full((1, count), label, dtype=torch.long)
        self.replay.add_batch(
            {
                "obs": obs_t.unsqueeze(0),
                "actions": act_t.unsqueeze(0),
                "reward": torch.zeros(1, count),
                "next_obs": obs_t.unsqueeze(0),
                "done": torch.zeros(1, count, dtype=torch.bool),
            },
            labels,
            source_id=source_id,
        )
        return count

    def recap_update(
        self,
        *,
        epochs: int = 1,
        batch_size: int = 256,
        positive_weight: float = 1.0,
    ) -> dict[str, float]:
        """Advantage-conditioned ACT imitation on the mixed replay."""
        if len(self.replay) == 0:
            return {
                "recap_action_loss": 0.0,
                "recap_behavior_loss": 0.0,
                "recap_positive_fraction": 0.0,
            }
        losses: list[float] = []
        anchors: list[float] = []
        positive_fractions: list[float] = []
        grad_norms: list[float] = []
        for _ in range(epochs):
            batch = self.replay.sample(batch_size, self.rng)
            obs = batch["obs"].to(self.device)
            actions = batch["actions"].to(self.device)
            labels = batch["advantage_class"].to(self.device)
            with torch.no_grad():
                reference = self.ref_mean_fn(obs)[:, : actions.shape[1]]

            predicted = self.actor.mean(obs, labels)[:, : actions.shape[1]]
            sample_weight = torch.ones_like(labels, dtype=predicted.dtype)
            sample_weight = torch.where(
                labels == self.actor.positive_advantage_class,
                sample_weight * positive_weight,
                sample_weight,
            )
            per_sample = (predicted - actions).pow(2).mean(dim=(-1, -2))
            action_loss = (per_sample * sample_weight).mean()

            unconditioned = self.actor.mean(obs, None)[:, : actions.shape[1]]
            behavior_loss = nn.functional.mse_loss(unconditioned, reference)
            loss = action_loss + self.behavior_loss_weight * behavior_loss
            self.actor_opt.zero_grad()
            loss.backward()
            grad_norms.append(
                float(nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0).item())
            )
            self.actor_opt.step()
            losses.append(float(loss.item()))
            anchors.append(float(behavior_loss.item()))
            positive_fractions.append(
                float((labels == self.actor.positive_advantage_class).float().mean().item())
            )
        return {
            "recap_action_loss": float(np.mean(losses)),
            "recap_behavior_loss": float(np.mean(anchors)),
            "recap_positive_fraction": float(np.mean(positive_fractions)),
            "recap_grad_norm": float(np.mean(grad_norms)),
        }

    def collect_groups(self, group_size: int = 4, rollout_chunks: int = 1) -> dict[str, torch.Tensor]:
        """Sample candidate chunks from identical environment snapshots.

        ``rollout_chunks`` extends each candidate beyond its first chunk and
        sums the rewards, giving GRPO a less noisy group-relative return.  Only
        the first chunk's action/log-prob pair enters the policy-ratio update.
        """
        if not hasattr(self.env, "snapshot") or not hasattr(self.env, "restore"):
            raise TypeError("GRPO group collection requires env.snapshot()/restore()")
        if group_size < 2:
            raise ValueError("group_size must be at least 2")
        if rollout_chunks < 1:
            raise ValueError("rollout_chunks must be at least 1")

        self.env.reset_done()
        snapshot = self.env.snapshot()
        base_obs_np = self.env.observe()
        base_count = base_obs_np.shape[0]
        all_actions: list[torch.Tensor] = []
        all_log_probs: list[torch.Tensor] = []
        all_rewards: list[torch.Tensor] = []
        all_next_obs: list[torch.Tensor] = []
        all_done: list[torch.Tensor] = []
        try:
            for _ in range(group_size):
                self.env.restore(snapshot)
                obs = torch.from_numpy(base_obs_np).float().to(self.device)
                reward_sum = np.zeros(base_count, dtype=np.float32)
                done_any = np.zeros(base_count, dtype=bool)
                first_actions: torch.Tensor | None = None
                first_log_probs: torch.Tensor | None = None
                next_obs = base_obs_np
                for stage in range(rollout_chunks):
                    with torch.no_grad():
                        chunks, log_probs = self.actor.sample(
                            obs,
                            self.c,
                            self.actor.positive_advantage_class,
                        )
                    if stage == 0:
                        first_actions = chunks.detach()
                        first_log_probs = log_probs.detach()
                    chunk_np = chunks.detach().cpu().numpy()
                    for k in range(self.c):
                        next_obs, reward, done, _ = self.env.step(chunk_np[:, k])
                        reward_sum += reward
                        done_any |= done
                    obs = torch.from_numpy(next_obs).float().to(self.device)
                    if np.all(done_any):
                        break
                all_actions.append(first_actions)
                all_log_probs.append(first_log_probs)
                all_rewards.append(torch.from_numpy(reward_sum).float().to(self.device))
                all_next_obs.append(torch.from_numpy(next_obs).float().to(self.device))
                all_done.append(torch.from_numpy(done_any).bool().to(self.device))
        finally:
            self.env.restore(snapshot)

        obs = torch.from_numpy(base_obs_np).float().to(self.device)
        return {
            "obs": obs.unsqueeze(1).expand(-1, group_size, -1),
            "actions": torch.stack(all_actions, dim=1),
            "logp": torch.stack(all_log_probs, dim=1),
            "reward": torch.stack(all_rewards, dim=1),
            "next_obs": torch.stack(all_next_obs, dim=1),
            "done": torch.stack(all_done, dim=1),
        }

    def grpo_update(
        self,
        groups: dict[str, torch.Tensor],
        *,
        group_size: int,
        epochs: int = 1,
        batch_size: int = 256,
    ) -> dict[str, float]:
        group_adv = group_relative_advantages(groups["reward"], group_size)
        obs = groups["obs"].reshape(-1, groups["obs"].shape[-1])
        actions = groups["actions"].reshape(-1, self.c, self.actor.action_dim)
        old_logp = groups["logp"].reshape(-1)
        advantages = group_adv.reshape(-1)
        losses: list[float] = []
        clipped_fractions: list[float] = []
        behavior_losses: list[float] = []
        ratios: list[float] = []
        advantage_abs: list[float] = []
        grad_norms: list[float] = []
        for _ in range(epochs):
            permutation = torch.randperm(obs.shape[0], device=self.device)
            for start in range(0, obs.shape[0], batch_size):
                idx = permutation[start : start + batch_size]
                new_logp = self.actor.log_prob(
                    obs[idx],
                    actions[idx],
                    self.actor.positive_advantage_class,
                )
                with torch.no_grad():
                    ratio = torch.exp(new_logp - old_logp[idx])
                    ratios.append(float(ratio.mean().item()))
                    advantage_abs.append(float(advantages[idx].abs().mean().item()))
                policy_loss, clipped = grpo_surrogate_loss(
                    new_logp,
                    old_logp[idx],
                    advantages[idx],
                    self.clip_eps,
                )
                with torch.no_grad():
                    reference = self.ref_mean_fn(obs[idx])[:, : self.c]
                mean = self.actor.mean(
                    obs[idx],
                    self.actor.neutral_advantage_class,
                )[:, : self.c]
                behavior_loss = nn.functional.mse_loss(mean, reference)
                loss = policy_loss + self.behavior_loss_weight * behavior_loss
                self.actor_opt.zero_grad()
                loss.backward()
                grad_norms.append(
                    float(nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0).item())
                )
                self.actor_opt.step()
                losses.append(float(policy_loss.item()))
                clipped_fractions.append(float(clipped.item()))
                behavior_losses.append(float(behavior_loss.item()))
        return {
            "grpo_policy_loss": float(np.mean(losses)),
            "grpo_clipped_fraction": float(np.mean(clipped_fractions)),
            "grpo_behavior_loss": float(np.mean(behavior_losses)),
            "grpo_group_reward_std": float(groups["reward"].std(dim=1).mean().item()),
            "grpo_ratio_mean": float(np.mean(ratios)),
            "grpo_advantage_abs_mean": float(np.mean(advantage_abs)),
            "grpo_actor_std": float(self.actor.log_std.exp().mean().item()),
            "grpo_grad_norm": float(np.mean(grad_norms)),
        }

    def train_step(
        self,
        *,
        value_epochs: int = 1,
        recap_epochs: int = 1,
        grpo_epochs: int = 1,
        batch_size: int = 256,
        group_size: int = 4,
        group_rollout_chunks: int = 1,
        use_recap: bool = True,
        use_grpo: bool = True,
    ) -> dict[str, float]:
        batch = self.collect()
        advantages = self.advantages(batch)
        stats = {
            "mean_reward": float(batch["reward"].mean().item()),
            "value_loss": self.update_value(
                batch,
                advantages,
                epochs=value_epochs,
                batch_size=batch_size,
            ),
        }
        labels = classify_advantages(advantages)
        self.replay.add_batch(batch, labels, source_id=1)
        stats["neutral_fraction"] = float(
            (labels == self.actor.neutral_advantage_class).float().mean().item()
        )

        if use_recap:
            stats.update(self.recap_update(epochs=recap_epochs, batch_size=batch_size))
        if use_grpo:
            groups = self.collect_groups(
                group_size=group_size,
                rollout_chunks=group_rollout_chunks,
            )
            group_adv = group_relative_advantages(groups["reward"], group_size)
            group_labels = classify_advantages(group_adv)
            self.replay.add_group_batch(groups, group_labels)
            stats.update(
                self.grpo_update(
                    groups,
                    group_size=group_size,
                    epochs=grpo_epochs,
                    batch_size=batch_size,
                )
            )
        return stats
