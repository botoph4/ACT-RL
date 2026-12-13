from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Numerical smoke tests for RECAP advantage conditioning and GRPO updates."""


import torch

from src.act_model import ACTVAE
from src.recap_grpo import (
    AdvantageConditionedChunkActor,
    ChunkReplayBuffer,
    RecapGRPOTrainer,
    classify_advantages,
    group_relative_advantages,
    grpo_surrogate_loss,
)
from src.rl import VectorizedEnv


def main() -> None:
    torch.manual_seed(0)
    obs_dim, action_dim, chunk = 7, 2, 4
    act = ACTVAE(
        obs_dim,
        action_dim,
        chunk,
        hidden_dim=32,
        latent_dim=4,
        num_layers=1,
        num_heads=4,
    )
    for parameter in act.parameters():
        parameter.requires_grad_(False)

    def reference(obs: torch.Tensor) -> torch.Tensor:
        z = torch.zeros(obs.shape[0], act.mu.out_features, device=obs.device)
        return act.decode(obs, z)

    actor = AdvantageConditionedChunkActor(
        act,
        init_std=0.05,
        ref_mean_fn=reference,
        max_deviation=10.0,
    )
    actor.eval()
    with torch.no_grad():
        actor.advantage_embedding.weight[0].fill_(-0.1)
        actor.advantage_embedding.weight[2].fill_(0.1)

    obs = torch.randn(8, obs_dim)
    negative = actor.mean(obs, 0)
    neutral = actor.mean(obs, 1)
    positive = actor.mean(obs, 2)
    assert negative.shape == (8, chunk, action_dim)
    assert not torch.allclose(negative, neutral)
    assert not torch.allclose(positive, neutral)

    actions, logp = actor.sample(obs, chunk, actor.positive_advantage_class)
    recomputed = actor.log_prob(obs, actions, actor.positive_advantage_class)
    assert torch.allclose(logp, recomputed)

    advantages = torch.tensor([-2.0, -1.0, 1.0, 2.0])
    labels = classify_advantages(advantages)
    assert labels.tolist() == [0, 0, 2, 2]

    rewards = torch.tensor([[1.0, 2.0], [5.0, 5.0]])
    grouped = group_relative_advantages(rewards, group_size=2)
    assert torch.allclose(grouped[0], torch.tensor([-1.0, 1.0]), atol=1e-6)
    assert torch.allclose(grouped[1], torch.zeros(2))

    grpo_loss, clipped = grpo_surrogate_loss(
        torch.zeros(4),
        torch.zeros(4),
        torch.tensor([-1.0, -1.0, 1.0, 1.0]),
    )
    assert torch.isfinite(grpo_loss)
    assert clipped.item() == 0.0

    buffer = ChunkReplayBuffer(capacity=16)
    batch = {
        "obs": torch.randn(2, 2, obs_dim),
        "actions": torch.randn(2, 2, chunk, action_dim),
        "reward": torch.randn(2, 2),
        "next_obs": torch.randn(2, 2, obs_dim),
        "done": torch.zeros(2, 2, dtype=torch.bool),
    }
    buffer.add_batch(batch, torch.tensor([[0, 1], [2, 1]]))
    assert len(buffer) == 4
    sampled = buffer.sample(3)
    assert sampled["obs"].shape == (3, obs_dim)
    assert sampled["actions"].shape == (3, chunk, action_dim)

    env = VectorizedEnv(n_envs=4, seed=7)
    trainer = RecapGRPOTrainer(
        actor=actor,
        env=env,
        ref_mean_fn=reference,
        critic_obs_dim=obs_dim,
        chunk_steps=2,
        horizon=2,
        actor_lr=1e-4,
        value_lr=1e-3,
        replay_capacity=64,
        critic_hidden=32,
    )
    stats = trainer.train_step(
        value_epochs=1,
        recap_epochs=1,
        grpo_epochs=1,
        batch_size=8,
        group_size=2,
    )
    required = {
        "mean_reward",
        "value_loss",
        "recap_action_loss",
        "grpo_policy_loss",
        "grpo_clipped_fraction",
    }
    assert required.issubset(stats)
    assert all(torch.isfinite(torch.tensor(value)) for value in stats.values())

    print("advantage conditioning: OK")
    print("GRPO group advantages and clipped loss: OK")
    print("RECAP replay and combined train step: OK")
    print("stats:", {key: round(value, 6) for key, value in stats.items()})


if __name__ == "__main__":
    main()
