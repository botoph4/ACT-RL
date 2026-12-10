"""Chunk-level RL helpers for prefix-conditioned ACT decoders.

The policy is Gaussian around the prefix-conditioned decoder mean.  PPO's
probability ratio, advantage and the behavior prior must only be evaluated on
the *suffix* positions: the prefix positions are committed actions supplied by
the previous chunk, so their log-likelihood should not influence the update.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal

from .act_prefix import PrefixACTVAE


class PrefixGaussianChunkActor(nn.Module):
    """Gaussian chunk actor whose mean is a :class:`PrefixACTVAE` decoder."""

    def __init__(self, decoder: PrefixACTVAE, init_std: float = 0.05):
        super().__init__()
        self.decoder = decoder
        self.log_std = nn.Parameter(
            torch.full((decoder.action_dim,), math.log(init_std))
        )

    def std(self) -> torch.Tensor:
        return self.log_std.exp().clamp(min=1e-3, max=1.0)

    def mean(
        self,
        obs: torch.Tensor,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
    ) -> torch.Tensor:
        return self.decoder.decode(obs, prefix=prefix, prefix_len=prefix_len)

    def sample(
        self,
        obs: torch.Tensor,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
        horizon: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a full chunk; return (actions, logp, suffix_mask)."""
        mean = self.mean(obs, prefix=prefix, prefix_len=prefix_len)
        if horizon is not None:
            mean = mean[:, :horizon]
        dist = Normal(mean, self.std())
        sample = dist.rsample()
        logp = dist.log_prob(sample)  # [B, K, A]
        mask = self.suffix_mask(sample.shape[0], sample.shape[1], prefix_len, sample.device)
        logp_sum = (logp * mask.unsqueeze(-1)).sum(dim=(-1, -2))
        return sample, logp_sum, mask

    def sample_suffix(
        self,
        obs: torch.Tensor,
        prefix: torch.Tensor | None,
        prefix_len: int,
        exec_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample the ``exec_len`` actions that follow the prefix."""
        full_mean = self.mean(obs, prefix=prefix, prefix_len=prefix_len)
        start = prefix_len
        mean = full_mean[:, start : start + exec_len]
        dist = Normal(mean, self.std())
        sample = dist.rsample()
        logp = dist.log_prob(sample).sum(dim=(-1, -2))
        return sample, logp

    def log_prob_suffix(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        prefix: torch.Tensor | None,
        prefix_len: int,
    ) -> torch.Tensor:
        """Log-prob of the executed suffix actions ``[prefix_len:prefix_len+exec]``."""
        full_mean = self.mean(obs, prefix=prefix, prefix_len=prefix_len)
        start = prefix_len
        mean = full_mean[:, start : start + actions.shape[1]]
        return Normal(mean, self.std()).log_prob(actions).sum(dim=(-1, -2))

    def log_prob(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean(obs, prefix=prefix, prefix_len=prefix_len)[:, : actions.shape[1]]
        logp = Normal(mean, self.std()).log_prob(actions)
        mask = self.suffix_mask(actions.shape[0], actions.shape[1], prefix_len, actions.device)
        return (logp * mask.unsqueeze(-1)).sum(dim=(-1, -2)), mask

    @staticmethod
    def suffix_mask(batch: int, steps: int, prefix_len: int, device) -> torch.Tensor:
        idx = torch.arange(steps, device=device).unsqueeze(0)  # [1, K]
        return (idx >= prefix_len).expand(batch, steps).float()


def suffix_ppo_loss(
    actor: PrefixGaussianChunkActor,
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_logp: torch.Tensor,
    advantage: torch.Tensor,
    prefix: torch.Tensor | None,
    prefix_len: int,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clipped PPO surrogate evaluated only on suffix positions."""
    new_logp, mask = actor.log_prob(obs, actions, prefix=prefix, prefix_len=prefix_len)
    ratio = torch.exp(new_logp - old_logp.detach())
    suffix_count = mask.sum(dim=-1)
    adv = advantage * suffix_count / suffix_count.clamp(min=1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
    return -torch.min(surr1, surr2).mean(), mask


def behavior_mse(
    actor: PrefixGaussianChunkActor,
    obs: torch.Tensor,
    ref_mean: torch.Tensor,
    prefix: torch.Tensor | None,
    prefix_len: int,
) -> torch.Tensor:
    """Suffix-only mean-squared deviation from the frozen reference policy."""
    mean = actor.mean(obs, prefix=prefix, prefix_len=prefix_len)
    mask = actor.suffix_mask(mean.shape[0], mean.shape[1], prefix_len, mean.device)
    err = (mean - ref_mean).pow(2).mean(dim=-1) * mask
    return err.sum(dim=-1).mean()
