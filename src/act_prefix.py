"""Training-time action-prefix conditioning for ACT-style chunk policies.

This implements "option 2" from the design notes: instead of a flow-matching
denoiser, the ACT decoder learns to condition on an already-committed action
prefix and predict only the remaining suffix.  It is the ACT analogue of
Physical Intelligence's training-time RTC action conditioning.

The module is self-contained and does not depend on LeRobot.  It reuses the
decoder design of :class:`src.act_model.ACTVAE` but drops the CVAE latent for
the prefix-conditioning stage (the VAE encoder would otherwise leak full-chunk
information and prevent the decoder from actually learning to use the prefix).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PrefixACTVAE(nn.Module):
    """ACT decoder with optional committed-prefix slots.

    The forward pass predicts a full ``chunk_size`` chunk.  The first
    ``prefix_len`` decoder queries are overwritten by a learned projection of
    the supplied prefix actions, while the remaining queries stay as the usual
    learned positional placeholders.  The transformer's bidirectional
    self-attention lets the prefix influence the generated suffix.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        chunk_size: int = 8,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.obs_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.cond_proj = nn.Linear(hidden_dim, hidden_dim)
        self.step_emb = nn.Parameter(torch.randn(chunk_size, hidden_dim) * 0.02)
        self.placeholder = nn.Parameter(torch.zeros(1, hidden_dim))
        self.prefix_proj = nn.Linear(action_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            activation="gelu",
        )
        self.dec = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(hidden_dim, action_dim)

    def decode(
        self,
        obs: torch.Tensor,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
    ) -> torch.Tensor:
        """Predict a full chunk, optionally conditioned on the first ``prefix_len`` actions."""
        h_obs = self.obs_net(obs)
        cond = self.cond_proj(h_obs)  # [B, H]
        queries = self.placeholder.expand(obs.shape[0], self.chunk_size, -1)
        queries = queries + self.step_emb.unsqueeze(0) + cond.unsqueeze(1)

        if prefix is not None and prefix_len > 0:
            prefix = prefix[:, :prefix_len]
            n = min(prefix.shape[1], self.chunk_size)
            queries[:, :n] = self.prefix_proj(prefix[:, :n]) + cond.unsqueeze(1)

        out = self.dec(queries)
        return self.head(out)

    def forward(
        self,
        obs: torch.Tensor,
        chunk: torch.Tensor | None = None,
        delay: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict a chunk.

        ``delay`` is an integer tensor of shape ``[B]`` in ``[0, chunk_size)``.
        When ``chunk`` and ``delay`` are given, the first ``delay[i]`` ground
        truth actions are supplied as the prefix so the model only has to learn
        the suffix; the returned mask marks suffix positions.
        """
        if chunk is not None and delay is not None:
            mask = torch.arange(self.chunk_size, device=obs.device).unsqueeze(0) >= delay.unsqueeze(1)
            pred = self.decode_with_per_sample_delay(obs, chunk, delay)
            return pred, mask
        return self.decode(obs), None

    def decode_with_per_sample_delay(
        self,
        obs: torch.Tensor,
        chunk: torch.Tensor,
        delay: torch.Tensor,
    ) -> torch.Tensor:
        """Decode where prefix_len may differ across the batch."""
        h_obs = self.obs_net(obs)
        cond = self.cond_proj(h_obs)  # [B, H]
        queries = self.placeholder.expand(obs.shape[0], self.chunk_size, -1)
        queries = queries + self.step_emb.unsqueeze(0) + cond.unsqueeze(1)

        # Prefix mask: [B, K], True where the position is a committed prefix.
        prefix_mask = torch.arange(self.chunk_size, device=obs.device).unsqueeze(0) < delay.unsqueeze(1)
        prefix_emb = self.prefix_proj(chunk) + cond.unsqueeze(1)
        queries = torch.where(prefix_mask.unsqueeze(-1), prefix_emb, queries)

        out = self.dec(queries)
        return self.head(out)


def sample_delays(batch: int, d_max: int, generator: torch.Generator) -> torch.Tensor:
    """Sample per-sample delays, including ``0`` (synchronous fallback)."""
    return torch.randint(0, d_max + 1, (batch,), generator=generator).long()


def prefix_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over suffix positions only."""
    err = (pred - target).pow(2).mean(dim=-1)  # [B, K]
    err = err * mask
    return err.sum() / mask.sum().clamp(min=1)


def predict_with_prefix(
    model: PrefixACTVAE,
    obs: torch.Tensor,
    prefix: torch.Tensor | None = None,
    prefix_len: int = 0,
) -> torch.Tensor:
    """Convenience wrapper for batched inference."""
    model.eval()
    with torch.no_grad():
        return model.decode(obs, prefix=prefix, prefix_len=prefix_len)
