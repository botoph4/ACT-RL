"""ACT-style conditional VAE policy plus a supervised 0-1 progress head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ACTVAE(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        chunk_size: int = 8,
        hidden_dim: int = 128,
        latent_dim: int = 8,
        num_layers: int = 2,
        num_heads: int = 4,
        split_gripper: bool = False,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.split_gripper = split_gripper
        self.obs_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # CVAE encoder: [obs; flattened action chunk] -> latent distribution.
        self.enc = nn.Sequential(
            nn.Linear(obs_dim + chunk_size * action_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

        self.cond_proj = nn.Linear(hidden_dim + latent_dim, hidden_dim)
        self.step_emb = nn.Parameter(torch.randn(chunk_size, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            activation="gelu",
        )
        self.dec = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        if split_gripper:
            # Joint targets from one head, a separate sigmoid head for the
            # binary suction/release dimension.
            self.head = nn.Linear(hidden_dim, action_dim - 1)
            self.gripper_head = nn.Linear(hidden_dim, 1)
        else:
            self.head = nn.Linear(hidden_dim, action_dim)
            self.gripper_head = None

    def encode(self, obs: torch.Tensor, chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, chunk.reshape(chunk.shape[0], -1)], dim=-1)
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h_obs = self.obs_net(obs)
        cond = self.cond_proj(torch.cat([h_obs, z], dim=-1))  # [B, H]
        # Broadcast the condition into every future step query.
        queries = self.step_emb.unsqueeze(0) + cond.unsqueeze(1)  # [B, K, H]
        out = self.dec(queries)
        if self.gripper_head is not None:
            joints = self.head(out)
            gripper_logit = self.gripper_head(out)
            gripper_action = 1.0 - 2.0 * torch.sigmoid(gripper_logit)
            return torch.cat([joints, gripper_action], dim=-1)
        return self.head(out)  # [B, K, A]

    def decode_gripper_logit(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Return the raw sigmoid logit for the suction dimension."""
        assert self.gripper_head is not None
        h_obs = self.obs_net(obs)
        cond = self.cond_proj(torch.cat([h_obs, z], dim=-1))
        queries = self.step_emb.unsqueeze(0) + cond.unsqueeze(1)
        out = self.dec(queries)
        return self.gripper_head(out)  # [B, K, 1]

    def sample_z(self, mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = True):
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, obs: torch.Tensor, chunk: torch.Tensor | None = None, deterministic: bool = True):
        if chunk is not None:
            mu, logvar = self.encode(obs, chunk)
        else:
            mu = torch.zeros(obs.shape[0], self.mu.out_features, device=obs.device)
            logvar = torch.zeros_like(mu)
        z = self.sample_z(mu, logvar, deterministic)
        actions = self.decode(obs, z)
        return actions, mu, logvar


class ProgressHead(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def act_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    recon_loss = nn.functional.mse_loss(recon, target)
    kl_loss = gaussian_kl(mu, logvar)
    return recon_loss + kl_weight * kl_loss, recon_loss, kl_loss
