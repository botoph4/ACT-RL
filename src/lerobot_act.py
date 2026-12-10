"""Shared LeRobot 0.7 ACT helpers for the Franka tasks.

The feature layout and batch construction mirror ``run_franka_lerobot.py`` so
the BC-only entry point and the RL post-training entry point train and evaluate
exactly the same policy interface.  ``LeRobotChunkActor`` wraps a deep copy of
LeRobot's ACT transformer as a Gaussian chunk actor for chunk-level PPO.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.distributions import Normal

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


ROBOT_STATE_DIM = 8  # 7 arm joints + mean finger opening
ENV_STATE_DIM = 9  # gripper pos (3) + cube pos (3) + goal pos (3)
OBS_DIM = ROBOT_STATE_DIM + ENV_STATE_DIM
ACTION_DIM = 8
CHUNK = 8
EXEC = 6


def build_config(device: str) -> ACTConfig:
    return ACTConfig(
        n_obs_steps=1,
        chunk_size=CHUNK,
        n_action_steps=EXEC,
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (ROBOT_STATE_DIM,)),
            OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (ENV_STATE_DIM,)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
        normalization_mapping={
            "STATE": NormalizationMode.IDENTITY,
            "ENV": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        },
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
        dim_model=64,
        n_heads=4,
        dim_feedforward=256,
        n_encoder_layers=2,
        n_decoder_layers=1,
        use_vae=True,
        latent_dim=8,
        n_vae_encoder_layers=2,
        kl_weight=1.0,
        dropout=0.0,
        optimizer_lr=1e-3,
        device=device,
    )


def split_obs(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return obs[:, :ROBOT_STATE_DIM], obs[:, ROBOT_STATE_DIM : ROBOT_STATE_DIM + ENV_STATE_DIM]


def make_batch(
    obs: torch.Tensor, actions: torch.Tensor | None = None, device: str = "cpu"
) -> dict[str, torch.Tensor]:
    robot, env = split_obs(obs)
    batch = {
        OBS_STATE: robot.to(device),
        OBS_ENV_STATE: env.to(device),
    }
    if actions is not None:
        batch[ACTION] = actions.to(device)
        batch["action_is_pad"] = torch.zeros(
            actions.shape[0], actions.shape[1], dtype=torch.bool, device=device
        )
    return batch


def train_bc(
    policy: ACTPolicy,
    obs,
    actions,
    device: str = "cpu",
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
) -> dict[str, list[float]]:
    """Behavior-clone ``policy`` on demo observation/chunk arrays."""
    obs_t = torch.from_numpy(obs).float()
    act_t = torch.from_numpy(actions).float()
    opt = torch.optim.AdamW(policy.parameters(), lr=learning_rate, weight_decay=weight_decay)
    n = obs_t.shape[0]
    hist: dict[str, list[float]] = {"l1": [], "kl": []}
    for _ in range(epochs):
        policy.train()
        perm = torch.randperm(n)
        l1_acc, kl_acc, count = 0.0, 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            batch = make_batch(obs_t[idx], act_t[idx], device=device)
            loss, loss_dict = policy(batch)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
            opt.step()
            l1_acc += loss_dict["l1_loss"] * len(idx)
            kl_acc += loss_dict.get("kld_loss", 0.0) * len(idx)
            count += len(idx)
        hist["l1"].append(l1_acc / count)
        hist["kl"].append(kl_acc / count)
    return hist


def make_reference_mean(policy: ACTPolicy, device: str = "cpu"):
    """Freeze ``policy`` and return ``obs -> mean action chunk``.

    The returned callable is the behavior prior used by chunk-level PPO.
    """
    model = policy.model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def reference_mean(obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            actions, _ = model(make_batch(obs, device=device))
        return actions

    return reference_mean


class LeRobotChunkActor(nn.Module):
    """Gaussian chunk actor whose mean is LeRobot's ACT transformer.

    The ``ACT`` module is deep-copied from a trained ``ACTPolicy`` and kept in
    eval mode, so its forward pass uses the zero-latent inference path while
    gradients still flow through the copied parameters.

    When ``ref_mean_fn`` and ``max_deviation`` are given, the predicted mean is
    constrained to stay within ``max_deviation`` (per action element) of the
    frozen reference policy.  This bounds drift from the demonstrations, which
    a plain MSE prior does not: the simulator can otherwise be driven with a
    single large joint-target jump (command-space jerk stays low while the arm
    moves at unsafe speed).
    """

    def __init__(
        self,
        policy: ACTPolicy,
        device: str = "cpu",
        init_std: float = 0.05,
        ref_mean_fn=None,
        max_deviation: float | None = None,
    ):
        super().__init__()
        self.model = copy.deepcopy(policy.model).to(device)
        self.model.eval()
        # The reference policy is usually frozen before the actor is built;
        # deepcopy preserves requires_grad, so re-enable it explicitly.
        self.model.requires_grad_(True)
        # Prefix-conditioning projection.  The first ``prefix_len`` decoder
        # queries are overwritten by this projection of the committed actions.
        self.model.prefix_proj = nn.Linear(ACTION_DIM, self.model.config.dim_model)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), math.log(init_std)))
        self.ref_mean_fn = ref_mean_fn
        self.max_deviation = max_deviation
        self.eval()

    def _zero_latent_encoder_out(self, obs: torch.Tensor):
        """Replicate LeRobot ACT's inference encoder path with a zero latent."""
        model = self.model
        batch = make_batch(obs, device=obs.device)
        b = obs.shape[0]
        latent = torch.zeros(b, model.config.latent_dim, device=obs.device)
        tokens = [
            model.encoder_latent_input_proj(latent),
            model.encoder_robot_state_input_proj(batch[OBS_STATE]),
            model.encoder_env_state_input_proj(batch[OBS_ENV_STATE]),
        ]
        tokens = torch.stack(tokens, dim=0)  # [3, B, D]
        pos_embed = model.encoder_1d_feature_pos_embed.weight.unsqueeze(1)  # [3, 1, D]
        return model.encoder(tokens, pos_embed=pos_embed), pos_embed

    def mean(
        self,
        obs: torch.Tensor,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
    ) -> torch.Tensor:
        model = self.model
        encoder_out, encoder_pos_embed = self._zero_latent_encoder_out(obs)
        b = obs.shape[0]
        decoder_in = torch.zeros(
            model.config.chunk_size, b, model.config.dim_model,
            dtype=encoder_pos_embed.dtype, device=obs.device,
        )
        if prefix is not None and prefix_len > 0:
            d = min(prefix_len, model.config.chunk_size)
            decoder_in[:d] = model.prefix_proj(prefix[:, :d]).transpose(0, 1)
        decoder_out = model.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_pos_embed,
            decoder_pos_embed=model.decoder_pos_embed.weight.unsqueeze(1),
        )
        actions = model.action_head(decoder_out.transpose(0, 1))
        if self.ref_mean_fn is not None and self.max_deviation is not None:
            ref = self.ref_mean_fn(obs)
            actions = ref + (actions - ref).clamp(-self.max_deviation, self.max_deviation)
        return actions

    def _std(self) -> torch.Tensor:
        return self.log_std.exp().clamp(min=1e-3, max=1.0)

    def sample(
        self,
        obs: torch.Tensor,
        c: int,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean(obs, prefix=prefix, prefix_len=prefix_len)[:, :c]
        dist = Normal(mean, self._std())
        sample = dist.rsample()
        logp = dist.log_prob(sample).sum(dim=(-1, -2))
        return sample, logp

    def log_prob(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
    ) -> torch.Tensor:
        mean = self.mean(obs, prefix=prefix, prefix_len=prefix_len)[:, : actions.shape[1]]
        return Normal(mean, self._std()).log_prob(actions).sum(dim=(-1, -2))
