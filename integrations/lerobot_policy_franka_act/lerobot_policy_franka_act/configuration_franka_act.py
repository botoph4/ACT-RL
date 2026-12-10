from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("franka_act")
@dataclass
class FrankaActConfig(ACTConfig):
    """ACT config plus the per-action deviation bound used during RL post-training."""

    max_deviation: float = 0.003
