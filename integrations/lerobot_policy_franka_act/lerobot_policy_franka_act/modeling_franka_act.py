from __future__ import annotations

from collections import deque

import torch
from torch import nn

from lerobot.policies.act.modeling_act import ACT
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION

from .configuration_franka_act import FrankaActConfig


class FrankaActPolicy(PreTrainedPolicy):
    """ACT chunk policy whose mean is bounded around a frozen reference policy.

    Both the post-trained ACT decoder and the frozen BC reference are stored in
    the checkpoint, so ``lerobot-eval`` reproduces the exact ACT-RL mean used by
    ``run_franka_lerobot_rl.py`` (not the unclamped raw decoder).
    """

    config_class = FrankaActConfig
    name = "franka_act"

    def __init__(self, config: FrankaActConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = ACT(config)
        self.reference = ACT(config)
        self.reference.eval()
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.reset()

    def get_optim_params(self):
        return [{"params": [p for p in self.parameters() if p.requires_grad]}]

    def reset(self):
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        actions, _ = self.model(batch)
        l1 = nn.functional.l1_loss(batch[ACTION], actions)
        return l1, {"l1_loss": l1.item()}

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        self.eval()
        actions, _ = self.model(batch)
        reference, _ = self.reference(batch)
        return reference + (actions - reference).clamp(
            -self.config.max_deviation, self.config.max_deviation
        )

    @torch.no_grad()
    def select_action(self, batch: dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()
