from __future__ import annotations

from typing import Any

from lerobot.policies.act.processor_act import make_act_pre_post_processors


def make_franka_act_pre_post_processors(
    config,
    dataset_stats: dict[str, dict[str, Any]] | None = None,
):
    """Same processors as ACT: rename, batching, device, normalization."""
    return make_act_pre_post_processors(config, dataset_stats)
