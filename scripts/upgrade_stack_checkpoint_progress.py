#!/usr/bin/env python3
"""Upgrade a 19-D stack ACT checkpoint to 24-D progress-conditioned input."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lerobot_stack_act import PROGRESS_CONDITION_DIM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--exec-horizon", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.input_checkpoint, map_location="cpu")
    config = dict(checkpoint.get("config", {}))
    if bool(config.get("condition_on_progress", False)):
        raise ValueError("Checkpoint is already progress-conditioned")
    state = checkpoint["policy"]
    weight_key = "model.encoder_env_state_input_proj.weight"
    bias_key = "model.encoder_env_state_input_proj.bias"
    old_weight = state[weight_key]
    new_weight = old_weight.new_zeros(
        old_weight.shape[0],
        old_weight.shape[1] + PROGRESS_CONDITION_DIM,
    )
    new_weight[:, : old_weight.shape[1]] = old_weight
    upgraded = dict(state)
    upgraded[weight_key] = new_weight
    upgraded[bias_key] = state[bias_key].clone()
    checkpoint["policy"] = upgraded
    config["condition_on_progress"] = True
    config["exec_horizon"] = int(args.exec_horizon)
    checkpoint["config"] = config
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output_checkpoint)
    print(
        f"upgraded env projection {tuple(old_weight.shape)} -> "
        f"{tuple(new_weight.shape)}; wrote {args.output_checkpoint}"
    )


if __name__ == "__main__":
    main()
