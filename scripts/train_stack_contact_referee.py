#!/usr/bin/env python3
"""Train the six-axis wrench contact/lift-ready referee."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lerobot_stack_act import load_stack_dataset
from src.stack_contact_referee import (
    train_wrench_contact_referee,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--episodes-limit", type=int, default=None)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cpu":
        torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")
    data = load_stack_dataset(
        args.dataset,
        args.repo_id,
        image_size=args.image_size,
        episode_limit=args.episodes_limit,
    )
    if data.wrench is None or data.contact is None or data.lift_ready is None:
        raise ValueError(
            "dataset must contain observation.wrench, observation.contact, "
            "and observation.lift_ready"
        )
    print(
        f"dataset: episodes={data.episode_count} frames={data.frame_count} "
        f"wrench={tuple(data.wrench.shape)}"
    )
    model, training = train_wrench_contact_referee(
        data,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        window=args.window,
        seed=args.seed,
    )
    config = {
        "window": args.window,
        "outputs": ["contact", "lift_ready"],
        "input": "observation.wrench",
        "wrench_frame": "gripper_site",
        "control_fps": data.fps,
        "window_seconds": args.window / float(data.fps),
    }
    checkpoint_path = args.output / "contact_referee.pt"
    torch.save(
        {
            "model_type": "stack_wrench_contact_referee",
            "state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "config": config,
        },
        checkpoint_path,
    )
    metrics = {
        "config": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        }
        | {"model_config": config},
        "training": training,
    }
    (args.output / "contact_referee_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False)
    )
    print("contact referee evaluation:", training["evaluation"])
    print(f"wrote {checkpoint_path}")


if __name__ == "__main__":
    main()
