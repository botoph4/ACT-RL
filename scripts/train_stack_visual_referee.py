#!/usr/bin/env python3
"""Train the image-only ordered-stage referee for Franka block stacking.

Labels are the four task states ``0.0, 0.3, 0.6, 1.0``.  By default the script
reads ``observation.progress`` from the LeRobot dataset.  ``--labels-json``
can replace those values with human interval annotations so the referee can
be retrained without changing the ACT checkpoint.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lerobot_stack_act import load_stack_dataset
from src.stack_image_augment import ImageAugmentConfig
from src.stack_referee import (
    REFEREE_STAGE_SCORES,
    evaluate_visual_referee,
    train_visual_referee,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--episodes-limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--image-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--image-augment-strength", type=float, default=1.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_interval_labels(
    path: Path,
    *,
    episode_lengths: list[int],
) -> torch.Tensor:
    """Expand human interval labels into one ordered-stage value per frame.

    JSON format::

        {
          "0": [
            {"start": 0, "end": 120, "progress": 0.0},
            {"start": 120, "end": 300, "progress": 0.3}
          ]
        }

    Intervals are ``[start, end)`` and every frame must be covered exactly once.
    """
    payload = json.loads(path.read_text())
    if "episodes" in payload:
        payload = payload["episodes"]
    labels: list[float] = []
    allowed = set(REFEREE_STAGE_SCORES)
    for episode, length in enumerate(episode_lengths):
        segments = payload.get(str(episode))
        if segments is None:
            raise ValueError(f"missing labels for episode {episode}")
        episode_labels: list[float | None] = [None] * int(length)
        for segment in segments:
            start = int(segment["start"])
            end = int(segment["end"])
            value = float(segment["progress"])
            if value not in allowed:
                raise ValueError(
                    f"episode {episode}: progress {value} is not one of {sorted(allowed)}"
                )
            if not 0 <= start < end <= length:
                raise ValueError(
                    f"episode {episode}: invalid interval [{start}, {end}) for length {length}"
                )
            for frame in range(start, end):
                if episode_labels[frame] is not None:
                    raise ValueError(
                        f"episode {episode}: overlapping label at frame {frame}"
                    )
                episode_labels[frame] = value
        missing = [index for index, value in enumerate(episode_labels) if value is None]
        if missing:
            raise ValueError(
                f"episode {episode}: unlabeled frames starting at {missing[0]}"
            )
        labels.extend(float(value) for value in episode_labels)
    return torch.tensor(labels, dtype=torch.float32)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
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
    print(
        f"dataset: episodes={data.episode_count} frames={data.frame_count} "
        f"image={data.image_size}"
    )
    labels_source = "dataset.observation.progress"
    if args.labels_json is not None:
        labels = load_interval_labels(
            args.labels_json,
            episode_lengths=data.episode_lengths,
        )
        if len(labels) != data.frame_count:
            raise ValueError(
                f"label count {len(labels)} != frame count {data.frame_count}"
            )
        data.progress = labels.reshape(-1, 1)
        labels_source = str(args.labels_json)
    if data.third_person_images is None:
        raise ValueError("referee training requires wrist and third-person cameras")

    image_augment = (
        ImageAugmentConfig().scaled(args.image_augment_strength)
        if args.image_augment
        else None
    )
    model, training = train_visual_referee(
        data,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr,
        image_augment=image_augment,
    )
    evaluation = evaluate_visual_referee(
        model,
        data,
        device=device,
    )
    config = {
        "image_size": args.image_size,
        "stage_scores": list(REFEREE_STAGE_SCORES),
        "labels_source": labels_source,
        "architecture": "dual_camera_vision_only_cnn_with_geometry_check",
        "human_labels": args.labels_json is not None,
    }
    checkpoint_path = args.output / "referee.pt"
    torch.save(
        {
            "model_type": "stack_visual_referee",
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
        },
        "labels_source": labels_source,
        "human_labels": args.labels_json is not None,
        "training": training,
        "evaluation": evaluation,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False)
    )
    print("referee evaluation:", evaluation)
    print(f"wrote {checkpoint_path}")


if __name__ == "__main__":
    main()
