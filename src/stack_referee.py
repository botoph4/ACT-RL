"""Vision-only referee for ordered block-stacking completion.

The referee consumes only the wrist and third-person camera images.  It does
not consume robot state, environment state, cube poses, or simulator progress.
Supervision comes from explicit stage labels on ``0, 0.3, 0.6, 1.0``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lerobot_stack_act import (
    IMAGE_KEY,
    IMAGE_MEAN,
    IMAGE_STD,
    StackDatasetArrays,
    THIRD_PERSON_IMAGE_KEY,
)
from .stack_image_augment import ImageAugmentConfig, augment_wrist_images


REFEREE_STAGE_SCORES = (0.0, 0.3, 0.6, 1.0)


def progress_to_stage(progress: torch.Tensor) -> torch.Tensor:
    """Map labeled progress values to the nearest ordered stage index."""
    scores = torch.tensor(
        REFEREE_STAGE_SCORES,
        dtype=progress.dtype,
        device=progress.device,
    ).view(1, -1)
    return (progress.view(-1, 1) - scores).abs().argmin(dim=1)


class VisualReferee(nn.Module):
    """Four-stage referee using only wrist and third-person RGB images."""

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.register_buffer(
            "stage_scores",
            torch.tensor(REFEREE_STAGE_SCORES, dtype=torch.float32),
        )
        self.register_buffer("image_mean", IMAGE_MEAN)
        self.register_buffer("image_std", IMAGE_STD)
        self.wrist_net = self._make_image_net()
        self.third_person_net = copy.deepcopy(self.wrist_net)
        self.classifier = nn.Sequential(
            nn.Linear(32 * 4 * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, len(REFEREE_STAGE_SCORES)),
        )

    @staticmethod
    def _make_image_net() -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
        )

    def _prepare_image(self, image: torch.Tensor) -> torch.Tensor:
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        else:
            image = image.float()
        return (image - self.image_mean) / self.image_std

    def forward(self, raw_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return four stage logits.

        Every key except the two camera images is deliberately ignored so the
        deployed referee cannot accidentally consume privileged state.
        """
        if IMAGE_KEY not in raw_obs or THIRD_PERSON_IMAGE_KEY not in raw_obs:
            raise ValueError(
                "visual referee requires wrist and third-person camera images"
            )
        wrist = self._prepare_image(raw_obs[IMAGE_KEY])
        third = self._prepare_image(raw_obs[THIRD_PERSON_IMAGE_KEY])
        features = torch.cat(
            [self.wrist_net(wrist), self.third_person_net(third)],
            dim=-1,
        )
        return self.classifier(features)

    @torch.no_grad()
    def predict(self, raw_obs: dict[str, torch.Tensor]) -> "RefereePrediction":
        logits = self.forward(raw_obs)
        probabilities = torch.softmax(logits, dim=-1)
        score = (probabilities * self.stage_scores).sum(dim=-1)
        stage = probabilities.argmax(dim=-1)
        return RefereePrediction(
            logits=logits,
            probabilities=probabilities,
            expected_score=score,
            stage=stage,
        )


@dataclass(frozen=True)
class RefereePrediction:
    logits: torch.Tensor
    probabilities: torch.Tensor
    expected_score: torch.Tensor
    stage: torch.Tensor

    @property
    def batch_complete_probability(self) -> torch.Tensor:
        return self.probabilities[:, -1]


@dataclass(frozen=True)
class RefereeGateState:
    stage: int
    score: float
    complete: bool
    pending_stage: int | None
    pending_updates: int


class SequentialRefereeGate:
    """Confirm one stage at a time and stop only after stage 1.0 is stable."""

    def __init__(
        self,
        *,
        confirm_updates: int = 5,
        completion_threshold: float = 0.99,
    ):
        if confirm_updates < 1:
            raise ValueError("confirm_updates must be positive")
        if not 0.0 <= completion_threshold <= 1.0:
            raise ValueError("completion_threshold must be in [0, 1]")
        self.confirm_updates = int(confirm_updates)
        self.completion_threshold = float(completion_threshold)
        self.reset()

    def reset(self) -> None:
        self.current_stage = 0
        self.pending_stage: int | None = None
        self.pending_updates = 0

    @property
    def complete(self) -> bool:
        return self.current_stage >= len(REFEREE_STAGE_SCORES) - 1

    @property
    def score(self) -> float:
        return REFEREE_STAGE_SCORES[self.current_stage]

    def update(
        self,
        prediction: RefereePrediction | int,
        *,
        completion_probability: float = 1.0,
    ) -> RefereeGateState:
        """Advance at most one stage and require repeated visual agreement.

        ``prediction`` may be a stage integer for lightweight tests or a batched
        :class:`RefereePrediction`.  Jumps and regressions cannot advance the
        confirmed task stage.
        """
        if isinstance(prediction, RefereePrediction):
            predicted_stage = int(prediction.stage[0].item())
            if predicted_stage == len(REFEREE_STAGE_SCORES) - 1:
                completion_probability = float(
                    prediction.batch_complete_probability[0].item()
                )
        else:
            predicted_stage = int(prediction)

        if not self.complete:
            allowed = predicted_stage == self.current_stage + 1
            threshold_ok = (
                predicted_stage
                != len(REFEREE_STAGE_SCORES) - 1
                or completion_probability >= self.completion_threshold
            )
            if allowed and threshold_ok:
                if self.pending_stage == predicted_stage:
                    self.pending_updates += 1
                else:
                    self.pending_stage = predicted_stage
                    self.pending_updates = 1
                if self.pending_updates >= self.confirm_updates:
                    self.current_stage = predicted_stage
                    self.pending_stage = None
                    self.pending_updates = 0
            else:
                self.pending_stage = None
                self.pending_updates = 0

        return RefereeGateState(
            stage=self.current_stage,
            score=self.score,
            complete=self.complete,
            pending_stage=self.pending_stage,
            pending_updates=self.pending_updates,
        )


def train_visual_referee(
    data: StackDatasetArrays,
    *,
    device: str | torch.device = "cpu",
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    image_augment: ImageAugmentConfig | None = None,
) -> tuple[VisualReferee, dict[str, Any]]:
    """Train the image-only referee from explicit ordered-stage labels."""
    if data.third_person_images is None:
        raise ValueError("visual referee training requires third-person images")
    model = VisualReferee().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    stage_targets = progress_to_stage(data.progress.cpu()).long()
    counts = torch.bincount(
        stage_targets,
        minlength=len(REFEREE_STAGE_SCORES),
    ).clamp_min(1)
    class_weights = (
        float(stage_targets.numel()) / counts.float()
    ).sqrt()
    class_weights = class_weights / class_weights.mean()
    class_weights = class_weights.to(device)

    history: list[dict[str, float]] = []
    total = data.frame_count
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(total)
        loss_sum = mae_sum = correct = 0.0
        count = 0
        for start in range(0, total, batch_size):
            ids = permutation[start : start + batch_size]
            wrist = data.images[ids].to(device).float() / 255.0
            third = (
                data.third_person_images[ids]
                .to(device)
                .float()
                / 255.0
            )
            if image_augment is not None:
                wrist = augment_wrist_images(wrist, image_augment)
                third = augment_wrist_images(third, image_augment)
            raw_obs = {
                IMAGE_KEY: wrist,
                THIRD_PERSON_IMAGE_KEY: third,
            }
            target_stage = stage_targets[ids].to(device)
            target_score = data.progress[ids].to(device).reshape(-1)
            logits = model(raw_obs)
            stage_loss = F.cross_entropy(
                logits,
                target_stage,
                weight=class_weights,
                label_smoothing=0.02,
            )
            expected_score = (
                torch.softmax(logits, dim=-1) * model.stage_scores
            ).sum(dim=-1)
            score_loss = F.mse_loss(expected_score, target_score)
            loss = stage_loss + 0.25 * score_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch = len(ids)
            loss_sum += float(loss.detach().item()) * batch
            mae_sum += float(
                (expected_score.detach() - target_score).abs().sum().item()
            )
            correct += int(
                (logits.argmax(dim=-1) == target_stage).sum().item()
            )
            count += batch
        metrics = {
            "loss": loss_sum / max(1, count),
            "mae": mae_sum / max(1, count),
            "accuracy": correct / max(1, count),
        }
        history.append(metrics)
        print(
            f"referee epoch {epoch + 1}/{epochs}: "
            f"loss={metrics['loss']:.5f} "
            f"mae={metrics['mae']:.5f} "
            f"accuracy={metrics['accuracy']:.4f}"
        )
    model.eval()
    return model, {
        "history": history,
        "class_counts": {
            str(score): int(counts[index].item())
            for index, score in enumerate(REFEREE_STAGE_SCORES)
        },
    }


@torch.no_grad()
def evaluate_visual_referee(
    model: VisualReferee,
    data: StackDatasetArrays,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 256,
) -> dict[str, Any]:
    if data.third_person_images is None:
        raise ValueError("visual referee evaluation requires third-person images")
    model.eval()
    stages = len(REFEREE_STAGE_SCORES)
    confusion = torch.zeros(stages, stages, dtype=torch.long)
    mae_sum = 0.0
    for start in range(0, data.frame_count, batch_size):
        ids = torch.arange(start, min(start + batch_size, data.frame_count))
        raw_obs = {
            IMAGE_KEY: data.images[ids].to(device).float() / 255.0,
            THIRD_PERSON_IMAGE_KEY: (
                data.third_person_images[ids]
                .to(device)
                .float()
                / 255.0
            ),
        }
        prediction = model.predict(raw_obs)
        target_stage = progress_to_stage(data.progress[ids].cpu()).long()
        predicted_stage = prediction.stage.to("cpu")
        target_score = data.progress[ids].reshape(-1)
        mae_sum += float(
            (prediction.expected_score.to("cpu") - target_score).abs().sum()
        )
        for target, predicted in zip(
            target_stage.tolist(),
            predicted_stage.tolist(),
        ):
            confusion[target, predicted] += 1
    total = max(1, data.frame_count)
    accuracy = float(confusion.diag().sum().item()) / total
    recall = []
    for index in range(stages):
        row_total = int(confusion[index].sum().item())
        if row_total:
            recall.append(float(confusion[index, index].item()) / row_total)
    return {
        "mae": mae_sum / total,
        "accuracy": accuracy,
        "balanced_accuracy": float(sum(recall) / max(1, len(recall))),
        "confusion_matrix": confusion.tolist(),
    }


def load_visual_referee(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[VisualReferee, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_type") != "stack_visual_referee":
        raise ValueError(f"not a visual referee checkpoint: {checkpoint_path}")
    model = VisualReferee().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, dict(checkpoint.get("config", {}))
