"""Two-output temporal contact referee driven only by six-axis wrench data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lerobot_stack_act import (
    CONTACT_KEY,
    LIFT_READY_KEY,
    StackDatasetArrays,
    WRENCH_KEY,
)


WRENCH_DIM = 6


@dataclass
class WrenchDatasetData:
    wrench: torch.Tensor
    contact: torch.Tensor
    lift_ready: torch.Tensor
    episode_lengths: list[int]
    fps: int

    @property
    def frame_count(self) -> int:
        return int(self.wrench.shape[0])

    @property
    def episode_count(self) -> int:
        return len(self.episode_lengths)


def load_wrench_dataset(root: str | Path) -> WrenchDatasetData:
    """Load only numeric contact data; this avoids decoding camera videos."""
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet data found under {root / 'data'}")
    tables = [
        pq.read_table(
            path,
            columns=[WRENCH_KEY, CONTACT_KEY, LIFT_READY_KEY, "episode_index"],
        )
        for path in files
    ]
    wrench_parts = []
    contact_parts = []
    lift_parts = []
    episode_parts = []
    for table in tables:
        wrench_parts.append(
            torch.from_numpy(
                np.asarray(table[WRENCH_KEY].to_pylist(), dtype=np.float32)
            )
        )
        contact_parts.append(
            torch.from_numpy(
                np.asarray(table[CONTACT_KEY].to_pylist(), dtype=np.float32)
            ).reshape(-1, 1)
        )
        lift_parts.append(
            torch.from_numpy(
                np.asarray(table[LIFT_READY_KEY].to_pylist(), dtype=np.float32)
            ).reshape(-1, 1)
        )
        episode_parts.append(
            np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
        )
    wrench = torch.cat(wrench_parts)
    contact = torch.cat(contact_parts)
    lift_ready = torch.cat(lift_parts)
    episodes = np.concatenate(episode_parts)
    _, counts = np.unique(episodes, return_counts=True)
    return WrenchDatasetData(
        wrench=wrench,
        contact=contact,
        lift_ready=lift_ready,
        episode_lengths=[int(value) for value in counts],
        fps=int(info["fps"]),
    )


def _causal_conv1d(
    convolution: nn.Conv1d,
    inputs: torch.Tensor,
    dilation: int,
) -> torch.Tensor:
    padding = dilation * (convolution.kernel_size[0] - 1)
    outputs = convolution(F.pad(inputs, (padding, 0)))
    return outputs[..., : inputs.shape[-1]]


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3)
        self.norm1 = nn.GroupNorm(4, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.dilation = int(dilation)
        self.residual = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.residual(inputs)
        outputs = _causal_conv1d(self.conv1, inputs, self.dilation)
        outputs = F.relu(self.norm1(outputs))
        outputs = _causal_conv1d(self.conv2, outputs, self.dilation)
        outputs = self.norm2(outputs)
        return F.relu(outputs + residual)


class WrenchContactReferee(nn.Module):
    """Causal TCN returning exactly ``contact`` and ``lift_ready`` logits."""

    def __init__(
        self,
        *,
        channels: int = 32,
        window: int = 16,
    ):
        super().__init__()
        self.window = int(window)
        self.register_buffer("wrench_mean", torch.zeros(WRENCH_DIM))
        self.register_buffer("wrench_std", torch.ones(WRENCH_DIM))
        self.stem = nn.Conv1d(WRENCH_DIM, channels, kernel_size=5)
        self.stem_norm = nn.GroupNorm(4, channels)
        self.blocks = nn.Sequential(
            TemporalBlock(channels, 1),
            TemporalBlock(channels, 1),
            TemporalBlock(channels, 2),
            TemporalBlock(channels, 2),
            TemporalBlock(channels, 4),
        )
        self.head = nn.Linear(channels, 2)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.wrench_mean.copy_(mean.reshape(WRENCH_DIM))
        self.wrench_std.copy_(std.reshape(WRENCH_DIM).clamp_min(1e-6))

    def forward(self, wrench_window: torch.Tensor) -> torch.Tensor:
        """Map ``[B, T, 6]`` windows to ``[B, 2]`` logits."""
        if wrench_window.ndim != 3 or wrench_window.shape[-1] != WRENCH_DIM:
            raise ValueError("wrench_window must have shape [B, T, 6]")
        normalized = (
            wrench_window.float() - self.wrench_mean
        ) / self.wrench_std
        sequence = normalized.transpose(1, 2)
        stem = _causal_conv1d(self.stem, sequence, 1)
        outputs = F.relu(self.stem_norm(stem))
        outputs = self.blocks(outputs)
        return self.head(outputs[..., -1])

    @torch.no_grad()
    def predict(self, wrench_window: torch.Tensor) -> "ContactPrediction":
        logits = self.forward(wrench_window)
        probabilities = torch.sigmoid(logits)
        return ContactPrediction(
            logits=logits,
            contact_probability=probabilities[:, 0],
            lift_ready_probability=probabilities[:, 1],
        )


@dataclass(frozen=True)
class ContactPrediction:
    logits: torch.Tensor
    contact_probability: torch.Tensor
    lift_ready_probability: torch.Tensor


class ContactLiftGate:
    """Latch the automatic lift request only when both outputs agree."""

    def __init__(
        self,
        *,
        contact_threshold: float = 0.8,
        lift_threshold: float = 0.8,
        confirm_updates: int = 2,
    ):
        self.contact_threshold = float(contact_threshold)
        self.lift_threshold = float(lift_threshold)
        self.confirm_updates = int(confirm_updates)
        self.reset()

    def reset(self) -> None:
        self.pending_updates = 0
        self.contact = False
        self.lift_ready = False
        self.lift_requested = False

    def update(self, prediction: ContactPrediction) -> tuple[bool, bool]:
        contact = bool(
            prediction.contact_probability[0]
            >= self.contact_threshold
        )
        lift_ready = bool(
            prediction.lift_ready_probability[0]
            >= self.lift_threshold
        )
        both = contact and lift_ready
        if both:
            self.pending_updates += 1
            if self.pending_updates >= self.confirm_updates:
                self.lift_requested = True
        else:
            self.pending_updates = 0
        self.contact = contact
        self.lift_ready = lift_ready
        return contact, lift_ready


def build_wrench_windows(
    wrench: torch.Tensor,
    episode_lengths: list[int],
    *,
    window: int = 16,
) -> torch.Tensor:
    """Build causal per-frame windows with leading frames padded by edge value."""
    if wrench.ndim != 2 or wrench.shape[1] != WRENCH_DIM:
        raise ValueError("wrench must have shape [N, 6]")
    pieces: list[torch.Tensor] = []
    offset = 0
    for length in episode_lengths:
        episode = wrench[offset : offset + length]
        offset += length
        if len(episode) == 0:
            continue
        leading = episode[:1].expand(window - 1, -1)
        padded = torch.cat([leading, episode], dim=0)
        pieces.append(padded.unfold(0, window, 1).transpose(1, 2))
    if not pieces:
        return torch.empty(0, window, WRENCH_DIM)
    return torch.cat(pieces).contiguous()


def _binary_metrics(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    predicted = probabilities >= threshold
    target = targets.bool()
    true_positive = int((predicted & target).sum().item())
    false_positive = int((predicted & ~target).sum().item())
    false_negative = int((~predicted & target).sum().item())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_frames": int(target.sum().item()),
    }


def train_wrench_contact_referee(
    data: StackDatasetArrays,
    *,
    device: str | torch.device = "cpu",
    epochs: int = 20,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    window: int = 16,
    seed: int = 0,
) -> tuple[WrenchContactReferee, dict[str, Any]]:
    if data.wrench is None or data.contact is None or data.lift_ready is None:
        raise ValueError(
            "contact referee training requires wrench, contact, and lift_ready data"
        )
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = WrenchContactReferee(window=window).to(device)
    mean = data.wrench.mean(dim=0)
    std = data.wrench.std(dim=0).clamp_min(1e-4)
    model.set_normalization(mean, std)
    windows = build_wrench_windows(
        data.wrench,
        data.episode_lengths,
        window=window,
    )
    targets = torch.cat([data.contact, data.lift_ready], dim=-1).float()
    positive = targets.sum(dim=0).clamp_min(1.0)
    negative = (len(targets) - targets.sum(dim=0)).clamp_min(1.0)
    pos_weight = (negative / positive).clamp(max=20.0).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    history: list[dict[str, Any]] = []
    total = len(targets)
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(total)
        loss_sum = 0.0
        count = 0
        for start in range(0, total, batch_size):
            ids = permutation[start : start + batch_size]
            batch_wrench = windows[ids].to(device)
            batch_targets = targets[ids].to(device)
            logits = model(batch_wrench)
            loss = F.binary_cross_entropy_with_logits(
                logits,
                batch_targets,
                pos_weight=pos_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item()) * len(ids)
            count += len(ids)
        metrics = {"loss": loss_sum / max(1, count)}
        history.append(metrics)
        print(
            f"contact referee epoch {epoch + 1}/{epochs}: "
            f"loss={metrics['loss']:.5f}"
        )
    model.eval()
    evaluation = evaluate_wrench_contact_referee(
        model,
        data,
        device=device,
        batch_size=batch_size,
        window=window,
    )
    return model, {
        "history": history,
        "evaluation": evaluation,
        "positive_frames": {
            "contact": int(targets[:, 0].sum().item()),
            "lift_ready": int(targets[:, 1].sum().item()),
        },
        "pos_weight": pos_weight.detach().cpu().tolist(),
    }


@torch.no_grad()
def predict_wrench_contact_referee(
    model: WrenchContactReferee,
    data: StackDatasetArrays,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 512,
    window: int | None = None,
) -> torch.Tensor:
    if data.wrench is None:
        raise ValueError("dataset has no wrench observations")
    model.eval()
    actual_window = int(window or model.window)
    windows = build_wrench_windows(
        data.wrench,
        data.episode_lengths,
        window=actual_window,
    )
    probabilities: list[torch.Tensor] = []
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size].to(device)
        probabilities.append(
            torch.sigmoid(model(batch)).cpu()
        )
    return torch.cat(probabilities)


@torch.no_grad()
def evaluate_wrench_contact_referee(
    model: WrenchContactReferee,
    data: StackDatasetArrays,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 512,
    window: int | None = None,
) -> dict[str, Any]:
    if data.contact is None or data.lift_ready is None:
        raise ValueError("dataset has no contact labels")
    probabilities = predict_wrench_contact_referee(
        model,
        data,
        device=device,
        batch_size=batch_size,
        window=window,
    )
    targets = torch.cat([data.contact, data.lift_ready], dim=-1).float()
    return {
        "contact": _binary_metrics(probabilities[:, 0], targets[:, 0]),
        "lift_ready": _binary_metrics(
            probabilities[:, 1],
            targets[:, 1],
        ),
    }


def load_wrench_contact_referee(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[WrenchContactReferee, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_type") != "stack_wrench_contact_referee":
        raise ValueError(
            f"not a wrench contact referee checkpoint: {checkpoint_path}"
        )
    config = dict(checkpoint.get("config", {}))
    model = WrenchContactReferee(
        window=int(config.get("window", 16)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config
