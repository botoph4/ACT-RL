"""RTC-style chunk queueing, overlap blending, and causal action filtering.

ACT predicts a chunk of absolute joint targets.  When only ``exec_horizon``
actions are executed before replanning, the unexecuted tail of the previous
chunk is still a useful commitment.  This controller preserves that tail,
blends an overlap region with the newly predicted chunk, and finally applies a
causal low-pass filter to arm joints before sending targets to MuJoCo.

The gripper command is intentionally excluded from low-pass filtering so that
contact closing/release transitions are not delayed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ChunkExecutionConfig:
    """Runtime chunk geometry for deterministic inference."""

    chunk_size: int = 16
    exec_horizon: int = 8
    overlap_steps: int = 4
    joint_smoothing_alpha: float = 0.65

    def validate(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.exec_horizon < 1 or self.exec_horizon > self.chunk_size:
            raise ValueError(
                f"exec_horizon must be in [1, {self.chunk_size}]"
            )
        if self.overlap_steps < 0 or self.overlap_steps > self.exec_horizon:
            raise ValueError(
                f"overlap_steps must be in [0, {self.exec_horizon}]"
            )
        if not 0.0 < self.joint_smoothing_alpha <= 1.0:
            raise ValueError("joint_smoothing_alpha must be in (0, 1]")


def cross_chunk_acceleration_loss(
    prediction: torch.Tensor,
    prefix: torch.Tensor,
    boundary: int | torch.Tensor,
) -> torch.Tensor:
    """Penalize joint acceleration across a prefix/prediction boundary.

    Args:
        prediction: scaled joint/gripper predictions ``[B, K, A]``.
        prefix: committed scaled actions underlaid at positions ``0:boundary``.
        boundary: scalar or per-sample prefix length in ``[2, K - 2]``.
    """
    if prediction.ndim != 3 or prefix.shape != prediction.shape:
        raise ValueError("prediction and prefix must both have shape [B, K, A]")
    joints_pred = prediction[..., :7]
    joints_prefix = prefix[..., :7]
    batch, steps, _ = joints_pred.shape
    if steps < 4:
        return joints_pred.new_zeros(())

    if isinstance(boundary, int):
        d = torch.full(
            (batch,),
            int(boundary),
            dtype=torch.long,
            device=prediction.device,
        )
    else:
        d = boundary.to(device=prediction.device, dtype=torch.long)
    valid = (d >= 2) & (d + 1 < steps)
    safe_d = d.clamp(2, steps - 2)

    def gather(values: torch.Tensor, offset: int) -> torch.Tensor:
        index = (safe_d + offset).view(batch, 1, 1).expand(batch, 1, 7)
        return values.gather(1, index).squeeze(1)

    previous_velocity = gather(joints_prefix, -1) - gather(joints_prefix, -2)
    next_velocity = gather(joints_pred, 1) - gather(joints_pred, 0)
    acceleration = next_velocity - previous_velocity
    per_sample = acceleration.square().mean(dim=-1) * valid.float()
    return per_sample.sum() / valid.sum().clamp_min(1)


class ChunkedActionController:
    """Maintain a committed action queue for 16-step chunks executed 8 at a time."""

    def __init__(
        self,
        config: ChunkExecutionConfig,
        *,
        initial_action: np.ndarray | None = None,
    ):
        config.validate()
        self.config = config
        self._queue: np.ndarray | None = None
        self._steps_since_plan = config.exec_horizon
        self._last_smoothed_joints: np.ndarray | None = None
        if initial_action is not None:
            initial = np.asarray(initial_action, dtype=np.float32).copy()
            if initial.shape != (8,):
                raise ValueError(f"initial_action must have shape (8,), got {initial.shape}")
            self._last_smoothed_joints = initial[:7].copy()

    @property
    def queue_length(self) -> int:
        return 0 if self._queue is None else int(self._queue.shape[0])

    @property
    def needs_prediction(self) -> bool:
        return self._queue is None or self._steps_since_plan >= self.config.exec_horizon

    def reset(
        self,
        *,
        initial_action: np.ndarray | None = None,
    ) -> None:
        self._queue = None
        self._steps_since_plan = self.config.exec_horizon
        self._last_smoothed_joints = (
            None
            if initial_action is None
            else np.asarray(initial_action, dtype=np.float32)[:7].copy()
        )

    def prefix_for_prediction(
        self,
        *,
        use_prefix_conditioning: bool,
    ) -> tuple[np.ndarray | None, int]:
        """Return the strict prefix reserved before the overlap region."""
        if not use_prefix_conditioning or self._queue is None:
            return None, 0
        prefix_len = max(
            0,
            self.queue_length - int(self.config.overlap_steps),
        )
        prefix_len = min(prefix_len, self.config.chunk_size)
        if prefix_len == 0:
            return None, 0
        return self._queue[:prefix_len].copy(), prefix_len

    def commit_prediction(self, prediction: np.ndarray) -> None:
        """Merge a full predicted chunk into the committed queue."""
        predicted = np.asarray(prediction, dtype=np.float32).copy()
        expected = (self.config.chunk_size, 8)
        if predicted.shape != expected:
            raise ValueError(
                f"prediction must have shape {expected}, got {predicted.shape}"
            )
        if self._queue is None or self.queue_length == 0:
            self._queue = predicted
            self._steps_since_plan = 0
            return

        previous = self._queue
        previous_len = int(previous.shape[0])
        overlap = min(
            int(self.config.overlap_steps),
            previous_len,
            int(predicted.shape[0]),
        )
        strict = previous_len - overlap
        strict = max(0, strict)
        merged = predicted.copy()
        if strict:
            merged[:strict] = previous[:strict]
        if overlap:
            old_overlap = previous[strict:previous_len]
            new_overlap = predicted[strict:previous_len]
            weights = np.linspace(
                1.0 / overlap,
                1.0,
                overlap,
                dtype=np.float32,
            )[:, None]
            merged[strict:previous_len] = (
                (1.0 - weights) * old_overlap + weights * new_overlap
            )
        self._queue = merged
        self._steps_since_plan = 0

    def pop_action(self) -> np.ndarray:
        """Emit the next physical action target with causal wrist smoothing."""
        if self._queue is None or self.queue_length == 0:
            raise RuntimeError("no committed action is available")
        raw = self._queue[0].copy()
        self._queue = self._queue[1:]
        alpha = float(self.config.joint_smoothing_alpha)
        if self._last_smoothed_joints is None or alpha >= 1.0:
            smoothed = raw[:7].copy()
        else:
            smoothed = (
                alpha * raw[:7]
                + (1.0 - alpha) * self._last_smoothed_joints
            )
        self._last_smoothed_joints = smoothed.copy()
        raw[:7] = smoothed
        self._steps_since_plan += 1
        return raw
