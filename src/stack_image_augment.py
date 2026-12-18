"""Controlled wrist-camera augmentation for ACT block-stacking training.

The transform is applied only to training images.  It perturbs viewpoint
(small affine changes) and appearance (photometric changes) so the policy
cannot rely on one fixed camera framing, one lighting level, or one floor
colour.  Evaluation and deployment use unaugmented camera frames.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ImageAugmentConfig:
    max_rotation_deg: float = 6.0
    max_translation: float = 0.035
    min_zoom: float = 0.94
    max_zoom: float = 1.06
    brightness_jitter: float = 0.15
    contrast_jitter: float = 0.15
    saturation_jitter: float = 0.12
    gamma_jitter: float = 0.08
    blur_probability: float = 0.25
    noise_probability: float = 0.30
    noise_std: float = 0.012

    def scaled(self, strength: float) -> "ImageAugmentConfig":
        value = max(0.0, float(strength))
        return ImageAugmentConfig(
            max_rotation_deg=self.max_rotation_deg * value,
            max_translation=self.max_translation * value,
            min_zoom=1.0 - (1.0 - self.min_zoom) * value,
            max_zoom=1.0 + (self.max_zoom - 1.0) * value,
            brightness_jitter=self.brightness_jitter * value,
            contrast_jitter=self.contrast_jitter * value,
            saturation_jitter=self.saturation_jitter * value,
            gamma_jitter=self.gamma_jitter * value,
            blur_probability=self.blur_probability * min(1.0, value),
            noise_probability=self.noise_probability * min(1.0, value),
            noise_std=self.noise_std * value,
        )

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


def _sample_uniform(
    batch: int,
    low: float,
    high: float,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    return torch.empty(batch, device=device).uniform_(
        low,
        high,
        generator=generator,
    )


def augment_wrist_images(
    images: torch.Tensor,
    config: ImageAugmentConfig | None,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply per-sample viewpoint and photometric jitter.

    Args:
        images: float RGB tensor in ``[0, 1]`` with shape ``(B, 3, H, W)``.
        config: augmentation limits; ``None`` is a no-op.
        generator: optional torch RNG for reproducible training batches.
    """
    if config is None:
        return images
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"expected RGB images (B, 3, H, W), got {tuple(images.shape)}")

    batch, _, _, _ = images.shape
    device = images.device
    dtype = images.dtype

    # Affine grid maps output coordinates back into the source image.
    angles = _sample_uniform(
        batch,
        -config.max_rotation_deg,
        config.max_rotation_deg,
        device=device,
        generator=generator,
    ) * (math.pi / 180.0)
    zooms = _sample_uniform(
        batch,
        config.min_zoom,
        config.max_zoom,
        device=device,
        generator=generator,
    )
    tx = _sample_uniform(
        batch,
        -config.max_translation,
        config.max_translation,
        device=device,
        generator=generator,
    )
    ty = _sample_uniform(
        batch,
        -config.max_translation,
        config.max_translation,
        device=device,
        generator=generator,
    )
    cosine = torch.cos(angles) / zooms
    sine = torch.sin(angles) / zooms
    theta = torch.zeros(batch, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = cosine
    theta[:, 0, 1] = -sine
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sine
    theta[:, 1, 1] = cosine
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    augmented = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )

    # Per-sample photometric augmentation.
    brightness = 1.0 + _sample_uniform(
        batch,
        -config.brightness_jitter,
        config.brightness_jitter,
        device=device,
        generator=generator,
    ).view(batch, 1, 1, 1)
    augmented = augmented * brightness

    contrast = 1.0 + _sample_uniform(
        batch,
        -config.contrast_jitter,
        config.contrast_jitter,
        device=device,
        generator=generator,
    ).view(batch, 1, 1, 1)
    mean = augmented.mean(dim=(1, 2, 3), keepdim=True)
    augmented = (augmented - mean) * contrast + mean

    gray = (
        0.299 * augmented[:, 0:1]
        + 0.587 * augmented[:, 1:2]
        + 0.114 * augmented[:, 2:3]
    )
    saturation = 1.0 + _sample_uniform(
        batch,
        -config.saturation_jitter,
        config.saturation_jitter,
        device=device,
        generator=generator,
    ).view(batch, 1, 1, 1)
    augmented = gray + (augmented - gray) * saturation

    gamma = 1.0 + _sample_uniform(
        batch,
        -config.gamma_jitter,
        config.gamma_jitter,
        device=device,
        generator=generator,
    ).view(batch, 1, 1, 1)
    augmented = augmented.clamp(0.0, 1.0).pow(gamma)

    if config.blur_probability > 0:
        blur_mask = torch.rand(
            batch,
            device=device,
            generator=generator,
        ) < config.blur_probability
        if bool(blur_mask.any()):
            blurred = F.avg_pool2d(
                augmented,
                kernel_size=3,
                stride=1,
                padding=1,
            )
            augmented = torch.where(
                blur_mask.view(batch, 1, 1, 1),
                blurred,
                augmented,
            )

    if config.noise_probability > 0 and config.noise_std > 0:
        noise_mask = torch.rand(
            batch,
            device=device,
            generator=generator,
        ) < config.noise_probability
        noise = torch.randn(
            augmented.shape,
            device=device,
            dtype=dtype,
            generator=generator,
        ) * config.noise_std
        augmented = augmented + noise * noise_mask.view(batch, 1, 1, 1)

    return augmented.clamp(0.0, 1.0)
