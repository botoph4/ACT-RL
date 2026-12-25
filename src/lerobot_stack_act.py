"""LeRobot 0.7 ACT-RL building blocks for wrist-camera block stacking.

The policy consumes the recorded LeRobot modalities:

* ``observation.state``: 7 joint positions + finger opening;
* ``observation.images.wrist``: wrist RGB image;
* optionally ``observation.environment_state``: simulator geometry state.

Actions remain in the dataset's physical units during recording.  For
optimization, the binary gripper command ``[0, 0.04]`` is scaled to ``[0, 1]``
so that its loss receives the same order of magnitude as joint targets.  The
inverse scaling is applied before every simulator step.
"""

from __future__ import annotations

import copy
import math
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import decode_video_frames
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from .stack_chunk_controller import cross_chunk_acceleration_loss
from .stack_image_augment import ImageAugmentConfig, augment_wrist_images


IMAGE_KEY = "observation.images.wrist"
THIRD_PERSON_IMAGE_KEY = "observation.images.third_person"
PROGRESS_KEY = "observation.progress"
WRENCH_KEY = "observation.wrench"
CONTACT_KEY = "observation.contact"
LIFT_READY_KEY = "observation.lift_ready"

ROBOT_STATE_DIM = 8  # 7 arm joints + finger opening
ENV_STATE_DIM = 19  # gripper (3) + blocks (9) + target (3) + grasped (1) + yaws (3)
OBSERVABLE_ENV_STATE_DIM = 7  # gripper (3) + target (3) + grasped (1)
ACTION_DIM = 8
CHUNK = int(os.environ.get("LEROBOT_STACK_CHUNK_SIZE", "16"))
EXEC = int(os.environ.get("LEROBOT_STACK_EXEC_STEPS", "8"))
if EXEC < 1 or EXEC > CHUNK:
    raise ValueError(f"Invalid chunk/exec horizon: CHUNK={CHUNK}, EXEC={EXEC}")
GRIPPER_SCALE = 25.0
PROGRESS_CONDITION_DIM = 5  # normalized progress + 4 one-hot stages
PROGRESS_STAGE_EDGES = (0.15, 0.45, 0.80)

STATE_SCALE = torch.tensor([1.0] * 7 + [GRIPPER_SCALE], dtype=torch.float32)
ACTION_SCALE = torch.tensor([1.0] * 7 + [GRIPPER_SCALE], dtype=torch.float32)
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def progress_stage_id(progress: float) -> int:
    """Map task completion progress to green/red/blue/done stage index."""
    value = float(np.clip(progress, 0.0, 1.0))
    if value < PROGRESS_STAGE_EDGES[0]:
        return 0
    if value < PROGRESS_STAGE_EDGES[1]:
        return 1
    if value < PROGRESS_STAGE_EDGES[2]:
        return 2
    return 3


def _cached_resnet18_weights() -> str | None:
    cache = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    return "ResNet18_Weights.IMAGENET1K_V1" if cache.exists() else None


def build_stack_act_config(
    device: str = "cpu",
    image_size: int = 64,
    robot_state_dim: int = ROBOT_STATE_DIM,
    use_env_state: bool = True,
    env_state_dim: int = ENV_STATE_DIM,
    condition_on_progress: bool = False,
    use_third_person: bool = False,
    use_vae: bool = True,
    dim_model: int = 128,
    n_encoder_layers: int = 2,
    n_heads: int = 4,
    dim_feedforward: int = 512,
    learning_rate: float = 3e-4,
    chunk_size: int = CHUNK,
    exec_horizon: int = EXEC,
) -> ACTConfig:
    input_features = {
        OBS_STATE: PolicyFeature(
            FeatureType.STATE,
            (int(robot_state_dim),),
        ),
        IMAGE_KEY: PolicyFeature(FeatureType.VISUAL, (3, image_size, image_size)),
    }
    if use_third_person:
        input_features[THIRD_PERSON_IMAGE_KEY] = PolicyFeature(
            FeatureType.VISUAL,
            (3, image_size, image_size),
        )
    if use_env_state:
        conditioned_dim = env_state_dim + (
            PROGRESS_CONDITION_DIM if condition_on_progress else 0
        )
        input_features[OBS_ENV_STATE] = PolicyFeature(
            FeatureType.ENV,
            (conditioned_dim,),
        )
    return ACTConfig(
        n_obs_steps=1,
        chunk_size=int(chunk_size),
        n_action_steps=int(exec_horizon),
        input_features=input_features,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
        normalization_mapping={
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ENV": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        },
        vision_backbone="resnet18",
        pretrained_backbone_weights=_cached_resnet18_weights(),
        dim_model=dim_model,
        n_heads=n_heads,
        dim_feedforward=dim_feedforward,
        n_encoder_layers=n_encoder_layers,
        n_decoder_layers=1,
        use_vae=use_vae,
        latent_dim=8,
        n_vae_encoder_layers=2,
        kl_weight=1.0,
        dropout=0.0,
        optimizer_lr=learning_rate,
        optimizer_lr_backbone=min(learning_rate, 1e-4),
        optimizer_weight_decay=1e-4,
        device=device,
    )


def _as_tensor(value: Any, device: str | torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value
    else:
        tensor = torch.as_tensor(value)
    return tensor.to(device=device)


def raw_obs_to_policy_batch(
    raw_obs: dict[str, Any],
    *,
    device: str | torch.device = "cpu",
    actions: Any | None = None,
    action_is_pad: Any | None = None,
    condition_on_progress: bool = False,
) -> dict[str, torch.Tensor]:
    """Convert recorded physical observations into the policy input domain."""
    state = _as_tensor(raw_obs[OBS_STATE], device).float().clone()
    if state.ndim != 2 or state.shape[-1] < ROBOT_STATE_DIM:
        raise ValueError(
            f"Expected state (B, >={ROBOT_STATE_DIM}), got {tuple(state.shape)}"
        )
    state_scale = torch.ones(
        state.shape[-1],
        dtype=torch.float32,
        device=state.device,
    )
    state_scale[:ROBOT_STATE_DIM] = STATE_SCALE.to(state.device)
    state = state * state_scale

    def normalize_image(key: str) -> torch.Tensor:
        image = _as_tensor(raw_obs[key], device)
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        else:
            image = image.float()
        return (
            image - IMAGE_MEAN.to(image.device)
        ) / IMAGE_STD.to(image.device)

    image = normalize_image(IMAGE_KEY)
    image_list = [image]
    image_features: dict[str, torch.Tensor] = {IMAGE_KEY: image}
    if (
        THIRD_PERSON_IMAGE_KEY in raw_obs
        and raw_obs[THIRD_PERSON_IMAGE_KEY] is not None
    ):
        third_person = normalize_image(THIRD_PERSON_IMAGE_KEY)
        image_list.append(third_person)
        image_features[THIRD_PERSON_IMAGE_KEY] = third_person
    batch: dict[str, torch.Tensor] = {
        OBS_STATE: state,
        **image_features,
        OBS_IMAGES: image_list,
    }
    if OBS_ENV_STATE in raw_obs and raw_obs[OBS_ENV_STATE] is not None:
        env_state = _as_tensor(raw_obs[OBS_ENV_STATE], device).float()
        if condition_on_progress:
            progress = raw_obs.get(PROGRESS_KEY)
            if progress is None:
                raise ValueError(
                    "PROGRESS_KEY is required when condition_on_progress=True"
                )
            progress = _as_tensor(progress, device).float().reshape(
                env_state.shape[0],
                1,
            ).clamp(0.0, 1.0)
            stage0 = progress < PROGRESS_STAGE_EDGES[0]
            stage1 = (
                (progress >= PROGRESS_STAGE_EDGES[0])
                & (progress < PROGRESS_STAGE_EDGES[1])
            )
            stage2 = (
                (progress >= PROGRESS_STAGE_EDGES[1])
                & (progress < PROGRESS_STAGE_EDGES[2])
            )
            stage3 = progress >= PROGRESS_STAGE_EDGES[2]
            stage_one_hot = torch.cat(
                [stage0, stage1, stage2, stage3],
                dim=-1,
            ).float()
            env_state = torch.cat([env_state, progress, stage_one_hot], dim=-1)
        batch[OBS_ENV_STATE] = env_state

    if actions is not None:
        act = _as_tensor(actions, device).float().clone()
        act = act * ACTION_SCALE.to(act.device)
        batch[ACTION] = act
        if action_is_pad is None:
            action_is_pad = torch.zeros(act.shape[:2], dtype=torch.bool, device=act.device)
        batch["action_is_pad"] = _as_tensor(action_is_pad, device).bool()
    return batch


def unscale_actions(scaled_actions: torch.Tensor) -> torch.Tensor:
    """Convert policy-scale actions back to physical joint and gripper targets."""
    raw = scaled_actions.clone()
    raw[..., 7] = (raw[..., 7] / GRIPPER_SCALE).clamp(0.0, 0.04)
    return raw


def scale_actions(raw_actions: torch.Tensor) -> torch.Tensor:
    """Convert physical joint/gripper targets to policy action units."""
    scaled = raw_actions.clone()
    scaled[..., 7] = scaled[..., 7] * GRIPPER_SCALE
    return scaled


@dataclass
class StackDatasetArrays:
    states: torch.Tensor
    env_states: torch.Tensor
    images: torch.Tensor  # uint8 NCHW
    progress: torch.Tensor
    actions: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_mask: torch.Tensor
    episode_lengths: list[int]
    fps: int
    image_size: int
    episode_count: int
    third_person_images: torch.Tensor | None = None  # uint8 NCHW
    wrench: torch.Tensor | None = None  # float32 [N, 6]
    contact: torch.Tensor | None = None  # float32 [N, 1]
    lift_ready: torch.Tensor | None = None  # float32 [N, 1]

    @property
    def frame_count(self) -> int:
        return int(self.states.shape[0])

    @property
    def sample_count(self) -> int:
        return int(self.chunk_indices.shape[0])


@dataclass
class DaggerSamples:
    """Closed-loop states with expert action chunks for DAgger updates."""

    states: torch.Tensor
    env_states: torch.Tensor
    images: torch.Tensor  # uint8 NCHW
    actions: torch.Tensor  # physical units, [N, CHUNK, ACTION_DIM]
    progress: torch.Tensor
    third_person_images: torch.Tensor | None = None  # uint8 NCHW

    @property
    def sample_count(self) -> int:
        return int(self.states.shape[0])


def load_stack_dataset(
    root: str | Path,
    repo_id: str = "local/franka_stack_wrist",
    *,
    image_size: int = 64,
    episode_limit: int | None = None,
) -> StackDatasetArrays:
    """Load the LeRobot 0.7 dataset once and build per-frame action chunks.

    Tabular columns are read from the Arrow dataset in one shot.  Each video
    segment is decoded once per episode instead of once per frame: the public
    ``LeRobotDataset.__getitem__`` decoder seeks and opens the H.264 stream for
    every row, which turns a sequential 500-episode load into hundreds of
    thousands of redundant seeks.  Both paths use the same LeRobot video
    decoder and timestamp convention, and decoding is parallelized across
    independent episode/camera segments.
    """
    ds = LeRobotDataset(repo_id=repo_id, root=str(root))
    missing = [
        key
        for key in (OBS_STATE, OBS_ENV_STATE, IMAGE_KEY, PROGRESS_KEY, ACTION)
        if key not in ds.meta.features
    ]
    if missing:
        raise ValueError(f"Dataset is missing required features: {missing}")
    has_third_person = THIRD_PERSON_IMAGE_KEY in ds.meta.features
    has_wrench = WRENCH_KEY in ds.meta.features
    has_contact = CONTACT_KEY in ds.meta.features
    has_lift_ready = LIFT_READY_KEY in ds.meta.features

    tabular_keys = [
        key
        for key in ds.hf_dataset.column_names
        if key not in ds.meta.video_keys
    ]
    tabular = ds.hf_dataset.select_columns(tabular_keys).with_format("torch")[:]
    total_rows = len(tabular["episode_index"])
    if total_rows == 0:
        raise ValueError(f"No frames found in dataset {root}")

    if episode_limit is not None:
        episode_column = tabular["episode_index"]
        keep = episode_column < int(episode_limit)
        cutoff = int(keep.sum().item())
        if cutoff and not bool(keep[:cutoff].all()):
            raise ValueError("LeRobot rows must be ordered by episode")
        if cutoff != total_rows:
            tabular = {key: value[:cutoff] for key, value in tabular.items()}
            total_rows = cutoff
    if total_rows == 0:
        raise ValueError(f"No frames found in dataset {root}")

    episode_column = tabular["episode_index"].to(torch.long)
    unique_episodes, counts = torch.unique_consecutive(
        episode_column,
        return_counts=True,
    )
    lengths = [int(value) for value in counts.tolist()]
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)

    states = tabular[OBS_STATE].to(dtype=torch.float32)
    env_states = tabular[OBS_ENV_STATE].to(dtype=torch.float32)
    progress = tabular[PROGRESS_KEY].to(dtype=torch.float32).reshape(-1, 1)
    actions = tabular[ACTION].to(dtype=torch.float32)
    wrench = (
        tabular[WRENCH_KEY].to(dtype=torch.float32).reshape(-1, 6)
        if has_wrench
        else None
    )
    contact = (
        tabular[CONTACT_KEY].to(dtype=torch.float32).reshape(-1, 1)
        if has_contact
        else None
    )
    lift_ready = (
        tabular[LIFT_READY_KEY].to(dtype=torch.float32).reshape(-1, 1)
        if has_lift_ready
        else None
    )

    image_tensors: dict[str, torch.Tensor] = {}
    if has_third_person:
        image_tensors[THIRD_PERSON_IMAGE_KEY] = torch.empty(
            (total_rows, 3, image_size, image_size),
            dtype=torch.uint8,
        )
    image_tensors[IMAGE_KEY] = torch.empty(
        (total_rows, 3, image_size, image_size),
        dtype=torch.uint8,
    )

    reader = ds._ensure_reader()
    tolerance_s = float(reader._tolerance_s)
    video_backend = reader._video_backend
    timestamps = tabular["timestamp"].to(torch.float64)

    def decode_segment(
        video_key: str,
        episode_index: int,
        start: int,
        stop: int,
    ) -> tuple[str, int, int, torch.Tensor]:
        if episode_index < 0 or episode_index >= len(ds.meta.episodes):
            raise ValueError(f"Unknown episode index: {episode_index}")
        episode = ds.meta.episodes[episode_index]
        expected_length = int(episode["length"])
        if stop - start != expected_length:
            raise ValueError(
                f"Episode {episode_index} has {stop - start} tabular rows, "
                f"expected {expected_length}"
            )
        from_timestamp = float(
            episode[f"videos/{video_key}/from_timestamp"]
        )
        query_timestamps = (
            timestamps[start:stop] + from_timestamp
        ).tolist()
        video_path = root / ds.meta.get_video_file_path(
            episode_index,
            video_key,
        )
        frames = decode_video_frames(
            video_path,
            query_timestamps,
            tolerance_s,
            video_backend,
            return_uint8=True,
        )
        if len(frames) != stop - start:
            raise ValueError(
                f"Decoded {len(frames)} frames for episode {episode_index}, "
                f"expected {stop - start}"
            )
        if tuple(frames.shape[-2:]) != (image_size, image_size):
            frames = (
                F.interpolate(
                    frames.float().unsqueeze(0),
                    size=(image_size, image_size),
                    mode="bilinear",
                    align_corners=False,
                )
                .round()
                .clamp(0.0, 255.0)
                .to(torch.uint8)
                .squeeze(0)
            )
        return video_key, start, stop, frames

    tasks: list[tuple[str, int, int, int]] = []
    for video_key in image_tensors:
        for episode_index, start, stop in zip(
            unique_episodes.tolist(),
            starts[:-1],
            starts[1:],
            strict=True,
        ):
            tasks.append(
                (video_key, int(episode_index), start, stop)
            )

    max_workers = min(32, max(2, os.cpu_count() or 2))
    task_iterator = iter(tasks)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending = {
            pool.submit(
                decode_segment,
                video_key,
                episode_index,
                start,
                stop,
            )
            for video_key, episode_index, start, stop in (
                next(task_iterator) for _ in range(min(
                    max_workers * 2,
                    len(tasks),
                ))
            )
        }
        while pending:
            completed, pending = wait(
                pending,
                return_when=FIRST_COMPLETED,
            )
            for future in completed:
                video_key, start, stop, frames = future.result()
                image_tensors[video_key][start:stop].copy_(frames)
                try:
                    next_task = next(task_iterator)
                except StopIteration:
                    continue
                pending.add(pool.submit(decode_segment, *next_task))

    images = image_tensors[IMAGE_KEY]
    third_person_images = image_tensors.get(THIRD_PERSON_IMAGE_KEY)

    chunk_indices: list[list[int]] = []
    chunk_mask: list[list[bool]] = []
    offset = 0
    for length in lengths:
        for t in range(length):
            idxs = [offset + min(t + k, length - 1) for k in range(CHUNK)]
            mask = [k < (length - t) for k in range(CHUNK)]
            chunk_indices.append(idxs)
            chunk_mask.append(mask)
        offset += length

    return StackDatasetArrays(
        states=states,
        env_states=env_states,
        images=images,
        progress=progress,
        actions=actions,
        chunk_indices=torch.tensor(chunk_indices, dtype=torch.long),
        chunk_mask=torch.tensor(chunk_mask, dtype=torch.bool),
        episode_lengths=lengths,
        fps=int(ds.meta.fps),
        image_size=int(image_size),
        episode_count=len(lengths),
        third_person_images=third_person_images,
        wrench=wrench,
        contact=contact,
        lift_ready=lift_ready,
    )


def _make_bc_batch(
    data: StackDatasetArrays,
    sample_ids: torch.Tensor,
    device: str | torch.device,
    condition_on_progress: bool = False,
    image_augment: ImageAugmentConfig | None = None,
    progress_head: nn.Module | None = None,
    use_predicted_progress: bool = False,
) -> dict[str, torch.Tensor]:
    starts = data.chunk_indices[sample_ids, 0]
    # Copy only the small uint8 batch to the accelerator first.  Running
    # grid_sample and photometric augmentation on CUDA/MPS avoids a CPU image
    # pipeline that otherwise dominates 128x128 dual-view training.
    images = data.images[starts].to(device).float() / 255.0
    if image_augment is not None:
        images = augment_wrist_images(images, image_augment)
    third_person_images = None
    if data.third_person_images is not None:
        third_person_images = (
            data.third_person_images[starts].to(device).float() / 255.0
        )
        if image_augment is not None:
            third_person_images = augment_wrist_images(
                third_person_images,
                image_augment,
            )
    states = data.states[starts]
    if data.contact is not None and data.lift_ready is not None:
        states = torch.cat(
            [
                states,
                data.contact[starts],
                data.lift_ready[starts],
            ],
            dim=-1,
        )
    raw_obs = {
        OBS_STATE: states,
        OBS_ENV_STATE: data.env_states[starts],
        IMAGE_KEY: images,
    }
    if third_person_images is not None:
        raw_obs[THIRD_PERSON_IMAGE_KEY] = third_person_images
    if condition_on_progress:
        if use_predicted_progress:
            if progress_head is None:
                raise ValueError(
                    "use_predicted_progress requires a supervised progress_head"
                )
            head_obs = {
                OBS_STATE: states.to(device),
                **{
                    key: value.to(device)
                    for key, value in raw_obs.items()
                    if key
                    in (
                        OBS_STATE,
                        OBS_ENV_STATE,
                        IMAGE_KEY,
                        THIRD_PERSON_IMAGE_KEY,
                    )
                },
            }
            with torch.no_grad():
                raw_obs[PROGRESS_KEY] = progress_head(head_obs).reshape(
                    len(sample_ids),
                    1,
                )
        else:
            raw_obs[PROGRESS_KEY] = data.progress[starts]
    action_ids = data.chunk_indices[sample_ids]
    actions = data.actions[action_ids]
    action_is_pad = ~data.chunk_mask[sample_ids]
    return raw_obs_to_policy_batch(
        raw_obs,
        device=device,
        actions=actions,
        action_is_pad=action_is_pad,
        condition_on_progress=condition_on_progress,
    )


def _make_dagger_batch(
    samples: DaggerSamples,
    sample_ids: torch.Tensor,
    device: str | torch.device,
    condition_on_progress: bool = False,
    image_augment: ImageAugmentConfig | None = None,
    progress_head: nn.Module | None = None,
    use_predicted_progress: bool = False,
) -> dict[str, torch.Tensor]:
    images = samples.images[sample_ids].to(device).float() / 255.0
    if image_augment is not None:
        images = augment_wrist_images(images, image_augment)
    third_person_images = None
    if samples.third_person_images is not None:
        third_person_images = (
            samples.third_person_images[sample_ids].to(device).float() / 255.0
        )
        if image_augment is not None:
            third_person_images = augment_wrist_images(
                third_person_images,
                image_augment,
            )
    raw_obs = {
        OBS_STATE: samples.states[sample_ids],
        OBS_ENV_STATE: samples.env_states[sample_ids],
        IMAGE_KEY: images,
    }
    if third_person_images is not None:
        raw_obs[THIRD_PERSON_IMAGE_KEY] = third_person_images
    if condition_on_progress:
        if use_predicted_progress:
            if progress_head is None:
                raise ValueError(
                    "use_predicted_progress requires a supervised progress_head"
                )
            head_obs = {
                OBS_STATE: samples.states[sample_ids].to(device),
                OBS_ENV_STATE: samples.env_states[sample_ids].to(device),
                IMAGE_KEY: images,
            }
            if third_person_images is not None:
                head_obs[THIRD_PERSON_IMAGE_KEY] = third_person_images
            with torch.no_grad():
                raw_obs[PROGRESS_KEY] = progress_head(head_obs).reshape(
                    len(sample_ids),
                    1,
                )
        else:
            raw_obs[PROGRESS_KEY] = samples.progress[sample_ids]
    return raw_obs_to_policy_batch(
        raw_obs,
        device=device,
        actions=samples.actions[sample_ids],
        action_is_pad=torch.zeros(
            (len(sample_ids), CHUNK),
            dtype=torch.bool,
            device=device,
        ),
        condition_on_progress=condition_on_progress,
    )


def _slice_bc_batch(
    batch: dict[str, torch.Tensor | list[torch.Tensor]],
    indices: torch.Tensor,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """Slice a policy batch for auxiliary forward passes."""
    sliced: dict[str, torch.Tensor | list[torch.Tensor]] = {}
    for key, value in batch.items():
        if isinstance(value, list):
            sliced[key] = [item[indices] for item in value]
        else:
            sliced[key] = value[indices]
    return sliced


def _optimise_bc_batch(
    policy: ACTPolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    sample_weights: torch.Tensor,
    *,
    grad_clip: float,
    device: str | torch.device,
    prefix_projector: nn.Module | None = None,
    prefix_max_len: int = 0,
    prefix_probability: float = 0.0,
    prefix_self_probability: float = 0.0,
    prefix_weight: float = 1.0,
    boundary_weight: float = 0.0,
) -> tuple[float, float, float, float, float]:
    if policy.config.image_features:
        batch[OBS_IMAGES] = [
            batch[key] for key in policy.config.image_features
        ]
    actions_hat, (mu_hat, log_sigma_x2_hat) = policy.model(batch)
    abs_err = F.l1_loss(batch[ACTION], actions_hat, reduction="none")
    valid_mask = ~batch["action_is_pad"].unsqueeze(-1)
    raw_l1 = (abs_err * valid_mask).sum() / (
        valid_mask.sum() * abs_err.shape[-1]
    ).clamp_min(1)
    weighted_mask = valid_mask * sample_weights.to(device)[:, None, None]
    l1_loss = (abs_err * weighted_mask).sum() / (
        weighted_mask.sum() * abs_err.shape[-1]
    ).clamp_min(1)
    kld_loss = torch.zeros((), device=device)
    if policy.config.use_vae and log_sigma_x2_hat is not None:
        kld_loss = (
            -0.5
            * (
                1
                + log_sigma_x2_hat
                - mu_hat.pow(2)
                - log_sigma_x2_hat.exp()
            )
        ).sum(-1).mean()
    prefix_l1 = torch.zeros((), device=device)
    boundary_loss = torch.zeros((), device=device)
    prefix_max = min(
        int(prefix_max_len),
        int(policy.config.chunk_size) - 2,
    )
    if (
        prefix_projector is not None
        and prefix_max >= 2
        and prefix_probability > 0.0
    ):
        target = batch[ACTION]
        batch_size, steps, _ = target.shape
        active = (
            torch.rand(batch_size, device=device)
            < float(prefix_probability)
        ) & ~batch["action_is_pad"].all(dim=1)
        random_lengths = torch.randint(
            2,
            prefix_max + 1,
            (batch_size,),
            device=device,
        )
        prefix_len = torch.where(
            active,
            random_lengths,
            torch.zeros_like(random_lengths),
        )
        prefix_target = target.detach().clone()
        if prefix_self_probability > 0.0:
            use_self = (
                torch.rand(batch_size, device=device)
                < float(prefix_self_probability)
            ) & active
            # Deployment runs ACT with a zero CVAE latent.  Scheduled self
            # prefixes must come from that same distribution rather than the
            # action-conditioned training forward used for the ordinary BC
            # loss above.
            self_ids = torch.nonzero(use_self, as_tuple=False).flatten()
            if self_ids.numel() > 0:
                self_batch = _slice_bc_batch(batch, self_ids)
                with torch.no_grad():
                    predicted_prefix = conditioned_act_mean(
                        policy.model,
                        self_batch,
                        prefix_projector,
                    )
                positions = torch.arange(steps, device=device).unsqueeze(0)
                for row, sample_id in enumerate(self_ids.tolist()):
                    prefix_mask = (
                        positions < prefix_len[sample_id]
                    ).unsqueeze(-1)
                    prefix_target[sample_id] = torch.where(
                        prefix_mask,
                        predicted_prefix[row],
                        prefix_target[sample_id],
                    )
        prefix_prediction = conditioned_act_mean(
            policy.model,
            batch,
            prefix_projector,
            prefix=prefix_target,
            prefix_len=prefix_len,
        )
        positions = torch.arange(steps, device=device).unsqueeze(0)
        suffix_mask = positions >= prefix_len.unsqueeze(1)
        suffix_valid = suffix_mask.unsqueeze(-1) & valid_mask & active[:, None, None]
        prefix_err = F.l1_loss(
            target,
            prefix_prediction,
            reduction="none",
        )
        prefix_l1 = (prefix_err * suffix_valid).sum() / (
            suffix_valid.sum() * prefix_err.shape[-1]
        ).clamp_min(1)
        boundary_loss = cross_chunk_acceleration_loss(
            prefix_prediction,
            prefix_target,
            prefix_len,
        )

    loss = (
        l1_loss
        + kld_loss * policy.config.kl_weight
        + float(prefix_weight) * prefix_l1
        + float(boundary_weight) * boundary_loss
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    parameters = list(policy.parameters())
    if prefix_projector is not None:
        parameters.extend(prefix_projector.parameters())
    nn.utils.clip_grad_norm_(parameters, grad_clip)
    optimizer.step()
    return (
        float(l1_loss.detach()),
        float(raw_l1.detach()),
        float(kld_loss.detach()),
        float(prefix_l1.detach()),
        float(boundary_loss.detach()),
    )


def train_bc(
    policy: ACTPolicy,
    data: StackDatasetArrays,
    *,
    device: str | torch.device = "cpu",
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    grad_clip: float = 1.0,
    max_batches_per_epoch: int | None = None,
    critical_weight: float = 4.0,
    dagger_samples: DaggerSamples | None = None,
    dagger_repeat: int = 1,
    image_augment: ImageAugmentConfig | None = None,
    progress_head: nn.Module | None = None,
    use_predicted_progress: bool = False,
    prefix_projector: nn.Module | None = None,
    prefix_max_len: int = 0,
    prefix_probability: float = 0.0,
    prefix_self_probability: float = 0.0,
    prefix_weight: float = 1.0,
    boundary_weight: float = 0.0,
) -> dict[str, list[float]]:
    """Behavior-clone ACT, emphasizing grasp/release alignment chunks."""
    parameters = list(policy.get_optim_params())
    if prefix_projector is not None:
        parameters.append(
            {
                "params": list(prefix_projector.parameters()),
                "lr": float(learning_rate),
            }
        )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=policy.config.optimizer_weight_decay,
    )
    sample_weights = torch.ones(data.sample_count, dtype=torch.float32)
    if critical_weight > 1.0:
        close = data.actions[:, 7] < 0.02
        offset = 0
        for length in data.episode_lengths:
            episode_close = close[offset : offset + length]
            transitions = torch.nonzero(
                episode_close[1:] != episode_close[:-1],
                as_tuple=False,
            ).flatten() + 1
            for transition in transitions.tolist():
                # A sample predicts a transition when it starts up to CHUNK-1
                # frames earlier and its chunk contains the transition frame.
                for lookback in range(CHUNK):
                    sample = transition - lookback
                    if sample >= 0:
                        sample_weights[offset + sample] = torch.maximum(
                            sample_weights[offset + sample],
                            torch.tensor(float(critical_weight)),
                        )
            offset += length
        sample_weights = sample_weights / sample_weights.mean().clamp_min(1e-8)

    history: dict[str, list[float]] = {
        "l1": [],
        "kl": [],
        "raw_l1": [],
        "prefix_l1": [],
        "boundary_acc": [],
    }
    n = data.sample_count
    env_feature = getattr(policy.config, "env_state_feature", None)
    condition_on_progress = bool(
        env_feature is not None
        and int(env_feature.shape[0])
        == int(data.env_states.shape[1]) + PROGRESS_CONDITION_DIM
    )

    for epoch in range(epochs):
        policy.train()
        perm = torch.randperm(n)
        batches = 0
        l1_acc = kl_acc = 0.0
        raw_l1_acc = 0.0
        prefix_l1_acc = 0.0
        boundary_acc = 0.0
        examples = 0
        for i in range(0, n, batch_size):
            if max_batches_per_epoch is not None and batches >= max_batches_per_epoch:
                break
            ids = perm[i : i + batch_size]
            batch = _make_bc_batch(
                data,
                ids,
                device,
                condition_on_progress=condition_on_progress,
                image_augment=image_augment,
                progress_head=progress_head,
                use_predicted_progress=use_predicted_progress,
            )
            (
                l1_loss,
                raw_l1,
                kld_loss,
                prefix_l1,
                boundary_loss,
            ) = _optimise_bc_batch(
                policy,
                optimizer,
                batch,
                sample_weights[ids],
                grad_clip=grad_clip,
                device=device,
                prefix_projector=prefix_projector,
                prefix_max_len=prefix_max_len,
                prefix_probability=prefix_probability,
                prefix_self_probability=prefix_self_probability,
                prefix_weight=prefix_weight,
                boundary_weight=boundary_weight,
            )
            l1_acc += l1_loss * len(ids)
            raw_l1_acc += raw_l1 * len(ids)
            kl_acc += kld_loss * len(ids)
            prefix_l1_acc += prefix_l1 * len(ids)
            boundary_acc += boundary_loss * len(ids)
            examples += len(ids)
            batches += 1

        if dagger_samples is not None and dagger_samples.sample_count > 0:
            dagger_weights = torch.ones(
                dagger_samples.sample_count,
                dtype=torch.float32,
            )
            for _ in range(max(1, int(dagger_repeat))):
                dagger_perm = torch.randperm(dagger_samples.sample_count)
                for i in range(0, dagger_samples.sample_count, batch_size):
                    ids = dagger_perm[i : i + batch_size]
                    batch = _make_dagger_batch(
                        dagger_samples,
                        ids,
                        device,
                        condition_on_progress=condition_on_progress,
                        image_augment=image_augment,
                        progress_head=progress_head,
                        use_predicted_progress=use_predicted_progress,
                    )
                    (
                        l1_loss,
                        raw_l1,
                        kld_loss,
                        prefix_l1,
                        boundary_loss,
                    ) = _optimise_bc_batch(
                        policy,
                        optimizer,
                        batch,
                        dagger_weights[ids],
                        grad_clip=grad_clip,
                        device=device,
                        prefix_projector=prefix_projector,
                        prefix_max_len=prefix_max_len,
                        prefix_probability=prefix_probability,
                        prefix_self_probability=prefix_self_probability,
                        prefix_weight=prefix_weight,
                        boundary_weight=boundary_weight,
                    )
                    l1_acc += l1_loss * len(ids)
                    raw_l1_acc += raw_l1 * len(ids)
                    kl_acc += kld_loss * len(ids)
                    prefix_l1_acc += prefix_l1 * len(ids)
                    boundary_acc += boundary_loss * len(ids)
                    examples += len(ids)
        history["l1"].append(l1_acc / max(1, examples))
        history["raw_l1"].append(raw_l1_acc / max(1, examples))
        history["kl"].append(kl_acc / max(1, examples))
        history["prefix_l1"].append(prefix_l1_acc / max(1, examples))
        history["boundary_acc"].append(boundary_acc / max(1, examples))
        print(
            f"BC epoch {epoch + 1}/{epochs}: "
            f"l1={history['l1'][-1]:.6f} "
            f"raw_l1={history['raw_l1'][-1]:.6f} "
            f"kl={history['kl'][-1]:.6f} "
            f"prefix_l1={history['prefix_l1'][-1]:.6f} "
            f"boundary_acc={history['boundary_acc'][-1]:.6f}"
            + (
                f" dagger={dagger_samples.sample_count}"
                if dagger_samples is not None
                else ""
            )
        )
    return history


def conditioned_act_mean(
    model,
    policy_batch: dict[str, torch.Tensor],
    prefix_projector: nn.Module | None,
    *,
    prefix: torch.Tensor | None = None,
    prefix_len: int | torch.Tensor = 0,
) -> torch.Tensor:
    """Run ACT with zero-latent inference and optional committed-prefix queries.

    ``prefix_len`` may be a scalar or one length per batch item.  Using a
    per-sample tensor is required for boundary-conditioned behavior-cloning
    batches and for scheduled self-prefix sampling.
    """
    state = policy_batch[OBS_STATE]
    batch = state.shape[0]
    latent = torch.zeros(
        batch,
        model.config.latent_dim,
        device=state.device,
        dtype=state.dtype,
    )
    tokens = [model.encoder_latent_input_proj(latent)]
    pos_embed = list(model.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
    if model.config.robot_state_feature:
        tokens.append(model.encoder_robot_state_input_proj(state))
    if model.config.env_state_feature:
        tokens.append(
            model.encoder_env_state_input_proj(policy_batch[OBS_ENV_STATE])
        )
    for image in policy_batch[OBS_IMAGES]:
        features = model.backbone(image)["feature_map"]
        camera_pos = model.encoder_cam_feat_pos_embed(features).to(
            dtype=features.dtype
        )
        features = model.encoder_img_feat_input_proj(features)
        camera_tokens = (
            features.permute(0, 2, 3, 1)
            .reshape(batch, -1, features.shape[1])
            .permute(1, 0, 2)
        )
        camera_pos = (
            camera_pos.permute(0, 2, 3, 1)
            .reshape(camera_pos.shape[0], -1, camera_pos.shape[1])
            .permute(1, 0, 2)
        )
        tokens.extend(list(camera_tokens))
        pos_embed.extend(list(camera_pos))

    encoder_out = model.encoder(
        torch.stack(tokens, dim=0),
        pos_embed=torch.stack(pos_embed, dim=0),
    )
    encoder_pos_embed = torch.stack(pos_embed, dim=0)
    decoder_in = torch.zeros(
        model.config.chunk_size,
        batch,
        model.config.dim_model,
        dtype=encoder_pos_embed.dtype,
        device=state.device,
    )
    if prefix is not None:
        if prefix_projector is None:
            raise ValueError("prefix conditioning requires prefix_projector")
        prefix = prefix[:, : model.config.chunk_size]
        prefix_emb = prefix_projector(prefix).transpose(0, 1)
        if isinstance(prefix_len, int):
            length = max(0, min(prefix_len, model.config.chunk_size))
            decoder_in[:length] = prefix_emb[:length]
        else:
            lengths = torch.as_tensor(
                prefix_len,
                device=state.device,
                dtype=torch.long,
            ).clamp(0, model.config.chunk_size)
            positions = torch.arange(
                model.config.chunk_size,
                device=state.device,
            ).unsqueeze(1)
            mask = positions < lengths.unsqueeze(0)
            decoder_in = torch.where(
                mask.unsqueeze(-1),
                prefix_emb,
                decoder_in,
            )

    decoder_out = model.decoder(
        decoder_in,
        encoder_out,
        encoder_pos_embed=encoder_pos_embed,
        decoder_pos_embed=model.decoder_pos_embed.weight.unsqueeze(1),
    )
    return model.action_head(decoder_out.transpose(0, 1))


def make_reference_mean(
    policy: ACTPolicy,
    device: str | torch.device = "cpu",
    prefix_projector: nn.Module | None = None,
):
    """Return the frozen deterministic ACT mean in scaled action units."""
    model = policy.model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    def reference_mean(
        policy_batch: dict[str, torch.Tensor],
        *,
        prefix: torch.Tensor | None = None,
        prefix_len: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        with torch.no_grad():
            if prefix is not None and int(torch.as_tensor(prefix_len).max().item()) > 0:
                actions = conditioned_act_mean(
                    model,
                    policy_batch,
                    prefix_projector,
                    prefix=prefix,
                    prefix_len=prefix_len,
                )
            else:
                actions, _ = model(policy_batch)
        return actions

    return reference_mean


class LeRobotWristChunkActor(nn.Module):
    """Gaussian chunk actor whose mean is a wrist-image LeRobot ACT model."""

    def __init__(
        self,
        policy: ACTPolicy,
        *,
        device: str | torch.device = "cpu",
        init_std: float = 0.01,
        gripper_std: float = 0.05,
        ref_mean_fn=None,
        joint_max_deviation: float = 0.01,
        gripper_max_deviation: float = 0.1,
        num_advantage_classes: int = 0,
        condition_on_progress: bool = False,
    ):
        super().__init__()
        self.model = copy.deepcopy(policy.model).to(device)
        self.model.eval()
        self.model.requires_grad_(True)
        self.model.prefix_proj = nn.Linear(ACTION_DIM, self.model.config.dim_model)

        if num_advantage_classes not in (0,) and num_advantage_classes < 3:
            raise ValueError("num_advantage_classes must be 0 or at least 3")
        self.num_advantage_classes = int(num_advantage_classes)
        self.condition_on_progress = bool(condition_on_progress)
        if self.num_advantage_classes > 0:
            self.advantage_embedding = nn.Embedding(
                self.num_advantage_classes,
                self.model.config.dim_model,
            )
            nn.init.zeros_(self.advantage_embedding.weight)
        else:
            self.advantage_embedding = None

        std = torch.full((ACTION_DIM,), float(init_std), dtype=torch.float32)
        std[7] = float(gripper_std)
        self.log_std = nn.Parameter(std.log())

        self.ref_mean_fn = ref_mean_fn
        if isinstance(joint_max_deviation, torch.Tensor):
            max_dev = joint_max_deviation.float().clone()
            max_dev[7] = float(gripper_max_deviation)
        else:
            max_dev = torch.full((ACTION_DIM,), float(joint_max_deviation), dtype=torch.float32)
            max_dev[7] = float(gripper_max_deviation)
        self.register_buffer("max_deviation", max_dev)
        self.eval()

    @property
    def neutral_advantage_class(self) -> int:
        if self.num_advantage_classes < 3:
            raise ValueError("actor has no advantage conditioning")
        return (self.num_advantage_classes - 1) // 2

    @property
    def positive_advantage_class(self) -> int:
        if self.num_advantage_classes < 3:
            raise ValueError("actor has no advantage conditioning")
        return self.num_advantage_classes - 1

    def _advantage_tensor(
        self,
        advantage_class: int | torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.advantage_embedding is None:
            if advantage_class is not None:
                raise ValueError("actor has no advantage conditioning")
            return None
        if advantage_class is None:
            advantage_class = self.neutral_advantage_class
        cls = torch.as_tensor(advantage_class, device=device, dtype=torch.long)
        if cls.ndim == 0:
            cls = cls.expand(batch_size)
        if cls.ndim != 1 or cls.shape[0] != batch_size:
            raise ValueError("advantage_class must be scalar or have shape [batch]")
        return cls.clamp(0, self.num_advantage_classes - 1)

    def _encode_out(
        self,
        policy_batch: dict[str, torch.Tensor],
        advantage_class: int | torch.Tensor | None = None,
    ):
        model = self.model
        state = policy_batch[OBS_STATE]
        b = state.shape[0]
        latent = torch.zeros(b, model.config.latent_dim, device=state.device)

        latent_token = model.encoder_latent_input_proj(latent)
        cls = self._advantage_tensor(advantage_class, b, state.device)
        if cls is not None and self.advantage_embedding is not None:
            latent_token = latent_token + self.advantage_embedding(cls)
        tokens = [latent_token]
        pos_embed = list(model.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        if model.config.robot_state_feature:
            tokens.append(model.encoder_robot_state_input_proj(state))
        if model.config.env_state_feature:
            tokens.append(model.encoder_env_state_input_proj(policy_batch[OBS_ENV_STATE]))

        for img in policy_batch[OBS_IMAGES]:
            cam_features = model.backbone(img)["feature_map"]
            cam_pos = model.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
            cam_features = model.encoder_img_feat_input_proj(cam_features)
            cam_tokens = cam_features.permute(0, 2, 3, 1).reshape(b, -1, cam_features.shape[1])
            cam_tokens = cam_tokens.permute(1, 0, 2)  # (H*W, B, D)
            # ACT's 2-D sinusoidal embedding has a singleton batch dimension
            # (1, C, H, W).  Flattening H*W therefore yields (H*W, 1, D),
            # which broadcasts across the batch like LeRobot's original path.
            cam_pos = cam_pos.permute(0, 2, 3, 1).reshape(cam_pos.shape[0], -1, cam_pos.shape[1])
            cam_pos = cam_pos.permute(1, 0, 2)  # (H*W, 1, D)
            tokens.extend(list(cam_tokens))
            pos_embed.extend(list(cam_pos))

        tokens = torch.stack(tokens, dim=0)
        pos_embed = torch.stack(pos_embed, dim=0)
        return model.encoder(tokens, pos_embed=pos_embed), pos_embed

    def mean_raw(
        self,
        policy_batch: dict[str, torch.Tensor],
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
        advantage_class: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        model = self.model
        encoder_out, encoder_pos_embed = self._encode_out(
            policy_batch,
            advantage_class=advantage_class,
        )
        state = policy_batch[OBS_STATE]
        b = state.shape[0]
        decoder_in = torch.zeros(
            model.config.chunk_size,
            b,
            model.config.dim_model,
            dtype=encoder_pos_embed.dtype,
            device=state.device,
        )
        if prefix is not None and prefix_len > 0:
            d = min(prefix_len, model.config.chunk_size)
            decoder_in[:d] = model.prefix_proj(prefix[:, :d]).transpose(0, 1)

        decoder_out = model.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_pos_embed,
            decoder_pos_embed=model.decoder_pos_embed.weight.unsqueeze(1),
        )
        actions = model.action_head(decoder_out.transpose(0, 1))
        return actions

    def mean(
        self,
        policy_batch: dict[str, torch.Tensor],
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
        advantage_class: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        actions = self.mean_raw(
            policy_batch,
            prefix=prefix,
            prefix_len=prefix_len,
            advantage_class=advantage_class,
        )
        if self.ref_mean_fn is not None:
            reference = self.ref_mean_fn(
                policy_batch,
                prefix=prefix,
                prefix_len=prefix_len,
            )
            deviation = (actions - reference).clamp(-self.max_deviation, self.max_deviation)
            actions = reference + deviation
        return actions

    def _std(self) -> torch.Tensor:
        return self.log_std.exp().clamp(min=1e-4, max=1.0)

    def _std_for_batch(
        self,
        policy_batch: dict[str, torch.Tensor],
        mean: torch.Tensor,
    ) -> torch.Tensor:
        """State-dependent exploration scale used by sampling and log-prob."""
        std = self._std().to(device=mean.device, dtype=mean.dtype)
        std = std.view(1, 1, ACTION_DIM).expand_as(mean).clone()
        state = policy_batch.get(OBS_STATE)
        if state is not None and state.shape[-1] >= ROBOT_STATE_DIM:
            # Near grasp/release the finger aperture is close to zero.  Lower
            # joint and gripper noise there to protect contact formation.
            finger = state[:, ROBOT_STATE_DIM - 1].clamp(0.0, 0.04) / 0.04
            joint_scale = (0.5 + 0.5 * finger).view(-1, 1, 1)
            gripper_scale = (0.25 + 0.75 * finger).view(-1, 1, 1)
            std[:, :, :7] = std[:, :, :7] * joint_scale
            std[:, :, 7:] = std[:, :, 7:] * gripper_scale
        return std

    def trust_region_loss(
        self,
        actions: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Normalized squared deviation relative to the hard BC clamp."""
        tolerance = self.max_deviation.to(
            device=actions.device,
            dtype=actions.dtype,
        ).view(1, 1, ACTION_DIM)
        return ((actions - reference) / tolerance).pow(2).mean()

    def set_trainable_scope(
        self,
        *,
        freeze_backbone: bool,
        train_prefix_projector: bool = True,
    ) -> None:
        """Optionally freeze the ACT trunk for conservative RL adaptation."""
        if not freeze_backbone:
            return
        if self.advantage_embedding is None:
            raise ValueError(
                "freeze_backbone requires an advantage-conditioned actor"
            )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if train_prefix_projector and hasattr(self.model, "prefix_proj"):
            self.model.prefix_proj.requires_grad_(True)
        self.log_std.requires_grad_(False)

    def sample(
        self,
        policy_batch: dict[str, torch.Tensor],
        c: int,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
        advantage_class: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean(
            policy_batch,
            prefix=prefix,
            prefix_len=prefix_len,
            advantage_class=advantage_class,
        )[:, :c]
        dist = Normal(mean, self._std_for_batch(policy_batch, mean))
        sample = dist.rsample()
        logp = dist.log_prob(sample).sum(dim=(-1, -2))
        return sample, logp

    def log_prob(
        self,
        policy_batch: dict[str, torch.Tensor],
        actions: torch.Tensor,
        prefix: torch.Tensor | None = None,
        prefix_len: int = 0,
        advantage_class: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        mean = self.mean(
            policy_batch,
            prefix=prefix,
            prefix_len=prefix_len,
            advantage_class=advantage_class,
        )[
            :, : actions.shape[1]
        ]
        return Normal(
            mean,
            self._std_for_batch(policy_batch, mean),
        ).log_prob(actions).sum(dim=(-1, -2))


class WristProgressHead(nn.Module):
    """Supervised 0-1 completion/value head from robot state and camera views.

    New dual-view models use wrist + third-person images and do not consume
    privileged block poses or yaw.  ``use_env_state`` and the single-camera
    path remain for loading legacy checkpoints.
    """

    def __init__(
        self,
        use_env_state: bool = True,
        hidden: int = 64,
        env_state_dim: int = ENV_STATE_DIM,
        use_third_person: bool = False,
    ):
        super().__init__()
        self.use_env_state = use_env_state
        self.use_third_person = bool(use_third_person)
        self.register_buffer("state_scale", STATE_SCALE.view(1, -1))
        self.register_buffer("image_mean", IMAGE_MEAN)
        self.register_buffer("image_std", IMAGE_STD)
        self.image_net = nn.Sequential(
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
        self.third_image_net = (
            copy.deepcopy(self.image_net)
            if self.use_third_person
            else None
        )
        feature_dim = (
            ROBOT_STATE_DIM
            + (env_state_dim if use_env_state else 0)
            + 32 * 4 * (2 if self.use_third_person else 1)
        )
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, raw_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        state = (
            raw_obs[OBS_STATE][..., :ROBOT_STATE_DIM].float()
            * self.state_scale
        )
        image = raw_obs[IMAGE_KEY]
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        else:
            image = image.float()
        image = (image - self.image_mean) / self.image_std
        features = [state, self.image_net(image)]
        if self.use_third_person:
            third_person = raw_obs[THIRD_PERSON_IMAGE_KEY]
            if third_person.dtype == torch.uint8:
                third_person = third_person.float() / 255.0
            else:
                third_person = third_person.float()
            third_person = (
                third_person - self.image_mean
            ) / self.image_std
            features.append(self.third_image_net(third_person))
        if self.use_env_state:
            features.append(raw_obs[OBS_ENV_STATE].float())
        return self.net(torch.cat(features, dim=-1))


# New dual-camera checkpoints use this more accurate name.  Keep the original
# class name as an alias so existing checkpoint loading code stays compatible.
StackProgressHead = WristProgressHead


def train_progress_head(
    data: StackDatasetArrays,
    *,
    use_env_state: bool = True,
    device: str | torch.device = "cpu",
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    image_augment: ImageAugmentConfig | None = None,
    dagger_samples: DaggerSamples | None = None,
    dagger_repeat: int = 1,
    init_head: WristProgressHead | None = None,
) -> tuple[WristProgressHead, list[float]]:
    use_third_person = data.third_person_images is not None
    head = WristProgressHead(
        use_env_state=use_env_state,
        env_state_dim=int(data.env_states.shape[1]),
        use_third_person=use_third_person,
    ).to(device)
    if init_head is not None:
        head.load_state_dict(init_head.state_dict())
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate)
    n = data.frame_count
    history: list[float] = []
    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(n)
        mse_acc = bce_acc = 0.0
        count = 0
        for i in range(0, n, batch_size):
            ids = perm[i : i + batch_size]
            images = data.images[ids].to(device).float() / 255.0
            third_person_images = None
            if use_third_person:
                assert data.third_person_images is not None
                third_person_images = (
                    data.third_person_images[ids]
                    .to(device)
                    .float()
                    / 255.0
                )
            if image_augment is not None:
                images = augment_wrist_images(images, image_augment)
                if third_person_images is not None:
                    third_person_images = augment_wrist_images(
                        third_person_images,
                        image_augment,
                    )
            raw_obs = {
                OBS_STATE: data.states[ids].to(device),
                OBS_ENV_STATE: data.env_states[ids].to(device),
                IMAGE_KEY: images,
            }
            if third_person_images is not None:
                raw_obs[THIRD_PERSON_IMAGE_KEY] = third_person_images
            target = data.progress[ids].to(device)
            pred = head(raw_obs)
            mse = F.mse_loss(pred, target)
            bce = F.binary_cross_entropy(pred.clamp(1e-5, 1 - 1e-5), target)
            loss = mse + 0.1 * bce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            mse_acc += float(mse.item()) * len(ids)
            bce_acc += float(bce.item()) * len(ids)
            count += len(ids)
        if dagger_samples is not None and dagger_samples.sample_count > 0:
            for _ in range(max(1, int(dagger_repeat))):
                dagger_perm = torch.randperm(dagger_samples.sample_count)
                for i in range(
                    0,
                    dagger_samples.sample_count,
                    batch_size,
                ):
                    ids = dagger_perm[i : i + batch_size]
                    images = (
                        dagger_samples.images[ids]
                        .to(device)
                        .float()
                        / 255.0
                    )
                    third_person_images = None
                    if use_third_person:
                        assert (
                            dagger_samples.third_person_images
                            is not None
                        )
                        third_person_images = (
                            dagger_samples.third_person_images[ids]
                            .to(device)
                            .float()
                            / 255.0
                        )
                    if image_augment is not None:
                        images = augment_wrist_images(
                            images,
                            image_augment,
                        )
                        if third_person_images is not None:
                            third_person_images = augment_wrist_images(
                                third_person_images,
                                image_augment,
                            )
                    raw_obs = {
                        OBS_STATE: dagger_samples.states[ids].to(device),
                        OBS_ENV_STATE: (
                            dagger_samples.env_states[ids].to(device)
                        ),
                        IMAGE_KEY: images,
                    }
                    if third_person_images is not None:
                        raw_obs[THIRD_PERSON_IMAGE_KEY] = (
                            third_person_images
                        )
                    target = dagger_samples.progress[ids].to(device)
                    pred = head(raw_obs)
                    mse = F.mse_loss(pred, target)
                    bce = F.binary_cross_entropy(
                        pred.clamp(1e-5, 1 - 1e-5),
                        target,
                    )
                    loss = mse + 0.1 * bce
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    mse_acc += float(mse.item()) * len(ids)
                    bce_acc += float(bce.item()) * len(ids)
                    count += len(ids)
        history.append(mse_acc / max(1, count))
        print(
            f"progress epoch {epoch + 1}/{epochs}: "
            f"mse={history[-1]:.6f} bce={bce_acc / max(1, count):.5f}"
        )
    head.eval()
    return head, history


@torch.no_grad()
def evaluate_progress_head(
    head: WristProgressHead,
    data: StackDatasetArrays,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 256,
) -> float:
    head.eval()
    abs_err = 0.0
    for i in range(0, data.frame_count, batch_size):
        ids = torch.arange(i, min(i + batch_size, data.frame_count))
        raw_obs = {
            OBS_STATE: data.states[ids].to(device),
            OBS_ENV_STATE: data.env_states[ids].to(device),
            IMAGE_KEY: data.images[ids].to(device).float() / 255.0,
        }
        if data.third_person_images is not None:
            raw_obs[THIRD_PERSON_IMAGE_KEY] = (
                data.third_person_images[ids]
                .to(device)
                .float()
                / 255.0
            )
        pred = head(raw_obs)
        target = data.progress[ids].to(device)
        abs_err += float((pred - target).abs().sum().item())
    return abs_err / max(1, data.frame_count)
