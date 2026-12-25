#!/usr/bin/env python3
"""Closed-loop DAgger for the observable dual-view LeRobot ACT stack policy.

The student is the current no-contact ACT checkpoint.  At every policy update
we record its visited state, both camera images, and an expert action chunk:

* successful student trajectories keep their own action chunks;
* failed states near the demonstration manifold use inverse-distance kNN
  action chunks from the 500 demonstrations;
* far failed states seed a coherent scripted IK recovery trajectory.

The demonstrations and collected DAgger samples are then jointly fine-tuned
with the same visual progress conditioning, prefix conditioning, chunk queue,
and image augmentation used during deployment.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.franka_stack_env import (
    FrankaStackEnv,
    StackConfig,
    ThirdPersonCameraRenderer,
    WristCameraRenderer,
    load_stack_model,
)
from src.lerobot_stack_act import (
    ACTION_DIM,
    CHUNK,
    EXEC,
    IMAGE_KEY,
    PROGRESS_KEY,
    ROBOT_STATE_DIM,
    THIRD_PERSON_IMAGE_KEY,
    DaggerSamples,
    StackDatasetArrays,
    WristProgressHead,
    build_stack_act_config,
    conditioned_act_mean,
    load_stack_dataset,
    progress_stage_id,
    raw_obs_to_policy_batch,
    scale_actions,
    train_bc,
    train_progress_head,
    unscale_actions,
)
from src.lerobot_stack_eval import evaluate_policy, selection_score
from src.stack_chunk_controller import (
    ChunkExecutionConfig,
    ChunkedActionController,
)
from src.stack_image_augment import ImageAugmentConfig
from src.stack_recovery import ScriptedRecoveryPlanner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--collect-episodes", type=int, default=32)
    parser.add_argument("--epochs-per-round", type=int, default=3)
    parser.add_argument("--dagger-repeat", type=int, default=4)
    parser.add_argument(
        "--progress-epochs-per-round",
        type=int,
        default=0,
        help="retrain the visual progress head on demos plus DAgger samples",
    )
    parser.add_argument(
        "--dagger-progress-repeat",
        type=int,
        default=16,
        help="oversampling factor for hard closed-loop progress samples",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--critical-weight", type=float, default=8.0)
    parser.add_argument(
        "--randomize-positions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override broad position randomization stored in the checkpoint",
    )
    parser.add_argument(
        "--position-x-range",
        nargs=2,
        type=float,
        default=None,
        metavar=("X_MIN", "X_MAX"),
    )
    parser.add_argument(
        "--position-y-range",
        nargs=2,
        type=float,
        default=None,
        metavar=("Y_MIN", "Y_MAX"),
    )
    parser.add_argument("--min-block-separation", type=float, default=None)
    parser.add_argument("--min-stack-clearance", type=float, default=None)
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--max-neighbor-distance", type=float, default=2.5)
    parser.add_argument("--recovery-steps", type=int, default=80)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument(
        "--init-dagger-samples",
        type=Path,
        default=None,
        help="optional saved dagger_round_*.pt to reuse before round 1",
    )
    parser.add_argument(
        "--image-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--image-augment-strength", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def observable_features(
    states: torch.Tensor,
    env_states: torch.Tensor,
    progress: torch.Tensor,
) -> torch.Tensor:
    """Build a matched feature vector for demonstration-state retrieval."""
    robot = states.float().clone()
    robot[:, 7] *= 10.0
    env = env_states.float().clone()
    if env.shape[1] >= 19:
        env[:, 15] *= 3.0
        env[:, 16:19] *= 2.0
    elif env.shape[1] >= 7:
        env[:, 6] *= 3.0
    stage = torch.tensor(
        [progress_stage_id(float(value)) for value in progress.reshape(-1)],
        dtype=torch.long,
    )
    stage_one_hot = torch.nn.functional.one_hot(stage, num_classes=4).float()
    normalized_progress = progress.float().reshape(-1, 1).clamp(0.0, 1.0)
    return torch.cat(
        [robot, env, normalized_progress * 5.0, stage_one_hot * 2.0],
        dim=-1,
    )


class DemoNearestIndex:
    """Stage-aware inverse-distance kNN over demonstrations and DAgger data."""

    def __init__(
        self,
        data: StackDatasetArrays,
        *,
        neighbors: int,
        exec_steps: int,
    ) -> None:
        self.neighbors = max(1, int(neighbors))
        self.valid_ids = torch.nonzero(
            data.chunk_mask[:, :exec_steps].all(dim=1),
            as_tuple=False,
        ).flatten()
        features = observable_features(
            data.states[self.valid_ids],
            data.env_states[self.valid_ids],
            data.progress[self.valid_ids],
        )
        self.mean = features.mean(dim=0)
        self.std = features.std(dim=0).clamp_min(0.05)
        self.features = (features - self.mean) / self.std
        self.base_stages = torch.tensor(
            [
                progress_stage_id(float(value))
                for value in data.progress[self.valid_ids].reshape(-1)
            ],
            dtype=torch.long,
        )
        self.base_actions = data.actions[
            data.chunk_indices[self.valid_ids]
        ].float()
        self.extra_features: list[torch.Tensor] = []
        self.extra_actions: list[torch.Tensor] = []
        self.extra_stages: list[int] = []

    def add_successes(self, samples: DaggerSamples) -> None:
        if samples.sample_count == 0:
            return
        raw = observable_features(
            samples.states,
            samples.env_states,
            samples.progress,
        )
        normalized = (raw - self.mean) / self.std
        for index in range(samples.sample_count):
            self.extra_features.append(normalized[index].clone())
            self.extra_actions.append(samples.actions[index].clone())
            self.extra_stages.append(
                progress_stage_id(float(samples.progress[index].item()))
            )

    def query(
        self,
        obs: np.ndarray,
        progress: float,
    ) -> tuple[torch.Tensor, float]:
        raw = observable_features(
            torch.from_numpy(obs[:ROBOT_STATE_DIM]).unsqueeze(0),
            torch.from_numpy(obs[ROBOT_STATE_DIM:]).unsqueeze(0),
            torch.tensor([progress]),
        )
        query = (raw - self.mean) / self.std
        base_distances = (self.features - query).square().sum(dim=1)
        if self.extra_features:
            extra = torch.stack(self.extra_features)
            extra_distances = (extra - query).square().sum(dim=1)
            all_distances = torch.cat([base_distances, extra_distances])
            all_stages = torch.cat(
                [
                    self.base_stages,
                    torch.tensor(self.extra_stages, dtype=torch.long),
                ]
            )
        else:
            all_distances = base_distances
            all_stages = self.base_stages

        stage = progress_stage_id(progress)
        stage_mask = all_stages == stage
        if bool(stage_mask.any()):
            candidates = torch.nonzero(
                stage_mask,
                as_tuple=False,
            ).flatten()
        else:
            candidates = torch.arange(all_distances.numel())
        candidate_distances = all_distances[candidates]
        count = min(self.neighbors, candidate_distances.numel())
        values, local_indices = torch.topk(
            candidate_distances,
            k=count,
            largest=False,
        )
        source_indices = candidates[local_indices]
        actions = []
        base_count = base_distances.numel()
        for index in source_indices.tolist():
            if index < base_count:
                actions.append(self.base_actions[index])
            else:
                actions.append(
                    self.extra_actions[index - base_count].float()
                )
        distances = values.sqrt().clamp_min(1e-4)
        weights = (
            1.0 / (distances + 0.05)
        ).unsqueeze(-1).unsqueeze(-1)
        stacked = torch.stack(actions)
        weighted_action = (stacked * weights).sum(dim=0) / weights.sum()
        return weighted_action, float(distances[0])


def empty_dagger(
    env_state_dim: int,
    image_size: int,
    use_third_person: bool,
) -> DaggerSamples:
    return DaggerSamples(
        states=torch.empty(0, ROBOT_STATE_DIM, dtype=torch.float32),
        env_states=torch.empty(0, env_state_dim, dtype=torch.float32),
        images=torch.empty(
            0,
            3,
            image_size,
            image_size,
            dtype=torch.uint8,
        ),
        actions=torch.empty(0, CHUNK, ACTION_DIM, dtype=torch.float32),
        progress=torch.empty(0, 1, dtype=torch.float32),
        third_person_images=(
            torch.empty(
                0,
                3,
                image_size,
                image_size,
                dtype=torch.uint8,
            )
            if use_third_person
            else None
        ),
    )


def concat_dagger(
    previous: DaggerSamples | None,
    new: DaggerSamples,
    *,
    use_third_person: bool,
) -> DaggerSamples:
    if previous is None or previous.sample_count == 0:
        return new
    if new.sample_count == 0:
        return previous
    third_person = None
    if use_third_person:
        assert previous.third_person_images is not None
        assert new.third_person_images is not None
        third_person = torch.cat(
            [previous.third_person_images, new.third_person_images]
        )
    return DaggerSamples(
        states=torch.cat([previous.states, new.states]),
        env_states=torch.cat([previous.env_states, new.env_states]),
        images=torch.cat([previous.images, new.images]),
        actions=torch.cat([previous.actions, new.actions]),
        progress=torch.cat([previous.progress, new.progress]),
        third_person_images=third_person,
    )


def load_dagger_samples(path: Path) -> DaggerSamples:
    saved = torch.load(path, map_location="cpu")
    return DaggerSamples(
        states=saved["states"].float(),
        env_states=saved["env_states"].float(),
        images=saved["images"].to(torch.uint8),
        actions=saved["actions"].float(),
        progress=saved["progress"].float(),
        third_person_images=(
            saved["third_person_images"].to(torch.uint8)
            if "third_person_images" in saved
            else None
        ),
    )


def stack_config_from_checkpoint(
    checkpoint_config: dict[str, Any],
) -> StackConfig:
    include_yaw = bool(checkpoint_config.get("include_yaw", True))
    env_dim = int(checkpoint_config.get("env_state_dim", 7))
    return StackConfig(
        randomize=True,
        randomize_positions=bool(
            checkpoint_config.get("randomize_positions", False)
        ),
        position_x_range=tuple(
            checkpoint_config.get("position_x_range", (0.34, 0.62))
        ),
        position_y_range=tuple(
            checkpoint_config.get("position_y_range", (-0.07, 0.20))
        ),
        min_block_separation=float(
            checkpoint_config.get("min_block_separation", 0.095)
        ),
        min_stack_clearance=float(
            checkpoint_config.get("min_stack_clearance", 0.090)
        ),
        randomize_yaw=include_yaw,
        include_yaw=include_yaw,
        include_block_state=env_dim >= 16,
        require_grasp_alignment=include_yaw,
        grasp_mode=str(checkpoint_config.get("grasp_mode", "contact")),
        randomize_background=bool(
            checkpoint_config.get("randomize_background", True)
        ),
    )


def predict_progress(
    progress_head: WristProgressHead,
    raw_obs: dict[str, torch.Tensor],
    device: str | torch.device,
) -> float:
    head_obs = {
        key: value.to(device)
        for key, value in raw_obs.items()
    }
    with torch.no_grad():
        return float(progress_head(head_obs).reshape(-1)[0].item())


@torch.inference_mode()
def collect_recovery_rollout(
    snapshot: dict[str, Any],
    *,
    cfg: StackConfig,
    model,
    image_size: int,
    max_steps: int,
    exec_steps: int,
    use_third_person: bool,
) -> tuple[DaggerSamples, int]:
    """Execute a coherent scripted IK continuation from a far failed state."""
    env = FrankaStackEnv(cfg, seed=0, model=model)
    env.restore(snapshot)
    wrist = WristCameraRenderer(model, size=image_size)
    third_renderer = (
        ThirdPersonCameraRenderer(model, size=image_size)
        if use_third_person
        else None
    )
    planner = ScriptedRecoveryPlanner(env, chunk_size=CHUNK)
    states, envs, images, actions, progress = [], [], [], [], []
    third_images: list[torch.Tensor] = []
    steps = 0
    try:
        while steps < max_steps and not env.success():
            wrist_rgb = wrist.render(env.data)
            wrist_u8 = torch.from_numpy(
                wrist_rgb.transpose(2, 0, 1).copy()
            ).to(torch.uint8)
            if third_renderer is not None:
                third_rgb = third_renderer.render(env.data)
                third_images.append(
                    torch.from_numpy(
                        third_rgb.transpose(2, 0, 1).copy()
                    ).to(torch.uint8)
                )
            obs = env.observe()
            states.append(
                torch.from_numpy(obs[:ROBOT_STATE_DIM].copy()).float()
            )
            envs.append(
                torch.from_numpy(obs[ROBOT_STATE_DIM:].copy()).float()
            )
            images.append(wrist_u8)
            progress.append(
                torch.tensor([env.progress()], dtype=torch.float32)
            )
            chunk = torch.from_numpy(planner.action_chunk()).float()
            actions.append(chunk)
            for action in chunk[:exec_steps]:
                if steps >= max_steps or env.success():
                    break
                env.step(action.cpu().numpy())
                steps += 1
    finally:
        wrist.close()
        if third_renderer is not None:
            third_renderer.close()
    if not states:
        env_dim = int(env.observe().shape[0] - ROBOT_STATE_DIM)
        return empty_dagger(env_dim, image_size, use_third_person), 0
    samples = DaggerSamples(
        states=torch.stack(states),
        env_states=torch.stack(envs),
        images=torch.stack(images),
        actions=torch.stack(actions),
        progress=torch.stack(progress),
        third_person_images=(
            torch.stack(third_images)
            if use_third_person and third_images
            else None
        ),
    )
    return samples, steps


@torch.inference_mode()
def collect_dagger_round(
    policy: ACTPolicy,
    progress_head: WristProgressHead,
    prefix_projector: torch.nn.Module | None,
    data: StackDatasetArrays,
    index: DemoNearestIndex,
    *,
    n_episodes: int,
    seed: int,
    image_size: int,
    device: str | torch.device,
    checkpoint_config: dict[str, Any],
    max_neighbor_distance: float,
    recovery_steps: int,
    exec_steps: int,
    overlap_steps: int,
    joint_smoothing_alpha: float,
) -> tuple[DaggerSamples, DaggerSamples, list[dict[str, Any]]]:
    model = load_stack_model()
    cfg = stack_config_from_checkpoint(checkpoint_config)
    use_third_person = bool(
        checkpoint_config.get("use_third_person", True)
    )
    condition_on_progress = bool(
        checkpoint_config.get("condition_on_progress", True)
    )
    visual_progress_condition = bool(
        checkpoint_config.get("visual_progress_condition", True)
    )
    use_prefix = bool(
        checkpoint_config.get("prefix_conditioning", False)
        and prefix_projector is not None
    )
    policy.eval()
    progress_head.eval()
    env_state_dim = int(data.env_states.shape[1])

    states, envs, images, actions, progress = [], [], [], [], []
    third_images: list[torch.Tensor] = []
    success_states, success_envs, success_images = [], [], []
    success_actions, success_progress = [], []
    success_third_images: list[torch.Tensor] = []
    records: list[dict[str, int]] = []
    nearest_distances: list[float] = []
    trusted = 0
    recovery_rollouts = 0
    recovery_actions = 0
    for episode in range(n_episodes):
        episode_seed = seed + episode
        env = FrankaStackEnv(cfg, seed=episode_seed, model=model)
        obs = env.reset(episode_seed)
        wrist = WristCameraRenderer(model, size=image_size)
        third = (
            ThirdPersonCameraRenderer(model, size=image_size)
            if use_third_person
            else None
        )
        controller = ChunkedActionController(
            ChunkExecutionConfig(
                chunk_size=CHUNK,
                exec_horizon=exec_steps,
                overlap_steps=overlap_steps,
                joint_smoothing_alpha=joint_smoothing_alpha,
            ),
            initial_action=obs[:ROBOT_STATE_DIM],
        )
        ep_states, ep_envs, ep_images = [], [], []
        ep_third_images: list[torch.Tensor] = []
        ep_student_actions, ep_nearest_actions = [], []
        ep_progress, ep_distances = [], []
        ep_kinds: list[str] = []
        recovery_snapshot: dict[str, Any] | None = None
        steps = 0
        queries = 0
        try:
            while steps < cfg.max_steps and not env.success():
                if controller.needs_prediction:
                    wrist_rgb = wrist.render(env.data)
                    wrist_u8 = torch.from_numpy(
                        wrist_rgb.transpose(2, 0, 1).copy()
                    ).to(torch.uint8)
                    third_u8 = None
                    if third is not None:
                        third_rgb = third.render(env.data)
                        third_u8 = torch.from_numpy(
                            third_rgb.transpose(2, 0, 1).copy()
                        ).to(torch.uint8)
                    actual_progress = float(env.progress())
                    raw_obs = {
                        OBS_STATE: torch.from_numpy(
                            obs[:ROBOT_STATE_DIM].copy()
                        ).float().unsqueeze(0),
                        OBS_ENV_STATE: torch.from_numpy(
                            obs[ROBOT_STATE_DIM:].copy()
                        ).float().unsqueeze(0),
                        IMAGE_KEY: (
                            wrist_u8.float().unsqueeze(0) / 255.0
                        ),
                    }
                    if third_u8 is not None:
                        raw_obs[THIRD_PERSON_IMAGE_KEY] = (
                            third_u8.float().unsqueeze(0) / 255.0
                        )
                    predicted_progress = (
                        predict_progress(
                            progress_head,
                            raw_obs,
                            device,
                        )
                        if visual_progress_condition
                        else actual_progress
                    )
                    raw_obs[PROGRESS_KEY] = torch.tensor(
                        [[predicted_progress]],
                        dtype=torch.float32,
                    )
                    policy_batch = raw_obs_to_policy_batch(
                        raw_obs,
                        device=device,
                        condition_on_progress=condition_on_progress,
                    )
                    prefix_raw, prefix_len = (
                        controller.prefix_for_prediction(
                            use_prefix_conditioning=use_prefix
                        )
                    )
                    if prefix_raw is not None and prefix_len > 0:
                        prefix_scaled = scale_actions(
                            torch.from_numpy(prefix_raw).float()
                        ).to(device).unsqueeze(0)
                        predicted = conditioned_act_mean(
                            policy.model,
                            policy_batch,
                            prefix_projector,
                            prefix=prefix_scaled,
                            prefix_len=prefix_len,
                        )
                    else:
                        predicted, _ = policy.model(policy_batch)
                    predicted_raw = (
                        unscale_actions(predicted[0, :CHUNK]).cpu().numpy()
                    )
                    controller.commit_prediction(predicted_raw)

                    nearest_action, distance = index.query(
                        obs,
                        actual_progress,
                    )
                    if distance <= max_neighbor_distance:
                        kind = "nearest"
                    else:
                        kind = "recovery"
                        if recovery_snapshot is None:
                            recovery_snapshot = env.snapshot()
                    ep_states.append(
                        torch.from_numpy(
                            obs[:ROBOT_STATE_DIM].copy()
                        ).float()
                    )
                    ep_envs.append(
                        torch.from_numpy(
                            obs[ROBOT_STATE_DIM:].copy()
                        ).float()
                    )
                    ep_images.append(wrist_u8)
                    if third_u8 is not None:
                        ep_third_images.append(third_u8)
                    ep_student_actions.append(
                        torch.from_numpy(predicted_raw.copy()).float()
                    )
                    ep_nearest_actions.append(nearest_action.float())
                    ep_progress.append(
                        torch.tensor([actual_progress], dtype=torch.float32)
                    )
                    ep_distances.append(float(distance))
                    ep_kinds.append(kind)
                    queries += 1
                action = controller.pop_action()
                obs, _, _, _ = env.step(action)
                steps += 1
        finally:
            wrist.close()
            if third is not None:
                third.close()

        ok = env.success()
        kept = 0
        recovered_steps = 0
        if ok and ep_states:
            success_states.extend(ep_states)
            success_envs.extend(ep_envs)
            success_images.extend(ep_images)
            success_actions.extend(ep_student_actions)
            success_progress.extend(ep_progress)
            success_third_images.extend(ep_third_images)
            kept = len(ep_states)
        elif ep_states:
            for i, kind in enumerate(ep_kinds):
                if kind != "nearest":
                    continue
                states.append(ep_states[i])
                envs.append(ep_envs[i])
                images.append(ep_images[i])
                if use_third_person:
                    third_images.append(ep_third_images[i])
                actions.append(ep_nearest_actions[i])
                progress.append(ep_progress[i])
                nearest_distances.append(ep_distances[i])
                trusted += 1
                kept += 1
        if not ok and recovery_snapshot is not None and recovery_steps > 0:
            recovered, recovered_steps = collect_recovery_rollout(
                recovery_snapshot,
                cfg=cfg,
                model=model,
                image_size=image_size,
                max_steps=recovery_steps,
                exec_steps=exec_steps,
                use_third_person=use_third_person,
            )
            for i in range(recovered.sample_count):
                states.append(recovered.states[i])
                envs.append(recovered.env_states[i])
                images.append(recovered.images[i])
                if use_third_person:
                    assert recovered.third_person_images is not None
                    third_images.append(recovered.third_person_images[i])
                actions.append(recovered.actions[i])
                progress.append(recovered.progress[i])
                kept += 1
            recovery_rollouts += int(recovered.sample_count > 0)
            recovery_actions += recovered_steps
        records.append(
            {
                "episode": episode,
                "seed": episode_seed,
                "success": int(ok),
                "progress": float(env.progress()),
                "steps": steps,
                "queries": queries,
                "kept": kept,
                "recovery_steps": recovered_steps,
            }
        )
        print(
            f"  DAgger rollout {episode + 1}/{n_episodes}: "
            f"seed={episode_seed} success={ok} "
            f"progress={env.progress():.2f} steps={steps} "
            f"queries={queries} kept={kept}",
            flush=True,
        )

    corrections = (
        DaggerSamples(
            states=torch.stack(states),
            env_states=torch.stack(envs),
            images=torch.stack(images),
            actions=torch.stack(actions),
            progress=torch.stack(progress),
            third_person_images=(
                torch.stack(third_images)
                if use_third_person and third_images
                else None
            ),
        )
        if states
        else empty_dagger(env_state_dim, image_size, use_third_person)
    )
    success_samples = (
        DaggerSamples(
            states=torch.stack(success_states),
            env_states=torch.stack(success_envs),
            images=torch.stack(success_images),
            actions=torch.stack(success_actions),
            progress=torch.stack(success_progress),
            third_person_images=(
                torch.stack(success_third_images)
                if use_third_person and success_third_images
                else None
            ),
        )
        if success_states
        else empty_dagger(env_state_dim, image_size, use_third_person)
    )
    print(
        f"  corrections={corrections.sample_count} "
        f"successes={success_samples.sample_count} "
        f"nearest={trusted} recovery_rollouts={recovery_rollouts} "
        f"recovery_actions={recovery_actions}"
        + (
            f" mean_distance={float(np.mean(nearest_distances)):.4f}"
            if nearest_distances
            else ""
        )
    )
    return corrections, success_samples, records


def save_checkpoint(
    path: Path,
    *,
    initial_checkpoint: dict[str, Any],
    policy: ACTPolicy,
    progress_head: WristProgressHead,
    prefix_projector: torch.nn.Module | None,
    dagger_samples: int,
    round_index: int,
    eval_metrics: dict[str, float] | None,
) -> None:
    checkpoint = dict(initial_checkpoint)
    checkpoint["policy"] = {
        key: value.detach().cpu()
        for key, value in policy.state_dict().items()
    }
    checkpoint["progress_head"] = {
        key: value.detach().cpu()
        for key, value in progress_head.state_dict().items()
    }
    if prefix_projector is not None:
        checkpoint["prefix_projector"] = {
            key: value.detach().cpu()
            for key, value in prefix_projector.state_dict().items()
        }
    checkpoint.pop("actor", None)
    checkpoint.pop("rl_config", None)
    checkpoint_config = dict(checkpoint.get("config", {}))
    checkpoint_config["dagger_trained"] = True
    checkpoint_config["dagger_round"] = int(round_index)
    checkpoint_config["dagger_samples"] = int(dagger_samples)
    if eval_metrics is not None:
        checkpoint_config["dagger_eval"] = eval_metrics
    checkpoint["config"] = checkpoint_config
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.device == "auto":
        device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        device = args.device
    if device == "cpu":
        torch.set_num_threads(1)
    print(f"device={device}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"loading demonstrations: {args.dataset}", flush=True)
    data = load_stack_dataset(
        args.dataset,
        args.repo_id,
        image_size=128,
    )
    # The current no-contact checkpoint uses 7-D observable environment state.
    data.contact = None
    data.lift_ready = None
    print(
        f"demos: episodes={data.episode_count} frames={data.frame_count} "
        f"env_state_dim={data.env_states.shape[1]}",
        flush=True,
    )

    initial_checkpoint = torch.load(
        args.init_checkpoint,
        map_location="cpu",
    )
    checkpoint_config = initial_checkpoint.get("config", {})
    checkpoint_config = dict(checkpoint_config)
    if args.randomize_positions is not None:
        checkpoint_config["randomize_positions"] = bool(
            args.randomize_positions
        )
    if args.position_x_range is not None:
        checkpoint_config["position_x_range"] = [
            float(value) for value in args.position_x_range
        ]
    if args.position_y_range is not None:
        checkpoint_config["position_y_range"] = [
            float(value) for value in args.position_y_range
        ]
    if args.min_block_separation is not None:
        checkpoint_config["min_block_separation"] = float(
            args.min_block_separation
        )
    if args.min_stack_clearance is not None:
        checkpoint_config["min_stack_clearance"] = float(
            args.min_stack_clearance
        )
    initial_checkpoint["config"] = checkpoint_config
    checkpoint_chunk = int(checkpoint_config.get("chunk_size", CHUNK))
    checkpoint_exec = int(checkpoint_config.get("exec_horizon", EXEC))
    if checkpoint_chunk != CHUNK:
        raise ValueError(
            "Checkpoint chunk size does not match runtime: "
            f"{checkpoint_chunk} != {CHUNK}"
        )
    image_size = int(checkpoint_config.get("image_size", 128))
    robot_state_dim = int(
        checkpoint_config.get("robot_state_dim", ROBOT_STATE_DIM)
    )
    env_state_dim = int(data.env_states.shape[1])
    use_env_state = bool(checkpoint_config.get("use_env_state", True))
    use_third_person = bool(
        checkpoint_config.get("use_third_person", True)
    )
    condition_on_progress = bool(
        checkpoint_config.get("condition_on_progress", True)
    )
    progress_use_env_state = bool(
        checkpoint_config.get("progress_use_env_state", False)
    )
    visual_progress_condition = bool(
        checkpoint_config.get("visual_progress_condition", True)
    )
    use_prefix = bool(
        checkpoint_config.get("prefix_conditioning", False)
        and "prefix_projector" in initial_checkpoint
    )
    overlap_steps = int(
        checkpoint_config.get("chunk_overlap_steps", 4)
    )
    joint_smoothing_alpha = float(
        checkpoint_config.get("joint_smoothing_alpha", 0.65)
    )

    policy_config = build_stack_act_config(
        device=str(device),
        image_size=image_size,
        robot_state_dim=robot_state_dim,
        use_env_state=use_env_state,
        env_state_dim=env_state_dim,
        condition_on_progress=condition_on_progress,
        use_third_person=use_third_person,
        use_vae=bool(checkpoint_config.get("use_vae", True)),
        learning_rate=args.learning_rate,
        chunk_size=checkpoint_chunk,
        exec_horizon=checkpoint_exec,
    )
    policy = ACTPolicy(policy_config).to(device)
    policy.load_state_dict(initial_checkpoint["policy"])
    prefix_projector = None
    if use_prefix:
        prefix_projector = torch.nn.Linear(
            ACTION_DIM,
            int(policy.model.config.dim_model),
        ).to(device)
        prefix_projector.load_state_dict(
            initial_checkpoint["prefix_projector"]
        )
    progress_head = WristProgressHead(
        use_env_state=progress_use_env_state,
        env_state_dim=env_state_dim,
        use_third_person=use_third_person,
    ).to(device)
    progress_head.load_state_dict(initial_checkpoint["progress_head"])
    progress_head.eval()

    index = DemoNearestIndex(
        data,
        neighbors=args.neighbors,
        exec_steps=checkpoint_exec,
    )
    image_augment_config = (
        ImageAugmentConfig().scaled(args.image_augment_strength)
        if args.image_augment
        else None
    )
    eval_config = stack_config_from_checkpoint(checkpoint_config)

    def eval_policy() -> dict[str, float]:
        policy.eval()
        prefix_projector_eval = (
            prefix_projector.eval()
            if prefix_projector is not None
            else None
        )

        def mean_fn(
            policy_batch,
            *,
            prefix=None,
            prefix_len=0,
        ):
            if (
                prefix is not None
                and int(torch.as_tensor(prefix_len).max().item()) > 0
            ):
                return conditioned_act_mean(
                    policy.model,
                    policy_batch,
                    prefix_projector_eval,
                    prefix=prefix,
                    prefix_len=prefix_len,
                )
            return policy.model(policy_batch)[0]

        return evaluate_policy(
            mean_fn,
            progress_head,
            config=eval_config,
            image_size=image_size,
            device=str(device),
            n_episodes=args.eval_episodes,
            seed=1000 + args.seed,
            exec_steps=checkpoint_exec,
            chunk_size=checkpoint_chunk,
            overlap_steps=overlap_steps,
            joint_smoothing_alpha=joint_smoothing_alpha,
            prefix_conditioning=use_prefix,
            condition_on_progress=condition_on_progress,
            use_third_person=use_third_person,
            visual_progress_condition=visual_progress_condition,
        )

    baseline_eval = eval_policy() if args.eval_episodes > 0 else None
    print(f"baseline eval: {baseline_eval}", flush=True)
    best_score = selection_score(baseline_eval)
    best_checkpoint: Path | None = None
    if baseline_eval is not None:
        best_checkpoint = args.output / "baseline_checkpoint.pt"
        torch.save(initial_checkpoint, best_checkpoint)

    dagger_samples: DaggerSamples | None = None
    if args.init_dagger_samples is not None:
        dagger_samples = load_dagger_samples(args.init_dagger_samples)
    history: list[dict[str, Any]] = []
    for round_index in range(args.rounds):
        print(
            f"\n=== DAgger round {round_index + 1}/{args.rounds} ===",
            flush=True,
        )
        round_started = time.perf_counter()
        corrections, successes, rollout_records = collect_dagger_round(
            policy,
            progress_head,
            prefix_projector,
            data,
            index,
            n_episodes=args.collect_episodes,
            seed=args.seed + 10000 + round_index * 1000,
            image_size=image_size,
            device=device,
            checkpoint_config=checkpoint_config,
            max_neighbor_distance=args.max_neighbor_distance,
            recovery_steps=args.recovery_steps,
            exec_steps=checkpoint_exec,
            overlap_steps=overlap_steps,
            joint_smoothing_alpha=joint_smoothing_alpha,
        )
        index.add_successes(successes)
        round_samples = concat_dagger(
            successes,
            corrections,
            use_third_person=use_third_person,
        )
        dagger_samples = concat_dagger(
            dagger_samples,
            round_samples,
            use_third_person=use_third_person,
        )
        torch.save(
            {
                **{
                    key: value.detach().cpu()
                    for key, value in dagger_samples.__dict__.items()
                    if value is not None
                },
                "rollout_records": rollout_records,
            },
            args.output / f"dagger_round_{round_index + 1}.pt",
        )
        progress_training_history = None
        if args.progress_epochs_per_round > 0:
            print(
                f"retraining progress head for "
                f"{args.progress_epochs_per_round} epochs with "
                f"{dagger_samples.sample_count} hard closed-loop samples "
                f"(repeat={args.dagger_progress_repeat})",
                flush=True,
            )
            progress_head, progress_training_history = train_progress_head(
                data,
                use_env_state=progress_use_env_state,
                device=device,
                epochs=args.progress_epochs_per_round,
                image_augment=image_augment_config,
                dagger_samples=dagger_samples,
                dagger_repeat=args.dagger_progress_repeat,
                init_head=progress_head,
            )
            progress_head.eval()
        print(
            f"training {args.epochs_per_round} epochs on "
            f"{data.sample_count} demos + "
            f"{dagger_samples.sample_count} DAgger samples",
            flush=True,
        )
        training_history = train_bc(
            policy,
            data,
            device=device,
            epochs=args.epochs_per_round,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            critical_weight=args.critical_weight,
            dagger_samples=dagger_samples,
            dagger_repeat=args.dagger_repeat,
            image_augment=image_augment_config,
            progress_head=(
                progress_head if visual_progress_condition else None
            ),
            use_predicted_progress=visual_progress_condition,
            prefix_projector=prefix_projector,
            prefix_max_len=int(
                checkpoint_config.get("prefix_max_length", 4)
            ),
            prefix_probability=1.0 if use_prefix else 0.0,
            prefix_self_probability=float(
                checkpoint_config.get("prefix_self_probability", 0.3)
            ),
            prefix_weight=float(
                checkpoint_config.get("bc_prefix_weight", 1.0)
            ),
            boundary_weight=float(
                checkpoint_config.get("bc_boundary_weight", 2.0)
            ),
        )
        eval_metrics = eval_policy() if args.eval_episodes > 0 else None
        print(f"round eval: {eval_metrics}", flush=True)
        save_checkpoint(
            args.output / f"round_{round_index + 1}" / "checkpoint.pt",
            initial_checkpoint=initial_checkpoint,
            policy=policy,
            progress_head=progress_head,
            prefix_projector=prefix_projector,
            dagger_samples=dagger_samples.sample_count,
            round_index=round_index + 1,
            eval_metrics=eval_metrics,
        )
        score = selection_score(eval_metrics)
        if score > best_score or best_checkpoint is None:
            best_score = score
            best_checkpoint = (
                args.output / "best_checkpoint.pt"
            )
            save_checkpoint(
                best_checkpoint,
                initial_checkpoint=initial_checkpoint,
                policy=policy,
                progress_head=progress_head,
                prefix_projector=prefix_projector,
                dagger_samples=dagger_samples.sample_count,
                round_index=round_index + 1,
                eval_metrics=eval_metrics,
            )
        save_checkpoint(
            args.output / "checkpoint.pt",
            initial_checkpoint=initial_checkpoint,
            policy=policy,
            progress_head=progress_head,
            prefix_projector=prefix_projector,
            dagger_samples=dagger_samples.sample_count,
            round_index=round_index + 1,
            eval_metrics=eval_metrics,
        )
        history.append(
            {
                "round": round_index + 1,
                "samples": dagger_samples.sample_count,
                "corrections": corrections.sample_count,
                "successes": successes.sample_count,
                "rollouts": rollout_records,
                "progress_training": progress_training_history,
                "training": training_history,
                "eval": eval_metrics,
                "wall_time_s": time.perf_counter() - round_started,
            }
        )

    metrics = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "checkpoint_config": checkpoint_config,
        "baseline_eval": baseline_eval,
        "dagger_samples": (
            dagger_samples.sample_count
            if dagger_samples is not None
            else 0
        ),
        "history": history,
        "best_score": best_score,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False)
    )
    print(f"wrote {args.output / 'checkpoint.pt'}", flush=True)


if __name__ == "__main__":
    main()
