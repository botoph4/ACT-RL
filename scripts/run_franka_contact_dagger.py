#!/usr/bin/env python3
"""Closed-loop DAgger for the contact-based LeRobot ACT stack policy.

The expert action at a student-visited state is retrieved from the nearest
state of the scripted contact demonstrations.  Collected wrist images and
expert chunks are merged into BC training after every rollout round.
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from src.franka_stack_env import (
    FrankaStackEnv,
    StackConfig,
    WristCameraRenderer,
    load_stack_model,
)
from src.lerobot_stack_act import (
    CHUNK,
    EXEC,
    IMAGE_KEY,
    PROGRESS_KEY,
    DaggerSamples,
    StackDatasetArrays,
    WristProgressHead,
    build_stack_act_config,
    load_stack_dataset,
    progress_stage_id,
    raw_obs_to_policy_batch,
    train_bc,
    unscale_actions,
)
from src.stack_recovery import ScriptedRecoveryPlanner
from src.stack_image_augment import ImageAugmentConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "results/franka/stack_contact_100/dataset",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=ROOT / "results/franka/stack_contact_100/bc_critical8/checkpoint.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/franka_stack_wrist")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--collect-episodes", type=int, default=8)
    parser.add_argument("--epochs-per-round", type=int, default=4)
    parser.add_argument("--dagger-repeat", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--critical-weight", type=float, default=8.0)
    parser.add_argument(
        "--max-neighbor-distance",
        type=float,
        default=2.5,
        help="maximum normalized distance allowed for a failed-state correction",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=3,
        help="inverse-distance weighted neighbors used for an action label",
    )
    parser.add_argument("--eval-episodes", type=int, default=0)
    parser.add_argument(
        "--recovery-steps",
        type=int,
        default=80,
        help="scripted IK recovery actions recorded from each far failed state",
    )
    parser.add_argument(
        "--init-dagger-samples",
        type=Path,
        default=None,
        help="reuse a saved dagger_round_*.pt instead of collecting round 1",
    )
    parser.add_argument(
        "--image-augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="apply wrist-camera viewpoint and photometric augmentation while training",
    )
    parser.add_argument("--image-augment-strength", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def raw_state_features(
    robot_state: torch.Tensor,
    env_state: torch.Tensor,
    progress: torch.Tensor,
) -> torch.Tensor:
    robot = robot_state.float().clone()
    env = env_state.float().clone()
    robot[:, 7] *= 10.0  # distinguish open/contact-closed finger states
    env[:, 15] *= 3.0  # grasped flag
    env[:, 16:19] *= 2.0  # block yaws
    return torch.cat([robot, env, progress.float().reshape(-1, 1) * 5.0], dim=-1)


class DemoNearestIndex:
    def __init__(
        self,
        data: StackDatasetArrays,
        neighbors: int = 3,
        exec_steps: int = EXEC,
    ):
        self.data = data
        self.neighbors = max(1, int(neighbors))
        self.exec_steps = int(exec_steps)
        self.valid_ids = torch.nonzero(
            data.chunk_mask[:, : self.exec_steps].all(dim=1),
            as_tuple=False,
        ).flatten()
        features = raw_state_features(
            data.states[self.valid_ids],
            data.env_states[self.valid_ids],
            data.progress[self.valid_ids],
        )
        self.mean = features.mean(dim=0)
        self.std = features.std(dim=0).clamp_min(0.05)
        self.features = (features - self.mean) / self.std
        self.base_stages = torch.tensor(
            [progress_stage_id(float(value)) for value in data.progress[self.valid_ids]],
            dtype=torch.long,
        )
        self.extra_features: list[torch.Tensor] = []
        self.extra_actions: list[torch.Tensor] = []
        self.extra_stages: list[int] = []
        self.base_actions = data.actions[
            data.chunk_indices[self.valid_ids]
        ].float()

    def add_successes(self, samples: DaggerSamples) -> None:
        if samples.sample_count == 0:
            return
        raw = raw_state_features(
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
        raw = raw_state_features(
            torch.from_numpy(obs[:8]).unsqueeze(0),
            torch.from_numpy(obs[8:27]).unsqueeze(0),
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
            candidates = torch.nonzero(stage_mask, as_tuple=False).flatten()
            candidate_distances = all_distances[candidates]
        else:
            candidates = torch.arange(all_distances.numel())
            candidate_distances = all_distances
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
        weights = (1.0 / (distances + 0.05)).unsqueeze(-1).unsqueeze(-1)
        stacked = torch.stack(actions)
        weighted_action = (stacked * weights).sum(dim=0) / weights.sum()
        return weighted_action, float(distances[0])


def concat_dagger(previous: DaggerSamples | None, new: DaggerSamples) -> DaggerSamples:
    if previous is None or previous.sample_count == 0:
        return new
    return DaggerSamples(
        states=torch.cat([previous.states, new.states]),
        env_states=torch.cat([previous.env_states, new.env_states]),
        images=torch.cat([previous.images, new.images]),
        actions=torch.cat([previous.actions, new.actions]),
        progress=torch.cat([previous.progress, new.progress]),
    )


def load_dagger_samples(path: Path) -> DaggerSamples:
    saved = torch.load(path, map_location="cpu")
    return DaggerSamples(
        states=saved["states"].float(),
        env_states=saved["env_states"].float(),
        images=saved["images"].to(torch.uint8),
        actions=saved["actions"].float(),
        progress=saved["progress"].float(),
    )


@torch.inference_mode()
def collect_recovery_rollout(
    snapshot: dict[str, Any],
    *,
    cfg: StackConfig,
    model,
    image_size: int,
    max_steps: int,
    exec_steps: int,
) -> tuple[DaggerSamples, int]:
    """Execute and record a coherent scripted continuation from a far state."""
    env = FrankaStackEnv(cfg, seed=0, model=model)
    env.restore(snapshot)
    renderer = WristCameraRenderer(model, size=image_size)
    planner = ScriptedRecoveryPlanner(env, chunk_size=CHUNK)
    states: list[torch.Tensor] = []
    envs: list[torch.Tensor] = []
    images: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    progress: list[torch.Tensor] = []
    steps = 0
    try:
        while steps < max_steps and not env.success():
            rgb = renderer.render(env.data)
            image_u8 = torch.from_numpy(
                rgb.transpose(2, 0, 1).copy()
            ).to(torch.uint8)
            obs = env.observe()
            states.append(torch.from_numpy(obs[:8].copy()).float())
            envs.append(torch.from_numpy(obs[8:27].copy()).float())
            images.append(image_u8)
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
        renderer.close()

    if not states:
        return (
            DaggerSamples(
                states=torch.empty(0, 8, dtype=torch.float32),
                env_states=torch.empty(0, 19, dtype=torch.float32),
                images=torch.empty(
                    0,
                    3,
                    image_size,
                    image_size,
                    dtype=torch.uint8,
                ),
                actions=torch.empty(0, CHUNK, 8, dtype=torch.float32),
                progress=torch.empty(0, 1, dtype=torch.float32),
            ),
            0,
        )
    return (
        DaggerSamples(
            states=torch.stack(states),
            env_states=torch.stack(envs),
            images=torch.stack(images),
            actions=torch.stack(actions),
            progress=torch.stack(progress),
        ),
        steps,
    )


@torch.inference_mode()
def collect_dagger_round(
    policy: ACTPolicy,
    data: StackDatasetArrays,
    index: DemoNearestIndex,
    *,
    n_episodes: int,
    seed: int,
    image_size: int,
    device: str | torch.device,
    condition_on_progress: bool,
    randomize_background: bool,
    max_neighbor_distance: float,
    recovery_steps: int,
    exec_steps: int,
) -> tuple[DaggerSamples, DaggerSamples, list[dict[str, float]]]:
    model = load_stack_model()
    cfg = StackConfig(
        randomize=True,
        randomize_yaw=True,
        include_yaw=True,
        require_grasp_alignment=True,
        grasp_mode="contact",
        randomize_background=randomize_background,
    )
    policy.eval()
    states, envs, images, actions, progress = [], [], [], [], []
    success_states, success_envs, success_images = [], [], []
    success_actions, success_progress = [], []
    episode_records: list[dict[str, float]] = []
    nearest_distances: list[float] = []
    trusted_corrections = 0
    recovery_rollouts = 0
    recovery_actions = 0
    for episode in range(n_episodes):
        episode_seed = seed + episode
        env = FrankaStackEnv(cfg, seed=episode_seed, model=model)
        obs = env.reset(episode_seed)
        renderer = WristCameraRenderer(model, size=image_size)
        recovery_start: dict[str, Any] | None = None
        done = False
        steps = 0
        queries = 0
        ep_states: list[torch.Tensor] = []
        ep_envs: list[torch.Tensor] = []
        ep_images: list[torch.Tensor] = []
        ep_actions: list[torch.Tensor] = []
        ep_student_actions: list[torch.Tensor] = []
        ep_progress: list[torch.Tensor] = []
        ep_distances: list[float] = []
        ep_label_kinds: list[str] = []
        try:
            while not done and steps < cfg.max_steps:
                rgb = renderer.render(env.data)
                image_u8 = torch.from_numpy(
                    rgb.transpose(2, 0, 1).copy()
                ).to(torch.uint8)
                progress_value = env.progress()
                nearest_action, distance = index.query(obs, progress_value)
                if distance <= max_neighbor_distance:
                    expert_action = nearest_action
                    label_kind = "nearest"
                else:
                    expert_action = nearest_action
                    label_kind = "scripted_recovery"
                    if recovery_start is None:
                        recovery_start = {
                            "snapshot": env.snapshot(),
                            "distance": float(distance),
                        }
                ep_distances.append(distance)
                ep_states.append(torch.from_numpy(obs[:8].copy()).float())
                ep_envs.append(torch.from_numpy(obs[8:27].copy()).float())
                ep_images.append(image_u8)
                ep_actions.append(expert_action)
                ep_progress.append(
                    torch.tensor([progress_value], dtype=torch.float32)
                )
                ep_label_kinds.append(label_kind)
                queries += 1

                raw_obs = {
                    OBS_STATE: torch.from_numpy(obs[:8]).float().unsqueeze(0),
                    OBS_ENV_STATE: torch.from_numpy(obs[8:27]).float().unsqueeze(0),
                    IMAGE_KEY: image_u8.float().unsqueeze(0) / 255.0,
                    PROGRESS_KEY: torch.tensor(
                        [[progress_value]],
                        dtype=torch.float32,
                    ),
                }
                policy_batch = raw_obs_to_policy_batch(
                    raw_obs,
                    device=device,
                    condition_on_progress=condition_on_progress,
                )
                scaled, _ = policy.model(policy_batch)
                raw_chunk = unscale_actions(scaled[0, :CHUNK]).cpu().numpy()
                ep_student_actions.append(
                    torch.from_numpy(raw_chunk.copy()).float()
                )
                for action in raw_chunk[:exec_steps]:
                    if done or steps >= cfg.max_steps:
                        break
                    obs, _, done, _ = env.step(action)
                    steps += 1
        finally:
            renderer.close()
        ok = env.success()
        kept = 0
        if ok and ep_states:
            # Successful student trajectories are valid on-policy positive
            # demonstrations and are also added to the retrieval memory.
            success_states.extend(ep_states)
            success_envs.extend(ep_envs)
            success_images.extend(ep_images)
            success_actions.extend(ep_student_actions)
            success_progress.extend(ep_progress)
            kept = len(ep_states)
        elif ep_states:
            # Original on-policy failed states use kNN only when close enough.
            # A far state instead seeds a coherent recovery rollout below, so
            # the student sees both the correction and its continuation.
            for i, distance in enumerate(ep_distances):
                if ep_label_kinds[i] != "nearest":
                    continue
                states.append(ep_states[i])
                envs.append(ep_envs[i])
                images.append(ep_images[i])
                actions.append(ep_actions[i])
                progress.append(ep_progress[i])
                nearest_distances.append(distance)
                trusted_corrections += 1
                kept += 1
        if not ok and recovery_start is not None and recovery_steps > 0:
            recovery_samples, recovered_steps = collect_recovery_rollout(
                recovery_start["snapshot"],
                cfg=cfg,
                model=model,
                image_size=image_size,
                max_steps=recovery_steps,
                exec_steps=exec_steps,
            )
            for index_sample in range(recovery_samples.sample_count):
                states.append(recovery_samples.states[index_sample])
                envs.append(recovery_samples.env_states[index_sample])
                images.append(recovery_samples.images[index_sample])
                actions.append(recovery_samples.actions[index_sample])
                progress.append(recovery_samples.progress[index_sample])
                nearest_distances.append(float(recovery_start["distance"]))
                kept += 1
            recovery_rollouts += int(recovery_samples.sample_count > 0)
            recovery_actions += int(recovered_steps)
        episode_records.append(
            {
                "episode": episode,
                "seed": episode_seed,
                "success": float(ok),
                "progress": float(env.progress()),
                "steps": float(steps),
                "queries": float(queries),
                "kept": float(kept),
                "recovery_seeded": float(recovery_start is not None),
                "recovery_steps": float(
                    recovered_steps if (
                        not ok
                        and recovery_start is not None
                        and recovery_steps > 0
                    ) else 0
                ),
            }
        )
        print(
            f"  DAgger rollout {episode + 1}/{n_episodes}: "
            f"seed={episode_seed} success={ok} progress={env.progress():.2f} "
            f"steps={steps} queries={queries}"
        )

    if not states:
        samples = DaggerSamples(
            states=torch.empty(0, 8, dtype=torch.float32),
            env_states=torch.empty(
                0,
                int(data.env_states.shape[1]),
                dtype=torch.float32,
            ),
            images=torch.empty(0, 3, image_size, image_size, dtype=torch.uint8),
            actions=torch.empty(0, CHUNK, 8, dtype=torch.float32),
            progress=torch.empty(0, 1, dtype=torch.float32),
        )
    else:
        samples = DaggerSamples(
            states=torch.stack(states),
            env_states=torch.stack(envs),
            images=torch.stack(images),
            actions=torch.stack(actions),
            progress=torch.stack(progress),
        )
    if nearest_distances:
        print(
            f"  corrections={len(states)} mean nearest normalized distance="
            f"{float(np.mean(nearest_distances)):.4f} "
            f"nearest={trusted_corrections} "
            f"recovery_rollouts={recovery_rollouts} "
            f"recovery_actions={recovery_actions}"
        )
    if not success_states:
        success_samples = DaggerSamples(
            states=torch.empty(0, 8, dtype=torch.float32),
            env_states=torch.empty(
                0,
                int(data.env_states.shape[1]),
                dtype=torch.float32,
            ),
            images=torch.empty(0, 3, image_size, image_size, dtype=torch.uint8),
            actions=torch.empty(0, CHUNK, 8, dtype=torch.float32),
            progress=torch.empty(0, 1, dtype=torch.float32),
        )
    else:
        success_samples = DaggerSamples(
            states=torch.stack(success_states),
            env_states=torch.stack(success_envs),
            images=torch.stack(success_images),
            actions=torch.stack(success_actions),
            progress=torch.stack(success_progress),
        )
    print(
        f"  successful student samples={success_samples.sample_count}"
    )
    return samples, success_samples, episode_records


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
    print(f"device={device}")
    image_augment_config = (
        ImageAugmentConfig().scaled(args.image_augment_strength)
        if args.image_augment
        else None
    )

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"loading base demonstrations: {args.dataset}")
    data = load_stack_dataset(
        args.dataset,
        args.repo_id,
        image_size=args.image_size,
    )
    print(
        f"base demos: episodes={data.episode_count} frames={data.frame_count}"
    )
    checkpoint_path = torch.load(args.init_checkpoint, map_location=device)
    checkpoint_config = checkpoint_path.get("config", {})
    checkpoint_chunk = int(checkpoint_config.get("chunk_size", CHUNK))
    checkpoint_exec = int(checkpoint_config.get("exec_horizon", EXEC))
    if checkpoint_chunk != CHUNK:
        raise ValueError(
            "Checkpoint chunk size does not match DAgger runtime: "
            f"{checkpoint_chunk} != {CHUNK}. Set "
            "LEROBOT_STACK_CHUNK_SIZE before starting the script."
        )
    condition_on_progress = bool(
        checkpoint_config.get("condition_on_progress", False)
    )
    randomize_background = bool(
        checkpoint_config.get("randomize_background", False)
    )
    index = DemoNearestIndex(
        data,
        neighbors=args.neighbors,
        exec_steps=checkpoint_exec,
    )
    policy = ACTPolicy(
        build_stack_act_config(
            device=device,
            image_size=args.image_size,
            use_env_state=True,
            env_state_dim=int(data.env_states.shape[1]),
            condition_on_progress=condition_on_progress,
            use_vae=bool(checkpoint_config.get("use_vae", True)),
            learning_rate=args.learning_rate,
            chunk_size=checkpoint_chunk,
            exec_horizon=checkpoint_exec,
        )
    ).to(device)
    policy.load_state_dict(checkpoint_path["policy"])

    dagger_samples: DaggerSamples | None = None
    history: list[dict[str, Any]] = []
    best_checkpoint: dict[str, Any] | None = None
    best_score = (-1.0, -1.0, float("-inf"))
    reused_samples = (
        load_dagger_samples(args.init_dagger_samples)
        if args.init_dagger_samples is not None
        else None
    )

    for round_index in range(args.rounds):
        print(
            f"\n=== DAgger round {round_index + 1}/{args.rounds} ===",
            flush=True,
        )
        round_started = time.time()
        if round_index == 0 and reused_samples is not None:
            rollout_records = []
            dagger_samples = concat_dagger(dagger_samples, reused_samples)
            print(
                f"loaded {dagger_samples.sample_count} saved DAgger samples "
                f"from {args.init_dagger_samples}"
            )
        else:
            corrections, successes, rollout_records = collect_dagger_round(
                policy,
                data,
                index,
                n_episodes=args.collect_episodes,
                seed=args.seed + 10000 + round_index * 1000,
                image_size=args.image_size,
                device=device,
                condition_on_progress=condition_on_progress,
                randomize_background=randomize_background,
                max_neighbor_distance=args.max_neighbor_distance,
                recovery_steps=args.recovery_steps,
                exec_steps=checkpoint_exec,
            )
            index.add_successes(successes)
            new_samples = concat_dagger(successes, corrections)
            dagger_samples = concat_dagger(dagger_samples, new_samples)
            torch.save(
                {
                    **{
                        key: value.detach().cpu()
                        for key, value in dagger_samples.__dict__.items()
                    },
                    "rollout_records": rollout_records,
                },
                args.output / f"dagger_round_{round_index + 1}.pt",
            )
        print(
            f"training BC on {data.sample_count} demos + "
            f"{dagger_samples.sample_count} DAgger samples",
            flush=True,
        )
        train_history = train_bc(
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
        )

        checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
        checkpoint["policy"] = {
            key: value.detach().cpu()
            for key, value in policy.state_dict().items()
        }
        checkpoint["config"] = {
            **checkpoint.get("config", {}),
            "image_size": args.image_size,
            "env_state_dim": int(data.env_states.shape[1]),
            "include_yaw": True,
            "grasp_mode": "contact",
            "condition_on_progress": condition_on_progress,
            "randomize_background": randomize_background,
            "image_augment": args.image_augment,
            "image_augment_config": (
                image_augment_config.to_dict()
                if image_augment_config is not None
                else None
            ),
            "chunk_size": CHUNK,
            "exec_horizon": checkpoint_exec,
        }
        round_checkpoint = args.output / f"round_{round_index + 1}" / "checkpoint.pt"
        round_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, round_checkpoint)

        eval_metrics = None
        if args.eval_episodes > 0:
            from src.lerobot_stack_eval import evaluate_policy

            policy.eval()
            progress_head = WristProgressHead(
                use_env_state=True,
                env_state_dim=int(data.env_states.shape[1]),
            ).to(device)
            progress_head.load_state_dict(checkpoint["progress_head"])
            progress_head.eval()

            def mean_fn(policy_batch):
                with torch.no_grad():
                    return policy.model(policy_batch)[0]

            eval_metrics = evaluate_policy(
                mean_fn,
                progress_head,
                config=StackConfig(
                    randomize=True,
                    randomize_yaw=True,
                    include_yaw=True,
                    grasp_mode="contact",
                    randomize_background=randomize_background,
                ),
                image_size=args.image_size,
                device=device,
                n_episodes=args.eval_episodes,
                seed=1000 + args.seed,
                condition_on_progress=condition_on_progress,
                exec_steps=checkpoint_exec,
            )
            print(f"round eval: {eval_metrics}", flush=True)
            score = (
                float(eval_metrics["success_rate"]),
                float(eval_metrics["final_progress"]),
                -float(eval_metrics["mean_joint_command_jerk"]),
            )
            if score > best_score:
                best_score = score
                best_checkpoint = checkpoint

        history.append(
            {
                "round": round_index + 1,
                "dagger_samples": dagger_samples.sample_count,
                "rollouts": rollout_records,
                "training": train_history,
                "eval": eval_metrics,
                "wall_s": time.time() - round_started,
            }
        )
        torch.save(checkpoint, args.output / "checkpoint.pt")

    if best_checkpoint is not None:
        torch.save(best_checkpoint, args.output / "best_checkpoint.pt")
    (args.output / "metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                "history": history,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"wrote {args.output / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
