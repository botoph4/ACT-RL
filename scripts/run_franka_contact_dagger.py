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
    EXEC,
    IMAGE_KEY,
    DaggerSamples,
    StackDatasetArrays,
    WristProgressHead,
    build_stack_act_config,
    load_stack_dataset,
    raw_obs_to_policy_batch,
    train_bc,
    unscale_actions,
)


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
    parser.add_argument("--eval-episodes", type=int, default=0)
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
    def __init__(self, data: StackDatasetArrays):
        self.data = data
        self.valid_ids = torch.nonzero(
            data.chunk_mask[:, :EXEC].all(dim=1),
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

    def query(self, obs: np.ndarray, progress: float) -> tuple[int, float]:
        raw = raw_state_features(
            torch.from_numpy(obs[:8]).unsqueeze(0),
            torch.from_numpy(obs[8:27]).unsqueeze(0),
            torch.tensor([progress]),
        )
        query = (raw - self.mean) / self.std
        distances = (self.features - query).square().sum(dim=1)
        local_index = int(distances.argmin())
        return int(self.valid_ids[local_index]), float(distances[local_index].sqrt())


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
) -> tuple[DaggerSamples, list[dict[str, float]]]:
    model = load_stack_model()
    cfg = StackConfig(
        randomize=True,
        randomize_yaw=True,
        include_yaw=True,
        require_grasp_alignment=True,
        grasp_mode="contact",
    )
    policy.eval()
    states, envs, images, actions, progress = [], [], [], [], []
    episode_records: list[dict[str, float]] = []
    nearest_distances: list[float] = []
    for episode in range(n_episodes):
        episode_seed = seed + episode
        env = FrankaStackEnv(cfg, seed=episode_seed, model=model)
        obs = env.reset(episode_seed)
        renderer = WristCameraRenderer(model, size=image_size)
        done = False
        steps = 0
        queries = 0
        ep_states: list[torch.Tensor] = []
        ep_envs: list[torch.Tensor] = []
        ep_images: list[torch.Tensor] = []
        ep_actions: list[torch.Tensor] = []
        ep_progress: list[torch.Tensor] = []
        ep_distances: list[float] = []
        try:
            while not done and steps < cfg.max_steps:
                rgb = renderer.render(env.data)
                image_u8 = torch.from_numpy(
                    rgb.transpose(2, 0, 1).copy()
                ).to(torch.uint8)
                progress_value = env.progress()
                nearest_id, distance = index.query(obs, progress_value)
                ep_distances.append(distance)
                ep_states.append(torch.from_numpy(obs[:8].copy()).float())
                ep_envs.append(torch.from_numpy(obs[8:27].copy()).float())
                ep_images.append(image_u8)
                ep_actions.append(
                    data.actions[data.chunk_indices[nearest_id]].float()
                )
                ep_progress.append(
                    torch.tensor([progress_value], dtype=torch.float32)
                )
                queries += 1

                raw_obs = {
                    OBS_STATE: torch.from_numpy(obs[:8]).float().unsqueeze(0),
                    OBS_ENV_STATE: torch.from_numpy(obs[8:27]).float().unsqueeze(0),
                    IMAGE_KEY: image_u8.float().unsqueeze(0) / 255.0,
                }
                policy_batch = raw_obs_to_policy_batch(raw_obs, device=device)
                scaled, _ = policy.model(policy_batch)
                raw_chunk = unscale_actions(scaled[0, :EXEC]).cpu().numpy()
                for action in raw_chunk:
                    if done or steps >= cfg.max_steps:
                        break
                    obs, _, done, _ = env.step(action)
                    steps += 1
        finally:
            renderer.close()
        ok = env.success()
        # Only failed rollouts need corrective expert labels.  Replaying
        # already successful student states with approximate nearest-neighbour
        # experts can erase good closed-loop behavior.
        if not ok and ep_states:
            states.extend(ep_states)
            envs.extend(ep_envs)
            images.extend(ep_images)
            actions.extend(ep_actions)
            progress.extend(ep_progress)
            nearest_distances.extend(ep_distances)
        episode_records.append(
            {
                "episode": episode,
                "seed": episode_seed,
                "success": float(ok),
                "progress": float(env.progress()),
                "steps": float(steps),
                "queries": float(queries),
                "kept": float(not ok),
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
            env_states=torch.empty(0, 19, dtype=torch.float32),
            images=torch.empty(0, 3, image_size, image_size, dtype=torch.uint8),
            actions=torch.empty(0, 8, 8, dtype=torch.float32),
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
            f"  collected={len(states)} mean nearest normalized distance="
            f"{float(np.mean(nearest_distances)):.4f}"
        )
    return samples, episode_records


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
    index = DemoNearestIndex(data)

    checkpoint_path = torch.load(args.init_checkpoint, map_location=device)
    checkpoint_config = checkpoint_path.get("config", {})
    policy = ACTPolicy(
        build_stack_act_config(
            device=device,
            image_size=args.image_size,
            use_env_state=True,
            env_state_dim=int(data.env_states.shape[1]),
            use_vae=bool(checkpoint_config.get("use_vae", True)),
            learning_rate=args.learning_rate,
        )
    ).to(device)
    policy.load_state_dict(checkpoint_path["policy"])

    dagger_samples: DaggerSamples | None = None
    history: list[dict[str, Any]] = []
    best_checkpoint: dict[str, Any] | None = None
    best_score = (-1.0, -1.0, float("-inf"))

    for round_index in range(args.rounds):
        print(
            f"\n=== DAgger round {round_index + 1}/{args.rounds} ===",
            flush=True,
        )
        round_started = time.time()
        new_samples, rollout_records = collect_dagger_round(
            policy,
            data,
            index,
            n_episodes=args.collect_episodes,
            seed=args.seed + 10000 + round_index * 1000,
            image_size=args.image_size,
            device=device,
        )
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
                ),
                image_size=args.image_size,
                device=device,
                n_episodes=args.eval_episodes,
                seed=1000 + args.seed,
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
