from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Train ACT-RL with RECAP advantage conditioning and GRPO refinement.

This runner uses the fast point-mass benchmark by default so the full loop can
be exercised without a simulator.  The same trainer accepts the Franka vector
environment because both expose chunk-level ``observe``/``step`` and state
snapshot methods.
"""


import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import run_experiment
from run_experiment import CFG, EXEC, evaluate, train_act
from src.env import make_dataset
from src.recap_grpo import AdvantageConditionedChunkActor, RecapGRPOTrainer
from src.rl import VectorizedEnv


ROOT = Path(__file__).resolve().parent


def evaluate_conditioned(
    actor: AdvantageConditionedChunkActor,
    progress_head,
    *,
    advantage_class: int | None,
    n_envs: int,
    max_steps: int,
    reference_mean_fn=None,
    max_deviation_to_reference: float | None = None,
) -> dict[str, float]:
    """Evaluate the deployment path for one advantage condition (mean action).

    ``max_deviation_to_reference`` optionally clamps the deployed mean to the
    frozen BC mean.  Training may explore further; deployment stays near the
    behavior that is known to succeed.
    """
    device = next(actor.parameters()).device
    env = VectorizedEnv(n_envs, CFG, seed=123)
    jerk = np.zeros(n_envs, dtype=np.float64)
    acc = np.zeros(n_envs, dtype=np.float64)
    steps = np.zeros(n_envs, dtype=np.int64)
    progress_error = np.zeros(n_envs, dtype=np.float64)
    progress_count = np.zeros(n_envs, dtype=np.int64)

    for _ in range(max_steps // EXEC):
        obs = torch.from_numpy(env.observe()).float().to(device)
        with torch.no_grad():
            chunk = actor.mean(obs, advantage_class)
            if reference_mean_fn is not None and max_deviation_to_reference is not None:
                reference = reference_mean_fn(obs)
                chunk = reference + (chunk - reference).clamp(
                    -max_deviation_to_reference, max_deviation_to_reference
                )
            chunk = chunk[:, :EXEC]
            predicted_progress = progress_head(obs).squeeze(-1)
        true_progress = env._progress(env.pos)
        active = ~env.done
        progress_error[active] += np.abs(
            predicted_progress.cpu().numpy()[active] - true_progress[active]
        )
        progress_count[active] += 1

        chunk_np = chunk.cpu().numpy()
        for k in range(EXEC):
            active = ~env.done
            _, _, _, info = env.step(chunk_np[:, k])
            jerk[active] += info["jerk"][active]
            acc[active] += np.linalg.norm(chunk_np[:, k], axis=1)[active]
            steps[active] += 1
            if not np.any(~env.done):
                break
        if not np.any(~env.done):
            break

    return {
        "success_rate": float(env.success.mean()),
        "mean_steps_to_success": (
            float(steps[env.success].mean()) if env.success.any() else float("nan")
        ),
        "mean_jerk": float((jerk / np.maximum(steps, 1)).mean()),
        "mean_acc_norm": float((acc / np.maximum(steps, 1)).mean()),
        "progress_mae": float(
            (progress_error / np.maximum(progress_count, 1)).mean()
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", type=int, default=500)
    parser.add_argument("--bc-epochs", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--group-rollout-chunks", type=int, default=2)
    parser.add_argument("--actor-lr", type=float, default=1e-5)
    parser.add_argument("--value-lr", type=float, default=1e-4)
    parser.add_argument("--behavior-weight", type=float, default=1.0)
    parser.add_argument("--demo-advantage-class", choices=["positive", "neutral", "negative"], default="neutral")
    parser.add_argument("--deploy-max-deviation", type=float, default=0.1)
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-recap", action="store_true")
    parser.add_argument("--no-grpo", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/pointmass/recap_grpo" / "metrics.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")
    # ``run_experiment`` helpers read this module global internally.
    run_experiment.DEVICE = device

    print(f"device: {device}")
    print("generating demonstrations...")
    obs, chunks, progress = make_dataset(args.demos, seed=args.seed, cfg=CFG)
    print("dataset:", obs.shape, chunks.shape)

    print("training ACT + progress head...")
    started = time.time()
    act, progress_head, train_history = train_act(
        obs,
        chunks,
        progress,
        epochs=args.bc_epochs,
        batch_size=256,
    )
    print(f"ACT training: {time.time() - started:.1f}s")

    baseline = evaluate(
        act,
        progress_head,
        n_envs=args.eval_envs,
        max_steps=args.max_steps,
    )
    print("baseline ACT:", baseline)

    act.eval()
    for parameter in act.parameters():
        parameter.requires_grad_(False)
    latent_dim = act.mu.out_features

    def reference_mean(observation: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            latent = torch.zeros(
                observation.shape[0],
                latent_dim,
                device=observation.device,
            )
            return act.decode(observation, latent)

    actor = AdvantageConditionedChunkActor(
        act,
        init_std=0.05,
        ref_mean_fn=reference_mean,
        max_deviation=0.25,
    )
    env = VectorizedEnv(args.n_envs, CFG, seed=2000 + args.seed)
    trainer = RecapGRPOTrainer(
        actor=actor,
        env=env,
        ref_mean_fn=reference_mean,
        critic_obs_dim=obs.shape[1],
        device=device,
        chunk_steps=EXEC,
        horizon=args.horizon,
        clip_eps=0.2,
        actor_lr=args.actor_lr,
        value_lr=args.value_lr,
        behavior_loss_weight=args.behavior_weight,
        replay_capacity=200_000,
    )
    demo_class = {
        "positive": actor.positive_advantage_class,
        "neutral": actor.neutral_advantage_class,
        "negative": 0,
    }[args.demo_advantage_class]
    demo_count = trainer.add_demonstrations(obs, chunks, advantage_class=demo_class)
    print(f"seeded replay with {demo_count} demonstration chunks as class {demo_class}")

    history: list[dict[str, float]] = []
    started = time.time()
    for iteration in range(args.iterations):
        stats = trainer.train_step(
            value_epochs=4,
            recap_epochs=1,
            grpo_epochs=2,
            batch_size=256,
            group_size=args.group_size,
            group_rollout_chunks=args.group_rollout_chunks,
            use_recap=not args.no_recap,
            use_grpo=not args.no_grpo,
        )
        history.append(stats)
        if iteration % 5 == 0 or iteration == args.iterations - 1:
            compact = " ".join(
                f"{key}={value:.4f}"
                for key, value in stats.items()
                if key
                in {
                    "mean_reward",
                    "value_loss",
                    "recap_action_loss",
                    "recap_behavior_loss",
                    "grpo_policy_loss",
                    "grpo_ratio_mean",
                    "grpo_advantage_abs_mean",
                    "grpo_actor_std",
                    "grpo_grad_norm",
                }
            )
            print(f"iteration {iteration}: {compact} ({time.time() - started:.1f}s)")

    conditions = {
        "positive": actor.positive_advantage_class,
        "neutral": actor.neutral_advantage_class,
        "unconditioned": None,
    }

    def eval_conditions(max_deviation):
        return {
            name: evaluate_conditioned(
                actor,
                progress_head,
                advantage_class=advantage_class,
                n_envs=args.eval_envs,
                max_steps=args.max_steps,
                reference_mean_fn=reference_mean,
                max_deviation_to_reference=max_deviation,
            )
            for name, advantage_class in conditions.items()
        }

    deployed = eval_conditions(args.deploy_max_deviation)
    unclamped = eval_conditions(None)
    final = deployed["positive"]
    print("RECAP+GRPO ACT deployed (positive):", final)
    print("RECAP+GRPO ACT deployed (neutral):", deployed["neutral"])
    print("RECAP+GRPO ACT deployed (unconditioned):", deployed["unconditioned"])
    print("RECAP+GRPO ACT unclamped (positive):", unclamped["positive"])

    checkpoint_path = args.output.parent / "checkpoint.pt"
    torch.save(
        {
            "act": act.state_dict(),
            "actor": actor.state_dict(),
            "progress_head": progress_head.state_dict(),
            "critic": trainer.critic.state_dict(),
            "config": vars(args),
        },
        checkpoint_path,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "device": str(device),
        "seed": args.seed,
        "config": vars(args) | {"output": str(args.output)},
        "demos_in_replay": demo_count,
        "baseline_act": baseline,
        "recap_grpo_act": final,
        "recap_grpo_act_deployed_positive": deployed["positive"],
        "recap_grpo_act_deployed_neutral": deployed["neutral"],
        "recap_grpo_act_deployed_unconditioned": deployed["unconditioned"],
        "recap_grpo_act_unclamped_positive": unclamped["positive"],
        "recap_grpo_act_unclamped_neutral": unclamped["neutral"],
        "recap_grpo_act_unclamped_unconditioned": unclamped["unconditioned"],
        "act_training_final": {
            key: values[-1] for key, values in train_history.items() if values
        },
        "rl_history": history,
    }
    args.output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
