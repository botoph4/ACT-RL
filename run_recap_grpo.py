"""Train ACT-RL with RECAP advantage conditioning and GRPO refinement.

This runner uses the fast point-mass benchmark by default so the full loop can
be exercised without a simulator.  The same trainer accepts the Franka vector
environment because both expose chunk-level ``observe``/``step`` and state
snapshot methods.
"""

from __future__ import annotations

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
    n_envs: int,
    max_steps: int,
) -> dict[str, float]:
    """Evaluate the deployment path: positive advantage condition and mean action."""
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
            chunk = actor.mean(obs, actor.positive_advantage_class)[:, :EXEC]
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
    parser.add_argument("--demos", type=int, default=200)
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--actor-lr", type=float, default=1e-5)
    parser.add_argument("--value-lr", type=float, default=3e-4)
    parser.add_argument("--behavior-weight", type=float, default=1.0)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-recap", action="store_true")
    parser.add_argument("--no-grpo", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results_recap_grpo" / "metrics.json",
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
        replay_capacity=50_000,
    )

    history: list[dict[str, float]] = []
    started = time.time()
    for iteration in range(args.iterations):
        stats = trainer.train_step(
            value_epochs=1,
            recap_epochs=1,
            grpo_epochs=1,
            batch_size=256,
            group_size=args.group_size,
            use_recap=not args.no_recap,
            use_grpo=not args.no_grpo,
        )
        history.append(stats)
        if iteration % 5 == 0 or iteration == args.iterations - 1:
            compact = " ".join(
                f"{key}={value:.4f}"
                for key, value in stats.items()
                if key in {"mean_reward", "value_loss", "recap_action_loss", "grpo_policy_loss"}
            )
            print(f"iteration {iteration}: {compact} ({time.time() - started:.1f}s)")

    final = evaluate_conditioned(
        actor,
        progress_head,
        n_envs=args.eval_envs,
        max_steps=args.max_steps,
    )
    print("RECAP+GRPO ACT:", final)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "device": str(device),
        "seed": args.seed,
        "config": vars(args) | {"output": str(args.output)},
        "baseline_act": baseline,
        "recap_grpo_act": final,
        "act_training_final": {
            key: values[-1] for key, values in train_history.items() if values
        },
        "rl_history": history,
    }
    args.output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
