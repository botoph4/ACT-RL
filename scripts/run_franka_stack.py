#!/usr/bin/env python3
"""Franka three-block stacking: ACT behavior cloning baseline + chunk-level
PPO post-training, with a shared evaluation harness for the BC-vs-RL
comparison.

Run (LeRobot 0.7's uv environment only because it provides torch/numpy/mujoco):

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
        python scripts/run_franka_stack.py --demos 50 --bc-epochs 120 \
        --iterations 40 --eval-episodes 16

Metrics are written to ``results/franka/stack/metrics.json``.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.act_model import ACTVAE, ProgressHead, act_loss
from src.franka_stack_demos import generate_stack_demos
from src.franka_stack_env import (
    FrankaStackEnv,
    FrankaStackVectorEnv,
    StackConfig,
    obs_dim,
)
from src.rl import ChunkPPOTrainer, GaussianChunkActor


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/franka/stack"
RESULTS.mkdir(parents=True, exist_ok=True)

CHUNK = 8
EXEC = 6
HIDDEN = 128
LATENT = 8
ACTION_DIM = 8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_act(obs, chunks, progress, device, epochs):
    model = ACTVAE(obs_dim(), ACTION_DIM, CHUNK, hidden_dim=HIDDEN, latent_dim=LATENT, split_gripper=True).to(device)
    phead = ProgressHead(obs_dim(), HIDDEN).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(phead.parameters()), lr=3e-4)
    obs_t = torch.from_numpy(obs).float()
    chunk_t = torch.from_numpy(chunks).float()
    prog_t = torch.from_numpy(progress).float().unsqueeze(-1)
    n = obs_t.shape[0]
    hist = {"recon": [], "kl": [], "progress": []}
    for _ in range(epochs):
        model.train()
        phead.train()
        perm = torch.randperm(n)
        r_acc = k_acc = p_acc = 0.0
        count = 0
        for i in range(0, n, 256):
            idx = perm[i : i + 256]
            o = obs_t[idx].to(device)
            c = chunk_t[idx].to(device)
            y = prog_t[idx].to(device)
            recon, mu, lv = model(o, c, deterministic=False)
            z = model.sample_z(mu, lv, deterministic=False)
            gripper_logit = model.decode_gripper_logit(o, z)
            # Joints are regressed with MSE; the suction dim uses BCE against
            # attach=1 / release=0 so the bimodal signal is learned sharply.
            joints_mse = nn.functional.mse_loss(recon[..., :7], c[..., :7])
            gripper_target = (c[..., 7:8] / 0.04).clamp(0.0, 1.0)
            gripper_bce = 5.0 * nn.functional.binary_cross_entropy_with_logits(
                gripper_logit, gripper_target
            )
            kl_loss = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            loss = joints_mse + gripper_bce + 1e-2 * kl_loss
            recon_loss = joints_mse + gripper_bce
            pl = nn.functional.mse_loss(phead(o), y)
            total = loss + pl
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(phead.parameters()), 1.0)
            opt.step()
            r_acc += float(recon_loss.item()) * len(idx)
            k_acc += float(kl_loss.item()) * len(idx)
            p_acc += float(pl.item()) * len(idx)
            count += len(idx)
        hist["recon"].append(r_acc / count)
        hist["kl"].append(k_acc / count)
        hist["progress"].append(p_acc / count)
    model.eval()
    phead.eval()
    return model, phead, hist


@torch.no_grad()
def evaluate(mean_fn, device, n_episodes, cfg):
    successes = 0
    durations = []
    jerks = []
    progress_values = []
    for i in range(n_episodes):
        env = FrankaStackEnv(cfg, seed=1000 + i)
        obs = env.reset()
        done = False
        steps = 0
        jerk_sum = 0.0
        last = None
        while not done and steps < cfg.max_steps:
            o = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            chunk = mean_fn(o)[0, :EXEC].cpu().numpy()
            for k in range(EXEC):
                if done or steps >= cfg.max_steps:
                    break
                if last is not None:
                    jerk_sum += float(np.linalg.norm(chunk[k] - last))
                last = chunk[k]
                obs, _, done, _ = env.step(chunk[k])
                steps += 1
        successes += int(env.success())
        durations.append(steps)
        jerks.append(jerk_sum / max(1, steps))
        progress_values.append(env.progress())
    return {
        "success_rate": successes / n_episodes,
        "avg_steps": float(np.mean(durations)),
        "avg_jerk": float(np.mean(jerks)),
        "final_progress": float(np.mean(progress_values)),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=int, default=60)
    p.add_argument("--bc-epochs", type=int, default=150)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--n-envs", type=int, default=24)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-std", type=float, default=0.01)
    p.add_argument("--max-deviation", type=float, default=0.05)
    p.add_argument("--actor-lr", type=float, default=1e-5)
    p.add_argument("--behavior-weight", type=float, default=1.0)
    p.add_argument("--rl-off", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cpu"
    torch.set_num_threads(1)
    cfg = StackConfig()

    print("generating stacking demonstrations...")
    started = time.time()
    obs, chunks, progress = generate_stack_demos(n_episodes=args.demos, seed=args.seed)
    print(f"demos: obs {obs.shape}, chunks {chunks.shape}, time {time.time() - started:.1f}s")

    print("training ACT + progress head (BC baseline)...")
    act, phead, bc_hist = train_act(obs, chunks, progress, device, args.bc_epochs)
    print(
        f"BC: recon={bc_hist['recon'][-1]:.4f} progress_mse={bc_hist['progress'][-1]:.4f}"
    )

    def bc_mean(observation):
        z = torch.zeros(observation.shape[0], LATENT, device=observation.device)
        return act.decode(observation, z)

    baseline = evaluate(bc_mean, device, args.eval_episodes, cfg)
    print("baseline ACT:", baseline)

    metrics = {"bc": baseline, "rl": None, "config": {"demos": args.demos, "bc_epochs": args.bc_epochs}}

    if not args.rl_off:
        act.eval()
        for parameter in act.parameters():
            parameter.requires_grad_(False)

        def ref_mean(observation):
            z = torch.zeros(observation.shape[0], LATENT, device=observation.device)
            return act.decode(observation, z)

        env = FrankaStackVectorEnv(args.n_envs, cfg, seed=args.seed)
        trainer = ChunkPPOTrainer(
            act=act,
            env=env,
            ref_mean_fn=ref_mean,
            critic_obs_dim=obs_dim(),
            device=device,
            n_envs=args.n_envs,
            chunk_steps=EXEC,
            horizon=args.horizon,
            behavior_penalty=args.behavior_weight,
            behavior_loss_weight=args.behavior_weight,
            learning_rate=args.actor_lr,
        )
        # Tighten exploration around the BC mean for a stable first RL run.
        with torch.no_grad():
            std = torch.full((ACTION_DIM,), np.log(args.init_std))
            std[7] = np.log(max(2e-3, args.init_std / 10.0))
            trainer.actor.log_std.copy_(std)

        print("chunk-level PPO post-training...")
        rl_curve = []
        for it in range(args.iterations):
            stats = trainer.train_step()
            rl_curve.append(stats)
            if (it + 1) % 5 == 0 or it == args.iterations - 1:
                rl_eval = evaluate(trainer.actor.mean, device, args.eval_episodes, cfg)
                print(
                    f"iter {it + 1}: reward={stats['mean_reward']:.3f} "
                    f"policy_loss={stats['policy_loss']:.4f} rl_eval={rl_eval}"
                )
        rl_final = evaluate(trainer.actor.mean, device, args.eval_episodes, cfg)
        print("RL final:", rl_final)
        metrics["rl"] = rl_final
        metrics["rl_curve"] = rl_curve

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"metrics written to {RESULTS / 'metrics.json'}")


if __name__ == "__main__":
    main()
