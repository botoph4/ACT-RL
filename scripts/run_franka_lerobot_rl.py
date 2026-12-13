from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Franka + LeRobot 0.7 ACT with a progress head and chunk-level RL post-training.

Stages:
  1. generate scripted Franka approach-grasp-lift demonstrations;
  2. train LeRobot 0.7's ``ACTPolicy`` by behavior cloning;
  3. train the project's supervised 0-1 progress head on the same demos;
  4. post-train a Gaussian chunk actor built from the ACT decoder with
     chunk-level PPO, using the frozen BC policy as behavior prior;
  5. evaluate baseline ACT vs ACT-RL on success, speed, smoothness and
     progress accuracy.

RL hyperparameters can be overridden with ``ACT_RL_*`` environment variables
(``ITERS``, ``N_ENVS``, ``HORIZON``, ``LR``, ``BEHAVIOR_PENALTY``,
``BEHAVIOR_LOSS_WEIGHT``, ``REWARD_JERK``, ``REWARD_QVEL``, ``REWARD_QACC``,
``MAX_DEVIATION``, ``INIT_STD``, ``SEED``).  ``MAX_DEVIATION`` bounds how far the RL mean may
drift from the frozen BC mean per action element; without it the policy can
drive the simulated arm with a single large joint-target jump.

Run with LeRobot 0.7's uv environment and mujoco injected:

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --project /path/to/lerobot-v0.7 --with mujoco \
        python run_franka_lerobot_rl.py
"""


import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lerobot.policies.act.modeling_act import ACTPolicy

from src.act_model import ProgressHead
from src.franka_pick_env import (
    FrankaConfig,
    FrankaPickEnv,
    FrankaVectorEnv,
    generate_franka_demos,
)
from src.lerobot_act import (
    CHUNK,
    EXEC,
    OBS_DIM,
    LeRobotChunkActor,
    build_config,
    make_reference_mean,
    train_bc,
)
from src.rl import ChunkPPOTrainer


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_franka_lerobot_rl"
RESULTS.mkdir(exist_ok=True)
torch.set_num_threads(1)

SEED = int(os.environ.get("ACT_RL_SEED", "0"))
N_ENVS = int(os.environ.get("ACT_RL_N_ENVS", "24"))
HORIZON = int(os.environ.get("ACT_RL_HORIZON", "16"))
RL_ITERS = int(os.environ.get("ACT_RL_ITERS", "60"))
ACTOR_LR = float(os.environ.get("ACT_RL_LR", "1e-5"))
BEHAVIOR_PENALTY = float(os.environ.get("ACT_RL_BEHAVIOR_PENALTY", "1.0"))
BEHAVIOR_LOSS_WEIGHT = float(os.environ.get("ACT_RL_BEHAVIOR_LOSS_WEIGHT", "1.0"))
REWARD_JERK = float(os.environ.get("ACT_RL_REWARD_JERK", "0.05"))
REWARD_QVEL = float(os.environ.get("ACT_RL_REWARD_QVEL", "0.0"))
REWARD_QACC = float(os.environ.get("ACT_RL_REWARD_QACC", "0.0"))
MAX_DEVIATION = float(os.environ.get("ACT_RL_MAX_DEVIATION", "0.003"))
INIT_STD = float(os.environ.get("ACT_RL_INIT_STD", "0.003"))
PROGRESS_EPOCHS = 40


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_progress_head(
    obs: np.ndarray,
    progress: np.ndarray,
    device: str = "cpu",
    epochs: int = PROGRESS_EPOCHS,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
):
    head = ProgressHead(obs.shape[1], hidden_dim=128).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=learning_rate)
    obs_t = torch.from_numpy(obs).float()
    y_t = torch.from_numpy(progress).float().unsqueeze(-1)
    n = obs_t.shape[0]
    hist: list[float] = []
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(n)
        acc, count = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            o = obs_t[idx].to(device)
            y = y_t[idx].to(device)
            loss = nn.functional.mse_loss(head(o), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc += float(loss.item()) * len(idx)
            count += len(idx)
        hist.append(acc / count)
    return head, hist


@torch.no_grad()
def evaluate(
    mean_fn,
    progress_head: nn.Module,
    device: str = "cpu",
    n_episodes: int = 32,
    cfg: FrankaConfig | None = None,
):
    """Run the chunk actor deterministically and collect task metrics."""
    cfg = cfg or FrankaConfig()
    progress_head.eval()
    successes = 0
    durations, jerks, accs, prog_errs = [], [], [], []
    qvels, qaccs, max_qvels = [], [], []
    for i in range(n_episodes):
        env = FrankaPickEnv(cfg, seed=1000 + i)
        obs = env.reset()
        done = False
        steps = 0
        jerk_sum = acc_sum = prog_sum = 0.0
        qvel_sum = qacc_sum = max_qvel = 0.0
        prog_n = 0
        prev_qvel = env.data.qvel[:7].copy()
        while not done and steps < cfg.max_steps:
            o = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            pred = float(progress_head(o).item())
            prog_sum += abs(pred - env.progress())
            prog_n += 1
            chunk = mean_fn(o)[0, :EXEC].cpu().numpy()
            for k in range(EXEC):
                obs, _, done, info = env.step(chunk[k])
                steps += 1
                jerk_sum += info["jerk"]
                acc_sum += info["acc_norm"]
                qvel = env.data.qvel[:7]
                qvel_norm = float(np.linalg.norm(qvel))
                qvel_sum += qvel_norm
                qacc_sum += float(np.linalg.norm(qvel - prev_qvel))
                max_qvel = max(max_qvel, qvel_norm)
                prev_qvel = qvel.copy()
                if done:
                    break
        successes += int(env.success())
        durations.append(steps)
        jerks.append(jerk_sum / max(1, steps))
        accs.append(acc_sum / max(1, steps))
        prog_errs.append(prog_sum / max(1, prog_n))
        qvels.append(qvel_sum / max(1, steps))
        qaccs.append(qacc_sum / max(1, steps))
        max_qvels.append(max_qvel)
    return {
        "success_rate": successes / n_episodes,
        "mean_steps": float(np.mean(durations)),
        "mean_jerk": float(np.mean(jerks)),
        "mean_acc_norm": float(np.mean(accs)),
        "progress_mae": float(np.mean(prog_errs)),
        "mean_joint_vel": float(np.mean(qvels)),
        "mean_joint_acc": float(np.mean(qaccs)),
        "max_joint_vel": float(np.mean(max_qvels)),
    }


def main():
    set_seed(SEED)
    device = "cpu"
    print("device:", device)
    cfg = FrankaConfig()

    print("generating Franka demonstrations...")
    t0 = time.time()
    obs, actions, progress = generate_franka_demos(n_episodes=300, chunk_size=CHUNK, seed=0, cfg=cfg)
    print(f"demos: obs={obs.shape}, actions={actions.shape}, progress={progress.shape}, time={time.time()-t0:.1f}s")

    config = build_config(device)
    policy = ACTPolicy(config).to(device)

    print("training LeRobot ACT policy...")
    t0 = time.time()
    bc_hist = train_bc(
        policy,
        obs,
        actions,
        device=device,
        epochs=100,
        batch_size=128,
        learning_rate=config.optimizer_lr,
    )
    print(
        f"BC done in {time.time()-t0:.1f}s; "
        f"final l1={bc_hist['l1'][-1]:.5f}, kl={bc_hist['kl'][-1]:.5f}"
    )

    print("training progress head...")
    t0 = time.time()
    progress_head, prog_hist = train_progress_head(obs, progress, device=device)
    print(f"progress head done in {time.time()-t0:.1f}s; final MSE={prog_hist[-1]:.6f}")

    reference_mean = make_reference_mean(policy, device=device)

    print("evaluating baseline ACT...")
    baseline = evaluate(reference_mean, progress_head, device=device, n_episodes=32, cfg=cfg)
    print("baseline:", baseline)

    print("chunk-level RL post-training...")
    actor = LeRobotChunkActor(
        policy,
        device=device,
        init_std=INIT_STD,
        ref_mean_fn=reference_mean,
        max_deviation=MAX_DEVIATION,
    )
    rl_cfg = FrankaConfig(reward_jerk=REWARD_JERK, reward_qvel=REWARD_QVEL, reward_qacc=REWARD_QACC)
    venv = FrankaVectorEnv(n_envs=N_ENVS, config=rl_cfg, seed=2000)
    trainer = ChunkPPOTrainer(
        actor=actor,
        env=venv,
        ref_mean_fn=reference_mean,
        critic_obs_dim=OBS_DIM,
        device=device,
        chunk_steps=EXEC,
        horizon=HORIZON,
        gamma=0.995,
        gae_lambda=0.95,
        clip_eps=0.2,
        behavior_penalty=BEHAVIOR_PENALTY,
        learning_rate=ACTOR_LR,
        behavior_loss_weight=BEHAVIOR_LOSS_WEIGHT,
    )
    rl_hist = {"mean_reward": [], "policy_loss": [], "value_loss": [], "behavior_mse": []}
    t0 = time.time()
    for step in range(RL_ITERS):
        stats = trainer.train_step(epochs=3, batch_size=256)
        for key in rl_hist:
            rl_hist[key].append(stats.get(key, 0.0))
        if step % 10 == 0 or step == RL_ITERS - 1:
            print(
                f"RL step {step}: reward={stats['mean_reward']:.3f} "
                f"policy={stats['policy_loss']:.4f} value={stats['value_loss']:.4f} "
                f"behavior_mse={stats['behavior_mse']:.6f} "
                f"train_success={venv.success_rate:.2f} episodes={venv.episodes} ({time.time()-t0:.1f}s)"
            )

    print("evaluating ACT-RL...")
    rl_metrics = evaluate(actor.mean, progress_head, device=device, n_episodes=32, cfg=cfg)
    print("ACT-RL:", rl_metrics)

    torch.save(
        {
            "actor": actor.state_dict(),
            "reference": policy.model.state_dict(),
            "progress_head": progress_head.state_dict(),
            "chunk_size": CHUNK,
            "exec_horizon": EXEC,
            "max_deviation": MAX_DEVIATION,
        },
        RESULTS / "checkpoint.pt",
    )

    metrics = {
        "device": device,
        "seed": SEED,
        "config": {
            "chunk_size": CHUNK,
            "exec_horizon": EXEC,
            "n_envs": N_ENVS,
            "horizon": HORIZON,
            "rl_iterations": RL_ITERS,
            "actor_lr": ACTOR_LR,
            "behavior_penalty": BEHAVIOR_PENALTY,
            "behavior_loss_weight": BEHAVIOR_LOSS_WEIGHT,
            "reward_jerk": REWARD_JERK,
            "reward_qvel": REWARD_QVEL,
            "reward_qacc": REWARD_QACC,
            "max_deviation": MAX_DEVIATION,
            "init_std": INIT_STD,
            "num_demos": 300,
            "bc_epochs": 100,
            "progress_epochs": PROGRESS_EPOCHS,
            "randomize_cube": cfg.randomize_cube,
            "cube_x_range": list(cfg.cube_x_range),
            "cube_y_range": list(cfg.cube_y_range),
        },
        "baseline_act": baseline,
        "act_rl": rl_metrics,
        "bc_training_final": {"l1": bc_hist["l1"][-1], "kl": bc_hist["kl"][-1]},
        "progress_training_final_mse": prog_hist[-1],
        "rl_train_success_rate": venv.success_rate,
        "rl_history": rl_hist,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("wrote", RESULTS / "metrics.json")


if __name__ == "__main__":
    main()
