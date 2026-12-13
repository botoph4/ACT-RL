from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Franka ACT-RL with the project's own ACTVAE and chunk-level PPO.

This is the controlled counterpart to ``run_franka_lerobot_rl.py``: same
environment, demonstrations and evaluation seeds, but the actor is built from
the repository's ``ACTVAE`` via ``GaussianChunkActor`` instead of LeRobot's
``ACTPolicy``.  The RL constraints match the LeRobot experiment
(``init_std=0.003``, ±0.003 clamp around the frozen BC mean, lr=1e-5,
behavior penalty/loss 1.0) so the two policies can be compared.

Run with LeRobot 0.7's uv environment (only because the evaluation/plot stack
and the repo tooling share it; the policy itself is pure torch):

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --project /path/to/lerobot-v0.7 --with mujoco \
        python run_franka_act_rl.py
"""


import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.act_model import ACTVAE, ProgressHead, act_loss
from src.franka_pick_env import (
    FrankaConfig,
    FrankaPickEnv,
    FrankaVectorEnv,
    generate_franka_demos,
    obs_dim,
)
from src.rl import ChunkPPOTrainer, GaussianChunkActor


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_franka_act_rl"
RESULTS.mkdir(exist_ok=True)
torch.set_num_threads(1)

SEED = 0
CHUNK = 8
EXEC = 6
HIDDEN = 128
LATENT = 8
N_DEMOS = 300
BC_EPOCHS = 100
PROGRESS_EPOCHS = 40
N_ENVS = 24
HORIZON = 16
RL_ITERS = 60
ACTOR_LR = 1e-5
INIT_STD = 0.003
MAX_DEVIATION = 0.003
BEHAVIOR_PENALTY = 1.0
BEHAVIOR_LOSS_WEIGHT = 1.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_act(obs, chunks, progress, device: str = "cpu", epochs: int = BC_EPOCHS):
    model = ACTVAE(
        obs_dim(), 8, CHUNK, hidden_dim=HIDDEN, latent_dim=LATENT, num_layers=2, num_heads=4
    ).to(device)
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
        for i in range(0, n, 128):
            idx = perm[i : i + 128]
            o = obs_t[idx].to(device)
            c = chunk_t[idx].to(device)
            y = prog_t[idx].to(device)
            recon, mu, lv = model(o, c, deterministic=False)
            loss, recon_loss, kl_loss = act_loss(recon, c, mu, lv, 1e-4)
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
def evaluate(mean_fn, progress_head, device: str = "cpu", n_episodes: int = 32, cfg=None):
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


def main() -> None:
    set_seed(SEED)
    device = "cpu"
    print("device:", device)
    cfg = FrankaConfig()

    print("generating Franka demonstrations...")
    t0 = time.time()
    obs, chunks, progress = generate_franka_demos(
        n_episodes=N_DEMOS, chunk_size=CHUNK, seed=0, cfg=cfg
    )
    print(f"demos: obs={obs.shape}, chunks={chunks.shape}, time={time.time()-t0:.1f}s")

    print("training project ACT + progress head...")
    t0 = time.time()
    act, progress_head, hist = train_act(obs, chunks, progress, device=device)
    print(
        f"done in {time.time()-t0:.1f}s; recon={hist['recon'][-1]:.6f}, "
        f"kl={hist['kl'][-1]:.6f}, progress={hist['progress'][-1]:.6f}"
    )

    act.eval()
    for p in act.parameters():
        p.requires_grad_(False)
    latent_dim = act.mu.out_features

    def reference_mean(o: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = torch.zeros(o.shape[0], latent_dim, device=o.device)
            return act.decode(o, z)

    print("evaluating baseline ACT...")
    baseline = evaluate(reference_mean, progress_head, device=device, n_episodes=32, cfg=cfg)
    print("baseline:", baseline)

    # Build the actor while the reference parameters are still frozen; the
    # actor deep-copies them and re-enables its own gradients.
    actor = GaussianChunkActor(
        act,
        init_std=INIT_STD,
        ref_mean_fn=reference_mean,
        max_deviation=MAX_DEVIATION,
    ).to(device)
    venv = FrankaVectorEnv(n_envs=N_ENVS, config=cfg, seed=2000)
    trainer = ChunkPPOTrainer(
        actor=actor,
        env=venv,
        ref_mean_fn=reference_mean,
        critic_obs_dim=obs_dim(),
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
                f"train_success={venv.success_rate:.2f} episodes={venv.episodes} "
                f"({time.time()-t0:.1f}s)"
            )

    print("evaluating ACT-RL...")
    rl_metrics = evaluate(actor.mean, progress_head, device=device, n_episodes=32, cfg=cfg)
    print("ACT-RL:", rl_metrics)

    torch.save(
        {
            "act": act.state_dict(),
            "actor": actor.state_dict(),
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
            "num_demos": N_DEMOS,
            "bc_epochs": BC_EPOCHS,
            "n_envs": N_ENVS,
            "horizon": HORIZON,
            "rl_iterations": RL_ITERS,
            "actor_lr": ACTOR_LR,
            "init_std": INIT_STD,
            "max_deviation": MAX_DEVIATION,
            "behavior_penalty": BEHAVIOR_PENALTY,
            "behavior_loss_weight": BEHAVIOR_LOSS_WEIGHT,
            "randomize_cube": cfg.randomize_cube,
            "cube_x_range": list(cfg.cube_x_range),
            "cube_y_range": list(cfg.cube_y_range),
        },
        "baseline_act": baseline,
        "act_rl": rl_metrics,
        "act_training_final": {
            "recon": hist["recon"][-1],
            "kl": hist["kl"][-1],
            "progress_mse": hist["progress"][-1],
        },
        "rl_train_success_rate": venv.success_rate,
        "rl_history": rl_hist,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("wrote", RESULTS / "metrics.json")


if __name__ == "__main__":
    main()
