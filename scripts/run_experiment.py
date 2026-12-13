from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""End-to-end ACT-RL feasibility experiment.

Runs:
  1. ACT behavior cloning on synthetic teleoperation-style demonstrations,
     jointly training a supervised 0-1 progress head.
  2. Chunk-level PPO post-training with a behavior-prior penalty.
  3. Evaluation of baseline ACT vs ACT-RL on success, speed, smoothness,
     progress accuracy, and long-horizon progress-based subtask switching.

Outputs:
  results/metrics.json
  results/training_curves.png
  results/act_vs_rl.png
  results/progress_switch_demo.png
"""


import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.act_model import ACTVAE, ProgressHead, act_loss
from src.env import EnvConfig, PointMassEnv, make_dataset
from src.rl import ChunkPPOTrainer, GaussianChunkActor, VectorizedEnv


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/pointmass/baseline"
RESULTS.mkdir(exist_ok=True)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CFG = EnvConfig()
OBS_DIM = 7
ACT_DIM = 2
CHUNK = 8
EXEC = 6
HIDDEN = 128
LATENT = 8


def predict_chunk(model, obs: torch.Tensor, c: int = EXEC) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        if isinstance(model, GaussianChunkActor):
            out = model.mean(obs.to(DEVICE))[:, :c]
        else:
            z = torch.zeros(obs.shape[0], model.mu.out_features, device=DEVICE)
            out = model.decode(obs.to(DEVICE), z)[:, :c]
    return out.cpu().numpy()


def evaluate(model, progress_head, n_envs: int = 256, max_steps: int = 160):
    venv = VectorizedEnv(n_envs, CFG, seed=123)
    jerk_acc = np.zeros(n_envs, dtype=np.float64)
    acc_acc = np.zeros(n_envs, dtype=np.float64)
    step_count = np.zeros(n_envs, dtype=np.int64)
    prog_err_sum = np.zeros(n_envs, dtype=np.float64)
    prog_count = np.zeros(n_envs, dtype=np.int64)

    for _ in range(max_steps // EXEC):
        obs = torch.from_numpy(venv.observe()).float()
        act = predict_chunk(model, obs, EXEC)
        prog_pred = float_progress(progress_head, obs)
        true_prog = venv._progress(venv.pos)
        active = ~venv.done
        prog_err_sum[active] += np.abs(prog_pred[active] - true_prog[active])
        prog_count[active] += 1
        for k in range(EXEC):
            active = ~venv.done
            _, rew, done, info = venv.step(act[:, k])
            active_after = ~venv.done
            jerk_acc[active] += info["jerk"][active]
            acc_acc[active] += info["jerk"][active] * 0.0 + np.linalg.norm(act[:, k], axis=1)[active]
            step_count[active] += 1
            if not np.any(active_after):
                break
        if not np.any(~venv.done):
            break

    success_rate = float(venv.success.mean())
    mean_steps = float(step_count[venv.success].mean()) if venv.success.any() else float("nan")
    mean_jerk = float((jerk_acc / np.maximum(step_count, 1)).mean())
    mean_acc = float((acc_acc / np.maximum(step_count, 1)).mean())
    mean_prog_err = float((prog_err_sum / np.maximum(prog_count, 1)).mean())
    return {
        "success_rate": success_rate,
        "mean_steps_to_success": mean_steps,
        "mean_jerk": mean_jerk,
        "mean_acc_norm": mean_acc,
        "progress_mae": mean_prog_err,
    }


def float_progress(progress_head, obs: torch.Tensor) -> np.ndarray:
    progress_head.eval()
    with torch.no_grad():
        p = progress_head(obs.to(DEVICE)).squeeze(-1)
    return p.cpu().numpy()


def train_act(obs, chunks, progress, epochs=50, batch_size=256):
    n = obs.shape[0]
    model = ACTVAE(OBS_DIM, ACT_DIM, CHUNK, HIDDEN, LATENT, num_layers=2, num_heads=4).to(DEVICE)
    prog = ProgressHead(OBS_DIM, HIDDEN).to(DEVICE)
    opt = torch.optim.Adam(list(model.parameters()) + list(prog.parameters()), lr=3e-4)
    obs_t = torch.from_numpy(obs)
    chunk_t = torch.from_numpy(chunks)
    prog_t = torch.from_numpy(progress).unsqueeze(-1)
    hist = {"recon": [], "kl": [], "progress": []}
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_recon, ep_kl, ep_prog = 0.0, 0.0, 0.0
        count = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            o = obs_t[idx].to(DEVICE)
            c = chunk_t[idx].to(DEVICE)
            y = prog_t[idx].to(DEVICE)
            recon, mu, lv = model(o, c, deterministic=False)
            loss, recon_loss, kl_loss = act_loss(recon, c, mu, lv, 1e-4)
            p = prog(o)
            prog_loss = nn.functional.mse_loss(p, y)
            total = loss + 1.0 * prog_loss
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(prog.parameters()), 1.0)
            opt.step()
            ep_recon += float(recon_loss.item()) * len(idx)
            ep_kl += float(kl_loss.item()) * len(idx)
            ep_prog += float(prog_loss.item()) * len(idx)
            count += len(idx)
        hist["recon"].append(ep_recon / count)
        hist["kl"].append(ep_kl / count)
        hist["progress"].append(ep_prog / count)
    return model, prog, hist


def run_progress_switch_demo(actor, progress_head, seed: int = 7, threshold: float = 0.9):
    env = PointMassEnv(CFG, seed=seed, auto_advance=False)
    obs = env.reset()
    traj = [env.state.pos.copy()]
    switches = []
    current_sub = 0
    done = False
    while not done:
        o = torch.from_numpy(obs).float().unsqueeze(0)
        act = predict_chunk(actor, o, EXEC)[0]
        for k in range(EXEC):
            obs, _, done, info = env.step(act[k])
            traj.append(env.state.pos.copy())
            o = torch.from_numpy(obs).float().unsqueeze(0)
            p = float(float_progress(progress_head, o)[0])
            if env.state.subtask_idx == current_sub and p >= threshold:
                if env.state.subtask_idx + 1 < len(env.targets):
                    env.state.subtask_idx += 1
                    env.state.subtask_start_pos = env.state.pos.copy()
                    current_sub = env.state.subtask_idx
                    switches.append(len(traj) - 1)
            if done:
                break
        if len(traj) > 400:
            break
    return np.asarray(traj), switches


def main():
    print("device:", DEVICE)
    rng = np.random.default_rng(0)
    print("generating demonstrations...")
    obs, chunks, progress = make_dataset(500, seed=0, cfg=CFG)
    if obs.shape[0] > 30000:
        keep = rng.choice(obs.shape[0], size=30000, replace=False)
        obs, chunks, progress = obs[keep], chunks[keep], progress[keep]
    print("dataset:", obs.shape, chunks.shape, "progress range", float(progress.min()), float(progress.max()))

    print("training ACT + progress head...")
    t0 = time.time()
    act, progress_head, hist = train_act(obs, chunks, progress, epochs=40, batch_size=256)
    print(f"ACT training done in {time.time()-t0:.1f}s; final recon={hist['recon'][-1]:.5f}, kl={hist['kl'][-1]:.5f}, progress={hist['progress'][-1]:.5f}")

    print("evaluating baseline ACT...")
    base_metrics = evaluate(act, progress_head)
    print("baseline:", base_metrics)

    print("running chunk-level RL post-training...")
    trainer = ChunkPPOTrainer(
        act, CFG, device=DEVICE, n_envs=64, chunk_steps=EXEC, horizon=40,
        gamma=0.995, gae_lambda=0.95, clip_eps=0.2, behavior_penalty=0.3,
    )
    rl_hist = {"policy_loss": [], "value_loss": [], "behavior_mse": [], "mean_reward": []}
    for step in range(300):
        stats = trainer.train_step(epochs=3, batch_size=512)
        for k in rl_hist:
            rl_hist[k].append(stats.get(k, 0.0))
        if step % 50 == 0 or step == 299:
            print(f"RL step {step}: reward={stats['mean_reward']:.3f} policy={stats['policy_loss']:.4f} value={stats['value_loss']:.4f} behavior_mse={stats['behavior_mse']:.5f}")

    print("evaluating ACT-RL...")
    rl_actor = trainer.actor
    rl_metrics = evaluate(rl_actor, progress_head)
    print("ACT-RL:", rl_metrics)

    metrics = {
        "device": str(DEVICE),
        "config": {
            "chunk_size": CHUNK,
            "exec_horizon": EXEC,
            "control_rate": int(1 / CFG.dt),
        },
        "baseline_act": base_metrics,
        "act_rl": rl_metrics,
        "act_training_final": {
            "recon": hist["recon"][-1],
            "kl": hist["kl"][-1],
            "progress": hist["progress"][-1],
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    # Training curves.
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(hist["recon"], label="recon")
    axes[0, 0].set_title("ACT reconstruction loss")
    axes[0, 1].plot(hist["kl"], label="KL", color="orange")
    axes[0, 1].set_title("VAE KL loss")
    axes[1, 0].plot(hist["progress"], label="progress MSE", color="green")
    axes[1, 0].set_title("Progress head MSE")
    axes[1, 1].plot(rl_hist["mean_reward"], label="mean chunk reward", color="purple")
    axes[1, 1].set_title("RL post-training mean reward")
    for ax in axes.flat:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("ACT-RL training curves")
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png", dpi=140)
    plt.close(fig)

    # Baseline vs RL bar comparison.
    keys = ["success_rate", "mean_steps_to_success", "mean_jerk", "mean_acc_norm", "progress_mae"]
    labels = ["success", "steps", "jerk", "acc_norm", "progress_mae"]
    base_vals = [base_metrics[k] for k in keys]
    rl_vals = [rl_metrics[k] for k in keys]
    fig, axes = plt.subplots(1, len(keys), figsize=(16, 4))
    for ax, label, b, r in zip(axes, labels, base_vals, rl_vals):
        ax.bar(["ACT", "ACT-RL"], [b, r], color=["#7aa6c2", "#d98c5f"])
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Baseline ACT vs ACT-RL (lower is better for steps/jerk/acc/progress_mae)")
    fig.tight_layout()
    fig.savefig(RESULTS / "act_vs_rl.png", dpi=140)
    plt.close(fig)

    # Progress-switch demo.
    traj, switches = run_progress_switch_demo(rl_actor, progress_head)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(traj[:, 0], traj[:, 1], lw=1.2, color="#444444", label="trajectory")
    ax.scatter(traj[0, 0], traj[0, 1], c="green", label="start")
    for i, t in enumerate(CFG.subtask_targets):
        ax.scatter(t[0], t[1], c="red", marker="x", s=90, label="targets" if i == 0 else None)
    for s in switches:
        ax.scatter(traj[s, 0], traj[s, 1], c="blue", marker="^", label="switch" if s == switches[0] else None)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_title("Progress-based subtask switching demo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "progress_switch_demo.png", dpi=140)
    plt.close(fig)

    print("wrote results to", RESULTS)


if __name__ == "__main__":
    main()
