from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Franka MuJoCo pick-and-lift experiment with the standalone ACT policy.

This is the fast, dependency-light version used for immediate verification.
For the LeRobot 0.7-native version, see run_franka_lerobot.py.
"""


import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.act_model import ACTVAE, ProgressHead, act_loss
from src.franka_pick_env import FrankaConfig, FrankaPickEnv, action_dim, generate_franka_demos, obs_dim


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/franka/act"
RESULTS.mkdir(exist_ok=True)
DEVICE = torch.device("cpu")
torch.set_num_threads(1)
CHUNK = 8
EXEC = 6


def predict_chunk(model: ACTVAE, obs: torch.Tensor, c: int = EXEC) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        z = torch.zeros(obs.shape[0], model.mu.out_features, device=DEVICE)
        out = model.decode(obs.to(DEVICE), z)[:, :c]
    return out.cpu().numpy()


def evaluate(model: ACTVAE, n_episodes: int = 32, cfg: FrankaConfig | None = None):
    cfg = cfg or FrankaConfig()
    success = 0
    durations = []
    for i in range(n_episodes):
        env = FrankaPickEnv(cfg, seed=500 + i)
        obs = env.reset()
        done = False
        steps = 0
        while not done and steps < cfg.max_steps:
            o = torch.from_numpy(obs).float().unsqueeze(0)
            act = predict_chunk(model, o, EXEC)
            for k in range(EXEC):
                obs, _, done, _ = env.step(act[0, k])
                steps += 1
                if done:
                    break
        success += int(env.success())
        durations.append(steps)
    return {"success_rate": success / n_episodes, "mean_steps": float(np.mean(durations))}


def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    print("device:", DEVICE)
    cfg = FrankaConfig()
    print("generating demonstrations...")
    t0 = time.time()
    obs, chunks, progress = generate_franka_demos(n_episodes=300, chunk_size=CHUNK, seed=0, cfg=cfg)
    print(f"demos obs={obs.shape} chunks={chunks.shape} progress={progress.shape} ({time.time()-t0:.1f}s)")

    model = ACTVAE(obs_dim(), action_dim(), CHUNK, hidden_dim=128, latent_dim=8, num_layers=2, num_heads=4).to(DEVICE)
    phead = ProgressHead(obs_dim(), hidden_dim=128).to(DEVICE)
    opt = torch.optim.Adam(list(model.parameters()) + list(phead.parameters()), lr=3e-4)
    n = obs.shape[0]
    ot = torch.from_numpy(obs).float()
    ct = torch.from_numpy(chunks).float()
    pt = torch.from_numpy(progress).float().unsqueeze(-1)
    hist = {"recon": [], "kl": [], "progress": []}
    epochs = 100
    batch_size = 128
    print("training...")
    for ep in range(epochs):
        perm = torch.randperm(n)
        r_acc, k_acc, p_acc, count = 0.0, 0.0, 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            o = ot[idx].to(DEVICE)
            c = ct[idx].to(DEVICE)
            y = pt[idx].to(DEVICE)
            recon, mu, lv = model(o, c, deterministic=False)
            loss, rl, kl = act_loss(recon, c, mu, lv, 1e-4)
            pl = nn.functional.mse_loss(phead(o), y)
            tot = loss + pl
            opt.zero_grad()
            tot.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(phead.parameters()), 1.0)
            opt.step()
            r_acc += float(rl.item()) * len(idx)
            k_acc += float(kl.item()) * len(idx)
            p_acc += float(pl.item()) * len(idx)
            count += len(idx)
        hist["recon"].append(r_acc / count)
        hist["kl"].append(k_acc / count)
        hist["progress"].append(p_acc / count)

    metrics = evaluate(model, n_episodes=32, cfg=cfg)
    metrics["final_recon"] = hist["recon"][-1]
    metrics["final_kl"] = hist["kl"][-1]
    metrics["final_progress_mse"] = hist["progress"][-1]
    print(metrics)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("wrote", RESULTS / "metrics.json")


if __name__ == "__main__":
    main()
