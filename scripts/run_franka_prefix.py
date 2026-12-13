from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Franka MuJoCo reach-and-grasp with a prefix-conditioned ACT decoder.

Uses the project PrefixACTVAE (not LeRobot) to keep the run dependency-light.
It mirrors run_prefix_rollout.py: train BC with scheduled sampling, then
compare sync / naive-async / prefix-async execution on the Franka pick task.
"""


import json
from pathlib import Path

import numpy as np
import torch

from src.act_prefix import PrefixACTVAE, prefix_loss, sample_delays
from src.franka_pick_env import (
    FrankaConfig,
    FrankaPickEnv,
    action_dim,
    generate_franka_demos,
    obs_dim,
)


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)

CHUNK = 8
DELAY = 3


def train_bc(obs, chunks, epochs=60, batch_size=128):
    model = PrefixACTVAE(obs_dim(), action_dim(), CHUNK, hidden_dim=128, num_layers=2, num_heads=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(0)
    obs_t = torch.from_numpy(obs).float()
    chunk_t = torch.from_numpy(chunks).float()
    n = obs_t.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            o = obs_t[idx]
            c = chunk_t[idx]
            d = sample_delays(o.shape[0], DELAY, gen)
            with torch.no_grad():
                self_pred = model.decode(o)
            src = c.clone()
            use_self = torch.rand(o.shape[0], generator=gen) < 0.3
            for j in torch.where(use_self)[0]:
                dj = int(d[j])
                if dj > 0:
                    src[j, :dj] = self_pred[j, :dj]
            pred = model.decode_with_per_sample_delay(o, src, d)
            mask = torch.arange(CHUNK).unsqueeze(0) >= d.unsqueeze(1)
            loss = prefix_loss(pred, c, mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def rollout(model: PrefixACTVAE, seed: int, mode: str, cfg: FrankaConfig | None = None):
    cfg = cfg or FrankaConfig()
    env = FrankaPickEnv(cfg, seed=seed)
    obs = env.reset()
    buf = np.zeros((0, action_dim()), dtype=np.float32)
    boundary_jerks = []
    steps = 0
    done = False
    while not done and steps < cfg.max_steps:
        o = torch.from_numpy(obs).float().unsqueeze(0)
        if len(buf) == 0:
            chunk = model.decode(o)[0].cpu().numpy()
            buf = chunk
        elif mode == "prefix_async" and len(buf) == DELAY:
            prefix = torch.from_numpy(buf[:DELAY]).float().unsqueeze(0)
            chunk = model.decode(o, prefix=prefix, prefix_len=DELAY)[0].cpu().numpy()
            boundary_jerks.append(float(np.linalg.norm(chunk[DELAY] - buf[DELAY - 1])))
            buf = np.concatenate([buf, chunk[DELAY:]], axis=0)
        elif mode == "naive_async" and len(buf) == DELAY:
            chunk = model.decode(o)[0].cpu().numpy()
            boundary_jerks.append(float(np.linalg.norm(chunk[0] - buf[DELAY - 1])))
            buf = np.concatenate([buf, chunk], axis=0)
        a = buf[0]
        buf = buf[1:]
        obs, _, done, _ = env.step(a)
        steps += 1
    return {
        "steps": steps,
        "success": int(env.success()),
        "mean_boundary_jerk": float(np.mean(boundary_jerks)) if boundary_jerks else 0.0,
        "n_boundaries": len(boundary_jerks),
    }


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = FrankaConfig()
    obs, chunks, _ = generate_franka_demos(n_episodes=120, chunk_size=CHUNK, seed=0, cfg=cfg)
    model = train_bc(obs, chunks, epochs=60)

    def agg(mode):
        rows = [rollout(model, seed=400 + s, mode=mode, cfg=cfg) for s in range(16)]
        return {
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "mean_boundary_jerk": float(np.mean([r["mean_boundary_jerk"] for r in rows])),
            "mean_n_boundaries": float(np.mean([r["n_boundaries"] for r in rows])),
        }

    result = {
        "sync": agg("sync"),
        "naive_async": agg("naive_async"),
        "prefix_async": agg("prefix_async"),
    }
    print(json.dumps(result, indent=2))
    try:
        (ROOT / "results/franka/prefix" / "metrics.json").parent.mkdir(exist_ok=True)
        (ROOT / "results/franka/prefix" / "metrics.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        print("wrote results/franka/prefix/metrics.json")
    except OSError as exc:
        print("could not write metrics.json:", exc)


if __name__ == "__main__":
    main()
