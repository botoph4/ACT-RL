from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Asynchronous prefix rollout for a trained PrefixACTVAE.

Implements the deterministic-ACT analogue of real-time chunking:

* sync: generate a new chunk only when the action buffer is empty;
* prefix: when the buffer has fewer than ``d`` committed steps left, generate a
  new chunk conditioned on those ``d`` steps and append only its suffix.

The boundary jerk is measured between the last committed prefix step and the
first generated suffix step.
"""


import json
from pathlib import Path

import numpy as np
import torch

from src.act_prefix import PrefixACTVAE, sample_delays, prefix_loss
from src.env import EnvConfig, PointMassEnv, action_dim, make_dataset, obs_dim


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)

CHUNK = 8
EXEC = 5
DELAY = 3


def train_decoder(obs, chunks, epochs: int = 40, batch_size: int = 128):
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
            # Scheduled sampling: sometimes continue from the model's own
            # predicted prefix so train/inference prefix distributions match.
            with torch.no_grad():
                self_pred = model.decode(o)
            prefix_source = c.clone()
            use_self = torch.rand(o.shape[0], generator=gen) < 0.3
            for i in torch.where(use_self)[0]:
                di = int(d[i])
                if di > 0:
                    prefix_source[i, :di] = self_pred[i, :di]
            pred = model.decode_with_per_sample_delay(o, prefix_source, d)
            mask = torch.arange(CHUNK).unsqueeze(0) >= d.unsqueeze(1)
            loss = prefix_loss(pred, c, mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def rollout(model: PrefixACTVAE, seed: int, mode: str, d: int, max_steps: int = 160):
    """mode: 'sync' | 'naive_async' | 'prefix_async'."""
    env = PointMassEnv(EnvConfig(), seed=seed)
    obs = env.reset()
    buf = np.zeros((0, action_dim()), dtype=np.float32)
    boundary_jerks = []
    steps = 0
    done = False
    while not done and steps < max_steps:
        o = torch.from_numpy(obs).float().unsqueeze(0)
        if len(buf) == 0:
            chunk = model.decode(o)[0].cpu().numpy()
            buf = chunk
        elif mode == "prefix_async" and len(buf) == d:
            prefix = torch.from_numpy(buf[:d]).float().unsqueeze(0)
            chunk = model.decode(o, prefix=prefix, prefix_len=d)[0].cpu().numpy()
            boundary_jerks.append(float(np.linalg.norm(chunk[d] - buf[d - 1])))
            buf = np.concatenate([buf, chunk[d:]], axis=0)
        elif mode == "naive_async" and len(buf) == d:
            chunk = model.decode(o)[0].cpu().numpy()
            boundary_jerks.append(float(np.linalg.norm(chunk[0] - buf[d - 1])))
            buf = np.concatenate([buf, chunk], axis=0)
        a = buf[0]
        buf = buf[1:]
        obs, _, done, _ = env.step(a)
        steps += 1
    return {
        "steps": steps,
        "success": env.state.done and env.state.subtask_idx == len(env.targets) - 1,
        "mean_boundary_jerk": float(np.mean(boundary_jerks)) if boundary_jerks else 0.0,
        "n_boundaries": len(boundary_jerks),
    }


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = EnvConfig()
    obs, chunks, _ = make_dataset(500, seed=0, cfg=cfg)
    model = train_decoder(obs, chunks, epochs=60)

    sync = [rollout(model, seed=s, mode="sync", d=DELAY) for s in range(32)]
    naive = [rollout(model, seed=s, mode="naive_async", d=DELAY) for s in range(32)]
    pref = [rollout(model, seed=s, mode="prefix_async", d=DELAY) for s in range(32)]

    def agg(rows):
        return {
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "mean_boundary_jerk": float(np.mean([r["mean_boundary_jerk"] for r in rows])),
            "mean_n_boundaries": float(np.mean([r["n_boundaries"] for r in rows])),
        }

    result = {"sync": agg(sync), "naive_async": agg(naive), "prefix_async": agg(pref)}
    print(json.dumps(result, indent=2))
    try:
        (ROOT / "results/pointmass/prefix" / "rollout.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        print("wrote results/pointmass/prefix/rollout.json")
    except OSError as exc:
        print("could not write rollout.json:", exc)


if __name__ == "__main__":
    main()
