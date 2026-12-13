from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Sweep the behavior-prior weight from 0.1 to 1.0 on top of one BC checkpoint."""


import json
from pathlib import Path

import numpy as np
import torch

from run_prefix_rl import CHUNK, rollout_stats, run_rl, train_bc
from src.env import EnvConfig, make_dataset


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)

WEIGHTS = [0.05, 0.08, 0.10, 0.12, 0.15]
SPEED_WEIGHT = 0.005


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = EnvConfig()
    obs, chunks, _ = make_dataset(500, seed=0, cfg=cfg, chunk_size=CHUNK)
    ref = train_bc(obs, chunks, epochs=120)
    baseline = rollout_stats(ref.decode)
    print("baseline:", baseline)

    rows = []
    for w in WEIGHTS:
        print(f"\n=== behavior_weight={w} ===")
        actor, _ = run_rl(
            ref, behavior_weight=w, iters=40, episodes=6, speed_weight=SPEED_WEIGHT
        )
        stats = rollout_stats(actor.mean)
        row = {"behavior_weight": w, **stats}
        rows.append(row)
        print("result:", row)

    # Pick best: highest success, then fewest steps, then lowest jerk.
    best = max(rows, key=lambda r: (r["success_rate"], -r["mean_steps"], -r["mean_boundary_jerk"]))
    result = {"baseline": baseline, "sweep": rows, "best": best}
    print("\nBEST:", best)
    try:
        (ROOT / "results/pointmass/prefix" / "sweep.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("wrote results/pointmass/prefix/sweep.json")
    except OSError as exc:
        print("could not write sweep.json:", exc)


if __name__ == "__main__":
    main()
