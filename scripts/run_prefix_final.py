from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Multi-seed stable evaluation of the chosen ACT-RL prefix configuration."""


import json
import os
from pathlib import Path

import numpy as np
import torch

from run_prefix_rl import CHUNK, rollout_stats, run_rl, train_bc
from src.env import EnvConfig, make_dataset


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)

BEHAVIOR = float(os.environ.get("ACT_RL_BEHAVIOR", "0.10"))
SPEED = float(os.environ.get("ACT_RL_SPEED", "0.008"))
ITERS = int(os.environ.get("ACT_RL_ITERS", "80"))
EPISODES = int(os.environ.get("ACT_RL_EPISODES", "16"))
SEEDS = int(os.environ.get("ACT_RL_SEEDS", "2"))


def mean_rows(rows):
    keys = ["success_rate", "mean_steps", "mean_boundary_jerk"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = EnvConfig()
    obs, chunks, _ = make_dataset(500, seed=0, cfg=cfg, chunk_size=CHUNK)
    ref = train_bc(obs, chunks, epochs=120)
    baseline = rollout_stats(ref.decode)
    print("baseline:", baseline)

    rows = []
    for s in range(SEEDS):
        torch.manual_seed(100 + s)
        np.random.seed(100 + s)
        print(f"\n=== seed {s} (behavior={BEHAVIOR}, speed={SPEED}, iters={ITERS}, eps={EPISODES}) ===")
        actor, _ = run_rl(
            ref,
            behavior_weight=BEHAVIOR,
            iters=ITERS,
            episodes=EPISODES,
            speed_weight=SPEED,
            seed_offset=s * 100000,
        )
        stats = rollout_stats(actor.mean)
        rows.append(stats)
        print("seed result:", stats)

    result = {
        "config": {
            "behavior_weight": BEHAVIOR,
            "speed_weight": SPEED,
            "iters": ITERS,
            "episodes": EPISODES,
            "seeds": SEEDS,
        },
        "baseline": baseline,
        "per_seed": rows,
        "mean": mean_rows(rows),
    }
    print("\nFINAL:", result["mean"])
    try:
        (ROOT / "results/pointmass/prefix" / "final.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        print("wrote results/pointmass/prefix/final.json")
    except OSError as exc:
        print("could not write final.json:", exc)


if __name__ == "__main__":
    main()
