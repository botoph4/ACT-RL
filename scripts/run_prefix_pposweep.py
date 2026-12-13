from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""PPO speed-weight sweep with multiple seeds at behavior=0.10."""


import json
from pathlib import Path

import numpy as np
import torch

from run_prefix_rl import CHUNK, rollout_stats, run_rl, train_bc
from src.env import EnvConfig, make_dataset


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)

SPEEDS = [0.005, 0.008]
SEEDS = 2
ITERS = 25
EPISODES = 6
BEHAVIOR = 0.10


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = EnvConfig()
    obs, chunks, _ = make_dataset(500, seed=0, cfg=cfg, chunk_size=CHUNK)
    ref = train_bc(obs, chunks, epochs=120)
    baseline = rollout_stats(ref.decode)
    print("baseline:", baseline)

    rows = []
    for sw in SPEEDS:
        per_seed = []
        for s in range(SEEDS):
            torch.manual_seed(100 + s)
            np.random.seed(100 + s)
            print(f"\n=== speed={sw}, seed={s} ===")
            actor, _ = run_rl(
                ref,
                behavior_weight=BEHAVIOR,
                iters=ITERS,
                episodes=EPISODES,
                speed_weight=sw,
                seed_offset=s * 100000,
            )
            stats = rollout_stats(actor.mean)
            per_seed.append(stats)
            print("seed result:", stats)
        mean = {
            k: float(np.mean([r[k] for r in per_seed]))
            for k in ["success_rate", "mean_steps", "mean_boundary_jerk"]
        }
        rows.append({"speed_weight": sw, "per_seed": per_seed, "mean": mean})
        print("mean:", mean)

    result = {
        "behavior_weight": BEHAVIOR,
        "iters": ITERS,
        "episodes": EPISODES,
        "seeds": SEEDS,
        "baseline": baseline,
        "sweep": rows,
    }
    print("\n", json.dumps(result, indent=2))
    try:
        (ROOT / "results/pointmass/prefix" / "ppo_speed_sweep.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        print("wrote results/pointmass/prefix/ppo_speed_sweep.json")
    except OSError as exc:
        print("could not write ppo_speed_sweep.json:", exc)


if __name__ == "__main__":
    main()
