from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Franka MuJoCo pick experiment using LeRobot 0.7's ACTPolicy.

Run with LeRobot 0.7's uv environment and mujoco injected:

    uv run --project /path/to/lerobot-v0.7 --with mujoco \
        python run_franka_lerobot.py

This trains LeRobot's built-in ACT policy on our Franka approach-grasp-lift
demonstrations and evaluates success on the MuJoCo environment.
"""


import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy

from src.franka_pick_env import FrankaConfig, FrankaPickEnv, generate_franka_demos
from src.lerobot_act import CHUNK, EXEC, build_config, make_batch, train_bc


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_franka_lerobot"
RESULTS.mkdir(exist_ok=True)
torch.set_num_threads(1)


def evaluate_policy(policy: ACTPolicy, device: str, n_episodes: int = 16, cfg: FrankaConfig | None = None):
    cfg = cfg or FrankaConfig()
    successes = 0
    durations = []
    for i in range(n_episodes):
        env = FrankaPickEnv(cfg, seed=1000 + i)
        obs = env.reset()
        policy.reset()
        done = False
        steps = 0
        while not done and steps < cfg.max_steps:
            batch = make_batch(torch.from_numpy(obs).float().unsqueeze(0), device=device)
            action = policy.select_action(batch)
            action = action.squeeze(0).cpu().numpy()
            obs, _, done, info = env.step(action)
            steps += 1
        successes += int(env.success())
        durations.append(steps)
    return {
        "success_rate": successes / n_episodes,
        "mean_steps": sum(durations) / len(durations),
    }


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_seed(0)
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
    hist = train_bc(
        policy,
        obs,
        actions,
        device=device,
        epochs=100,
        batch_size=128,
        learning_rate=config.optimizer_lr,
    )

    print("evaluating...")
    metrics = evaluate_policy(policy, device, n_episodes=32, cfg=cfg)
    metrics["final_l1_loss"] = hist["l1"][-1]
    metrics["final_kl_loss"] = hist["kl"][-1]
    print(metrics)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("wrote", RESULTS / "metrics.json")


if __name__ == "__main__":
    main()
