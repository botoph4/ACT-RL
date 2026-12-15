#!/usr/bin/env python3
"""DAgger-style closed-loop BC for the three-block Franka stacking task.

The scripted demos are open-loop, so a vanilla ACT policy drifts once its own
actions leave the demonstrated states.  This script rolls out the current
policy, relabels every visited state with the action (and progress) of its
nearest scripted-demo state, merges those samples and retrains, which makes
the policy robust to its own closed-loop errors.

Run:
    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    /path/to/python scripts/run_franka_stack_dagger.py \
        --demos 20 --bc-epochs 100 --dagger-rounds 2 --collect-episodes 10
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.run_franka_stack import LATENT, evaluate, set_seed, train_act
from src.franka_stack_demos import generate_stack_demos
from src.franka_stack_env import FrankaStackEnv, StackConfig, obs_dim


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/franka/stack"
RESULTS.mkdir(parents=True, exist_ok=True)


def dagger_collect(act, demo_obs, demo_chunks, demo_prog, n_episodes, cfg, exec_steps=6, max_query=400):
    """Roll out the policy and relabel visited states with the nearest demo."""
    new_obs, new_chunks, new_prog = [], [], []
    with torch.no_grad():
        for i in range(n_episodes):
            env = FrankaStackEnv(cfg, seed=5000 + i)
            obs = env.reset()
            done = False
            steps = 0
            queries = 0
            while not done and steps < cfg.max_steps and queries < max_query:
                # Nearest scripted-demo state, in batches to bound memory.
                d = np.linalg.norm(demo_obs - obs, axis=1)
                j = int(np.argmin(d))
                new_obs.append(obs.copy())
                new_chunks.append(demo_chunks[j])
                new_prog.append(demo_prog[j])

                ot = torch.from_numpy(obs).float().unsqueeze(0)
                chunk = act.decode(ot, torch.zeros(1, LATENT))[0, :exec_steps].detach().cpu().numpy()
                for k in range(exec_steps):
                    if done or steps >= cfg.max_steps:
                        break
                    obs, _, done, _ = env.step(chunk[k])
                    steps += 1
                queries += 1
    return (
        np.stack(new_obs).astype(np.float32),
        np.stack(new_chunks).astype(np.float32),
        np.asarray(new_prog, dtype=np.float32),
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=int, default=20)
    p.add_argument("--bc-epochs", type=int, default=100)
    p.add_argument("--dagger-rounds", type=int, default=2)
    p.add_argument("--collect-episodes", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cpu"
    torch.set_num_threads(1)
    cfg = StackConfig()

    obs, chunks, prog = generate_stack_demos(args.demos, args.seed)
    act, phead, hist = train_act(obs, chunks, prog, device, args.bc_epochs)

    def mean_fn(o):
        return act.decode(o, torch.zeros(o.shape[0], LATENT, device=o.device))

    history = []
    for r in range(args.dagger_rounds):
        print(f"[dagger round {r + 1}] collecting {args.collect_episodes} rollout episodes...", flush=True)
        t0 = time.time()
        no, nc, np_ = dagger_collect(act, obs, chunks, prog, args.collect_episodes, cfg)
        print(f"  collected {no.shape[0]} samples in {time.time() - t0:.1f}s", flush=True)
        obs = np.concatenate([obs, no])
        chunks = np.concatenate([chunks, nc])
        prog = np.concatenate([prog, np_])
        print(f"[dagger round {r + 1}] retraining on {obs.shape[0]} samples...", flush=True)
        act, phead, hist = train_act(obs, chunks, prog, device, args.bc_epochs)
        res = evaluate(mean_fn, device, args.eval_episodes, cfg)
        history.append({"round": r + 1, "samples": int(obs.shape[0]), "eval": res})
        print(f"  round {r + 1} eval: {res}", flush=True)

    final = evaluate(mean_fn, device, args.eval_episodes, cfg)
    (RESULTS / "dagger_metrics.json").write_text(
        json.dumps({"history": history, "final": final, "demos": args.demos}, indent=2)
    )
    print("final:", final)
    print(f"metrics written to {RESULTS / 'dagger_metrics.json'}")


if __name__ == "__main__":
    main()
