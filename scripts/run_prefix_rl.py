from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Prefix-conditioned ACT with suffix-only clipped PPO + GAE.

Training and deployment share the same RTC geometry:
chunk=8, delay=3, executed suffix=5.  Each decision samples the suffix
[d, d+5) conditioned on a committed prefix [0, d); the last 3 executed suffix
actions become the prefix of the next decision.
"""


import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.act_prefix import PrefixACTVAE, prefix_loss, sample_delays
from src.env import EnvConfig, PointMassEnv, action_dim, make_dataset, obs_dim
from src.prefix_rl import PrefixGaussianChunkActor, behavior_mse
from src.rl import Critic


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)

CHUNK = 8
DELAY = 3
SUFFIX = CHUNK - DELAY  # 5 executed steps per decision


def train_bc(obs, chunks, epochs=120, batch_size=128):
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
def rollout_stats(mean_fn, n_episodes=32):
    succ, steps, jerks = [], [], []
    for seed in range(n_episodes):
        env = PointMassEnv(EnvConfig(), seed=1000 + seed)
        obs = env.reset()
        buf = np.zeros((0, action_dim()), dtype=np.float32)
        done = False
        n = 0
        jerk = 0.0
        while not done and n < 160:
            o = torch.from_numpy(obs).float().unsqueeze(0)
            if len(buf) == 0:
                full = mean_fn(o).detach()
                buf = full[0].cpu().numpy()
            elif len(buf) == DELAY:
                prefix = torch.from_numpy(buf).float().unsqueeze(0)
                full = mean_fn(o, prefix=prefix, prefix_len=DELAY).detach()
                jerk += float(np.linalg.norm(full[0, 0].cpu().numpy() - buf[-1]))
                buf = np.concatenate([buf, full[0, DELAY:].cpu().numpy()], axis=0)
            a = buf[0]
            buf = buf[1:]
            obs, _, done, _ = env.step(a)
            n += 1
        succ.append(int(env.state.done and env.state.subtask_idx == len(env.targets) - 1))
        steps.append(n)
        jerks.append(jerk / max(1, n))
    return {
        "success_rate": float(np.mean(succ)),
        "mean_steps": float(np.mean(steps)),
        "mean_boundary_jerk": float(np.mean(jerks)),
    }


def collect_batch(
    actor: PrefixGaussianChunkActor,
    n_episodes: int,
    seed_offset: int,
    speed_weight: float = 0.0,
):
    """Collect decision-level rollouts grouped by episode."""
    episodes = []
    for ep in range(n_episodes):
        env = PointMassEnv(EnvConfig(), seed=seed_offset + ep)
        obs = env.reset()
        leftover = None
        done = False
        steps = 0
        recs = {"obs": [], "act": [], "logp": [], "rew": [], "next": [], "done": [], "prefix": [], "d": []}
        while not done and steps < 160:
            o = torch.from_numpy(obs).float().unsqueeze(0)
            if leftover is None:
                prefix, d = None, 0
            else:
                prefix, d = leftover, DELAY
            act, logp = actor.sample_suffix(o, prefix, d, SUFFIX)
            reward = 0.0
            executed = 0
            for k in range(SUFFIX):
                obs, r, done, _ = env.step(act[0, k].detach().cpu().numpy())
                reward += r
                steps += 1
                executed += 1
                if done:
                    break
            reward -= speed_weight * executed
            leftover = act[:, -DELAY:].detach()
            recs["obs"].append(o)
            recs["act"].append(act.detach())
            recs["logp"].append(logp.detach())
            recs["rew"].append(torch.tensor([reward], dtype=torch.float32))
            recs["next"].append(torch.from_numpy(obs).float().unsqueeze(0))
            recs["done"].append(torch.tensor([float(done)], dtype=torch.bool))
            recs["prefix"].append(prefix)
            recs["d"].append(d)
        episodes.append(recs)
    return episodes


def run_rl(
    ref: PrefixACTVAE,
    behavior_weight: float,
    iters: int = 80,
    episodes: int = 8,
    speed_weight: float = 0.0,
    seed_offset: int = 0,
    lr: float = 1e-4,
    clip_eps: float = 0.2,
):
    actor = PrefixGaussianChunkActor(copy.deepcopy(ref), init_std=0.05)
    critic = Critic(obs_dim(), hidden=128)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr)
    ref_mean_fn = lambda o: ref.decode(o).detach()
    gamma = 0.995 ** SUFFIX
    lam = 0.95

    history = {"reward": [], "policy_loss": [], "value_loss": [], "behavior_mse": []}
    for it in range(iters):
        eps = collect_batch(
            actor,
            episodes,
            seed_offset=seed_offset + it * episodes,
            speed_weight=speed_weight,
        )
        obs_all, act_all, logp_all, adv_all, ret_all = [], [], [], [], []
        behavior_all, prefix_all, d_all = [], [], []
        for rec in eps:
            n = len(rec["obs"])
            o = torch.cat(rec["obs"])
            next_o = torch.cat(rec["next"])
            rew = torch.cat(rec["rew"])
            done = torch.cat(rec["done"]).float()
            with torch.no_grad():
                v = critic(o)
                v_next = critic(next_o)
            adv = torch.zeros(n)
            gae = 0.0
            for t in reversed(range(n)):
                delta = rew[t] + gamma * v_next[t] * (1 - done[t]) - v[t]
                gae = delta + gamma * lam * (1 - done[t]) * gae
                adv[t] = gae
            ret = adv + v
            obs_all.append(o)
            act_all.append(torch.cat(rec["act"]))
            logp_all.append(torch.cat(rec["logp"]))
            adv_all.append(adv)
            ret_all.append(ret)
            behavior_all.append(
                behavior_mse(
                    actor,
                    o,
                    ref_mean_fn(o),
                    rec["prefix"][0],
                    rec["d"][0],
                )
            )
            prefix_all.extend(rec["prefix"])
            d_all.extend(rec["d"])

        obs = torch.cat(obs_all)
        act = torch.cat(act_all)
        old_logp = torch.cat(logp_all)
        adv = torch.cat(adv_all)
        ret = torch.cat(ret_all)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO epochs over the flattened batch (loop per sample for prefix).
        policy_loss = value_loss = bm = 0.0
        cnt = 0
        for i in range(obs.shape[0]):
            new_logp = actor.log_prob_suffix(obs[i : i + 1], act[i : i + 1], prefix_all[i], d_all[i])
            ratio = torch.exp(new_logp - old_logp[i].detach())
            surr1 = ratio * adv[i]
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv[i]
            pl = -torch.min(surr1, surr2)
            vl = (critic(obs[i : i + 1]) - ret[i].detach()) ** 2
            behavior = behavior_mse(
                actor,
                obs[i : i + 1],
                ref_mean_fn(obs[i : i + 1]),
                prefix_all[i],
                d_all[i],
            )
            loss = pl + 0.5 * vl + behavior_weight * behavior
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
            opt.step()
            policy_loss += float(pl.item())
            value_loss += float(vl.item())
            bm += float(behavior.item())
            cnt += 1
        if cnt:
            policy_loss /= cnt
            value_loss /= cnt
            bm /= cnt
        history["reward"].append(float(ret.mean().item()))
        history["policy_loss"].append(policy_loss)
        history["value_loss"].append(value_loss)
        history["behavior_mse"].append(bm)
        if it % 10 == 0 or it == iters - 1:
            print(f"it {it}: reward={history['reward'][-1]:.3f} policy={policy_loss:.4f} value={value_loss:.4f} behavior={bm:.4f}")
    return actor, history


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = EnvConfig()
    obs, chunks, _ = make_dataset(500, seed=0, cfg=cfg, chunk_size=CHUNK)
    ref = train_bc(obs, chunks, epochs=120)
    baseline = rollout_stats(ref.decode)
    print("baseline:", baseline)

    weight = float(os.environ.get("ACT_RL_BEHAVIOR", "0.10"))
    speed = float(os.environ.get("ACT_RL_SPEED", "0.0"))
    iters = int(os.environ.get("ACT_RL_ITERS", "40"))
    episodes = int(os.environ.get("ACT_RL_EPISODES", "8"))
    actor, history = run_rl(ref, weight, iters=iters, episodes=episodes, speed_weight=speed)
    rl_stats = rollout_stats(actor.mean)
    result = {"baseline": baseline, "act_rl_prefix": rl_stats, "behavior_weight": weight}
    print(json.dumps({"baseline": baseline, "act_rl_prefix": rl_stats}, indent=2))
    try:
        (ROOT / "results/pointmass/prefix" / "ppo.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("wrote results/pointmass/prefix/ppo.json")
    except OSError as exc:
        print("could not write ppo.json:", exc)


if __name__ == "__main__":
    main()
