from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Suffix-only clipped PPO on the Franka prefix-conditioned ACT."""


import copy
import json
import os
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
from src.prefix_rl import PrefixGaussianChunkActor, behavior_mse
from src.rl import Critic


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)

CHUNK = 8
DELAY = 3
SUFFIX = CHUNK - DELAY


def train_bc(obs, chunks, epochs=60, batch_size=128):
    model = PrefixACTVAE(obs_dim(), action_dim(), CHUNK, hidden_dim=128, num_layers=2, num_heads=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(0)
    ot = torch.from_numpy(obs).float()
    ct = torch.from_numpy(chunks).float()
    n = ot.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            o = ot[idx]
            c = ct[idx]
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
def rollout_stats(mean_fn, n_episodes=16, cfg=None):
    cfg = cfg or FrankaConfig()
    succ, steps, jerks = [], [], []
    for seed in range(n_episodes):
        env = FrankaPickEnv(cfg, seed=400 + seed)
        obs = env.reset()
        buf = np.zeros((0, action_dim()), dtype=np.float32)
        done = False
        n = 0
        jerk = 0.0
        while not done and n < cfg.max_steps:
            o = torch.from_numpy(obs).float().unsqueeze(0)
            if len(buf) == 0:
                full = mean_fn(o).detach()
                buf = full[0].cpu().numpy()
            elif len(buf) == DELAY:
                prefix = torch.from_numpy(buf).float().unsqueeze(0)
                full = mean_fn(o, prefix=prefix, prefix_len=DELAY).detach()
                jerk += float(np.linalg.norm(full[0, DELAY].cpu().numpy() - buf[-1]))
                buf = np.concatenate([buf, full[0, DELAY:].cpu().numpy()], axis=0)
            a = buf[0]
            buf = buf[1:]
            obs, _, done, _ = env.step(a)
            n += 1
        succ.append(int(env.success()))
        steps.append(n)
        jerks.append(jerk / max(1, n))
    return {
        "success_rate": float(np.mean(succ)),
        "mean_steps": float(np.mean(steps)),
        "mean_boundary_jerk": float(np.mean(jerks)),
    }


def collect_batch(actor, n_episodes, seed_offset, cfg):
    episodes = []
    for ep in range(n_episodes):
        env = FrankaPickEnv(cfg, seed=seed_offset + ep)
        obs = env.reset()
        leftover = None
        done = False
        steps = 0
        recs = {"obs": [], "act": [], "logp": [], "rew": [], "next": [], "done": [], "prefix": [], "d": []}
        while not done and steps < cfg.max_steps:
            o = torch.from_numpy(obs).float().unsqueeze(0)
            prefix, d = (None, 0) if leftover is None else (leftover, DELAY)
            act, logp = actor.sample_suffix(o, prefix, d, SUFFIX)
            reward = 0.0
            for k in range(SUFFIX):
                obs, r, done, _ = env.step(act[0, k].detach().cpu().numpy())
                reward += r
                steps += 1
                if done:
                    break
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


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = FrankaConfig()
    obs, chunks, _ = generate_franka_demos(n_episodes=120, chunk_size=CHUNK, seed=0, cfg=cfg)
    bc_path = ROOT / "results_franka_prefix" / "bc_ref.pt"
    if os.environ.get("ACT_RL_REUSE_BC") == "1" and bc_path.exists():
        ref = PrefixACTVAE(obs_dim(), action_dim(), CHUNK, hidden_dim=128, num_layers=2, num_heads=4)
        ref.load_state_dict(torch.load(bc_path, map_location="cpu"))
        ref.eval()
        print("loaded BC checkpoint:", bc_path)
    else:
        ref = train_bc(obs, chunks, epochs=60)
        torch.save(ref.state_dict(), bc_path)
        print("saved BC checkpoint:", bc_path)
    baseline = rollout_stats(ref.decode, cfg=cfg)
    print("baseline:", baseline)

    actor = PrefixGaussianChunkActor(copy.deepcopy(ref), init_std=0.01)
    critic = Critic(obs_dim(), hidden=128)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-6)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-4)
    ref_mean_fn = lambda o: ref.decode(o).detach()
    gamma = 0.995 ** SUFFIX
    lam = 0.95
    behavior_weight = 1.0
    warmup = int(os.environ.get("ACT_RL_CRITIC_WARMUP", "10"))
    iters = int(os.environ.get("ACT_RL_ITERS", "20"))

    for it in range(iters):
        eps = collect_batch(actor, 4, seed_offset=6000 + it * 4, cfg=cfg)
        obs_all, act_all, logp_all, adv_all, ret_all = [], [], [], [], []
        prefix_all, d_all = [], []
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
            prefix_all.extend(rec["prefix"])
            d_all.extend(rec["d"])
        obs_b = torch.cat(obs_all)
        act_b = torch.cat(act_all)
        old_logp = torch.cat(logp_all)
        adv = torch.cat(adv_all)
        ret = torch.cat(ret_all)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        pl = vl = bm = 0.0
        cnt = 0
        warmup_mode = it < warmup
        for i in range(obs_b.shape[0]):
            new_logp = actor.log_prob_suffix(
                obs_b[i : i + 1], act_b[i : i + 1], prefix_all[i], d_all[i]
            )
            ratio = torch.exp(new_logp - old_logp[i].detach())
            surr1 = ratio * adv[i]
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv[i]
            p = -torch.min(surr1, surr2)
            v_old = critic(obs_b[i : i + 1]).detach()
            v_new = critic(obs_b[i : i + 1])
            v_clipped = v_old + (v_new - v_old).clamp(-0.2, 0.2)
            v = ((v_new - ret[i].detach()) ** 2 + (v_clipped - ret[i].detach()) ** 2).mean() * 0.5
            b = behavior_mse(
                actor,
                obs_b[i : i + 1],
                ref_mean_fn(obs_b[i : i + 1]),
                prefix_all[i],
                d_all[i],
            )
            if warmup_mode:
                critic_opt.zero_grad()
                v.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
            else:
                loss = p + 0.5 * v + behavior_weight * b
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                opt.step()
            pl += float(p.item())
            vl += float(v.item())
            bm += float(b.item())
            cnt += 1
        if it % 5 == 0 or it == 19:
            print(f"it {it}: policy={pl/cnt:.4f} value={vl/cnt:.4f} behavior={bm/cnt:.4f}")

    rl = rollout_stats(actor.mean, cfg=cfg)
    print(json.dumps({"baseline": baseline, "act_rl_prefix": rl}, indent=2))
    try:
        (ROOT / "results_franka_prefix" / "rl.json").write_text(
            json.dumps({"baseline": baseline, "act_rl_prefix": rl}, indent=2, ensure_ascii=False)
        )
        print("wrote results_franka_prefix/rl.json")
    except OSError as exc:
        print("could not write rl.json:", exc)


if __name__ == "__main__":
    main()
