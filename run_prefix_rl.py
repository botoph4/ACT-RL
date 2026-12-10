"""RL post-training on top of the validated BC prefix-conditioned rollout.

Uses the same geometry that reached 0.938 success in run_prefix_rollout.py:
chunk=8, exec horizon=5, delay=3, scheduled sampling 0.3.  The RL update is an
episode-level REINFORCE with a learned value baseline plus a behavior prior to
the frozen BC decoder, applied only to the generated suffix actions.
"""

from __future__ import annotations

import copy
import json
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
SUFFIX = CHUNK - DELAY  # 5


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


def collect_episode(actor: PrefixGaussianChunkActor, seed: int):
    """Run one async prefix episode and return (records, return, success)."""
    env = PointMassEnv(EnvConfig(), seed=seed)
    obs = env.reset()
    buf = np.zeros((0, action_dim()), dtype=np.float32)
    records = []
    total_reward = 0.0
    done = False
    steps = 0
    while not done and steps < 160:
        o = torch.from_numpy(obs).float().unsqueeze(0)
        if len(buf) == 0:
            prefix, d, exec_len = None, 0, CHUNK
        else:
            prefix = torch.from_numpy(buf).float().unsqueeze(0)
            d, exec_len = DELAY, SUFFIX
        act, logp = actor.sample_suffix(o, prefix, d, exec_len)
        records.append((o, prefix, d, act.detach(), logp.detach()))
        if prefix is None:
            buf = act[0].detach().cpu().numpy()
        else:
            buf = np.concatenate([buf, act[0].detach().cpu().numpy()], axis=0)
        # Execute the pending actions one step at a time until a new decision
        # boundary would be reached; for simplicity execute one step here and
        # let the loop decide the next action.
        a = buf[0]
        buf = buf[1:]
        obs, rew, done, _ = env.step(a)
        total_reward += rew
        steps += 1
    return records, total_reward, int(done and env.state.done and env.state.subtask_idx == len(env.targets) - 1)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = EnvConfig()
    obs, chunks, _ = make_dataset(500, seed=0, cfg=cfg, chunk_size=CHUNK)
    ref = train_bc(obs, chunks, epochs=120)
    baseline = rollout_stats(ref.decode)
    print("baseline:", baseline)

    actor = PrefixGaussianChunkActor(copy.deepcopy(ref), init_std=0.05)
    critic = Critic(obs_dim(), hidden=128)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    ref_mean_fn = lambda o: ref.decode(o).detach()

    history = {"reward": [], "success": [], "policy_loss": [], "value_loss": [], "behavior_mse": []}
    for it in range(80):
        returns, policy_loss, value_loss, behavior = [], [], [], []
        succ = 0
        for ep in range(8):
            records, R, ok = collect_episode(actor, seed=6000 + it * 8 + ep)
            succ += ok
            returns.append(R)
            for o, prefix, d, act, logp in records:
                new_logp = actor.log_prob_suffix(o, act, prefix, d)
                value = critic(o)
                adv = R - value.detach()
                policy_loss.append(-(new_logp * adv).mean())
                value_loss.append((value - torch.tensor(R, dtype=torch.float32)) ** 2)
                ref_mean = ref_mean_fn(o)
                behavior.append(behavior_mse(actor, o, ref_mean, prefix, d))
        if policy_loss:
            pl = torch.stack(policy_loss).mean()
            vl = torch.stack(value_loss).mean()
            bm = torch.stack(behavior).mean()
            loss = pl + 0.5 * vl + 1.0 * bm
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
            opt.step()
        else:
            pl = vl = bm = torch.tensor(0.0)
        history["reward"].append(float(np.mean(returns)))
        history["success"].append(succ / 8)
        history["policy_loss"].append(float(pl.item()))
        history["value_loss"].append(float(vl.item()))
        history["behavior_mse"].append(float(bm.item()))
        if it % 10 == 0 or it == 79:
            print(f"it {it}: reward={history['reward'][-1]:.3f} success={history['success'][-1]:.2f} policy={history['policy_loss'][-1]:.4f} value={history['value_loss'][-1]:.4f} behavior={history['behavior_mse'][-1]:.4f}")

    rl_stats = rollout_stats(actor.mean)
    result = {"baseline": baseline, "act_rl_prefix": rl_stats, "history": history}
    print(json.dumps({"baseline": baseline, "act_rl_prefix": rl_stats}, indent=2))
    try:
        (ROOT / "results_prefix" / "rl.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("wrote results_prefix/rl.json")
    except OSError as exc:
        print("could not write rl.json:", exc)


if __name__ == "__main__":
    main()
