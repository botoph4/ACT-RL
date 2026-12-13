from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Minimal end-to-end check of prefix-conditioned ACT (方案二).

Trains two ACT decoders on the same synthetic point-mass demonstrations:

* ``plain``: always conditioned on an empty prefix (ordinary chunk regression);
* ``prefix``: trained with a randomly sampled committed-prefix length.

Both are then asked to generate a suffix given the same true prefix.  The
prefix-trained model should show a smaller suffix error, especially at the
first generated step right after the prefix (the chunk-boundary action).
"""


import json
from pathlib import Path

import torch

from src.act_prefix import PrefixACTVAE, prefix_loss, sample_delays
from src.env import EnvConfig, action_dim, make_dataset, obs_dim


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/pointmass/prefix"
torch.set_num_threads(1)

CHUNK = 8
D_MAX = 4
SEED = 0


def train_model(
    model: PrefixACTVAE,
    obs: torch.Tensor,
    chunks: torch.Tensor,
    use_prefix: bool,
    epochs: int = 40,
    batch_size: int = 128,
) -> list[float]:
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(SEED)
    n = obs.shape[0]
    hist: list[float] = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        acc, count = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            o = obs[idx]
            c = chunks[idx]
            if use_prefix:
                d = sample_delays(o.shape[0], D_MAX, gen)
            else:
                d = torch.zeros(o.shape[0], dtype=torch.long)
            pred, mask = model(o, c, d)
            loss = prefix_loss(pred, c, mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            acc += float(loss.item()) * len(idx)
            count += len(idx)
        hist.append(acc / count)
    return hist


@torch.no_grad()
def suffix_metrics(
    model: PrefixACTVAE,
    obs: torch.Tensor,
    chunks: torch.Tensor,
    d: int,
) -> dict[str, float]:
    model.eval()
    prefix = chunks[:, :d]
    pred = model.decode(obs, prefix=prefix, prefix_len=d)
    suffix_pred = pred[:, d:]
    suffix_true = chunks[:, d:]
    mse = float((suffix_pred - suffix_true).pow(2).mean().item())
    first_err = float((pred[:, d] - chunks[:, d]).norm(dim=-1).mean().item())
    return {"suffix_mse": mse, "first_step_l2": first_err}


def main():
    cfg = EnvConfig()
    obs, chunks, progress = make_dataset(500, seed=SEED, cfg=cfg)
    n = obs.shape[0]
    split = int(n * 0.9)
    obs_tr, obs_val = torch.from_numpy(obs[:split]).float(), torch.from_numpy(obs[split:]).float()
    chunks_tr = torch.from_numpy(chunks[:split]).float()
    chunks_val = torch.from_numpy(chunks[split:]).float()

    print("training plain chunk-regression ACT...")
    plain = PrefixACTVAE(obs_dim(), action_dim(), CHUNK, hidden_dim=128, num_layers=2, num_heads=4)
    plain_hist = train_model(plain, obs_tr, chunks_tr, use_prefix=False, epochs=40)

    print("training prefix-conditioned ACT...")
    pref = PrefixACTVAE(obs_dim(), action_dim(), CHUNK, hidden_dim=128, num_layers=2, num_heads=4)
    pref_hist = train_model(pref, obs_tr, chunks_tr, use_prefix=True, epochs=40)

    result = {
        "prefix_len": D_MAX,
        "plain": suffix_metrics(plain, obs_val, chunks_val, D_MAX),
        "prefix_conditioned": suffix_metrics(pref, obs_val, chunks_val, D_MAX),
        "plain_final_loss": plain_hist[-1],
        "prefix_final_loss": pref_hist[-1],
    }
    print(json.dumps(result, indent=2))
    try:
        (RESULTS / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("wrote", RESULTS / "metrics.json")
    except OSError as exc:
        print("could not write metrics.json:", exc)


if __name__ == "__main__":
    main()
