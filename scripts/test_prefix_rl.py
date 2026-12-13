import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Numerical smoke test for prefix-conditioned RL helpers."""

import torch

from src.act_prefix import PrefixACTVAE
from src.prefix_rl import PrefixGaussianChunkActor, behavior_mse, suffix_ppo_loss


def main():
    torch.manual_seed(0)
    decoder = PrefixACTVAE(obs_dim=7, action_dim=2, chunk_size=8, hidden_dim=32, num_layers=1, num_heads=4)
    actor = PrefixGaussianChunkActor(decoder, init_std=0.05)

    B, K, A, D = 4, 8, 2, 3
    obs = torch.randn(B, 7)
    prefix = torch.randn(B, D, A)
    actions = torch.randn(B, K, A)
    old_logp = torch.randn(B)
    advantage = torch.randn(B)

    # Suffix-only log-prob: the prefix positions must be masked out of the sum.
    logp_a, mask = actor.log_prob(obs, actions, prefix=prefix, prefix_len=D)
    assert mask.shape == (B, K)
    assert (mask[:, :D] == 0).all() and (mask[:, D:] == 1).all()

    # All-prefix means there is no suffix to optimize: the loss must be zero.
    all_logp, all_mask = actor.log_prob(obs, actions, prefix=prefix, prefix_len=K)
    assert (all_mask == 0).all()
    loss_all, _ = suffix_ppo_loss(
        actor, obs, actions, old_logp, advantage, prefix=prefix, prefix_len=K
    )
    assert abs(float(loss_all.item())) < 1e-6, "all-prefix PPO loss should be zero"

    loss, loss_mask = suffix_ppo_loss(
        actor, obs, actions, old_logp, advantage, prefix=prefix, prefix_len=D
    )
    assert torch.isfinite(loss), "suffix PPO loss is not finite"
    assert loss_mask.shape == (B, K)

    ref_mean = torch.randn(B, K, A)
    mse = behavior_mse(actor, obs, ref_mean, prefix=prefix, prefix_len=D)
    assert torch.isfinite(mse), "behavior MSE is not finite"

    print("suffix log_prob excludes prefix positions: OK")
    print("all-prefix PPO loss is zero: OK")
    print("suffix mask shape:", tuple(mask.shape))
    print("ppo loss:", float(loss.item()))
    print("behavior mse:", float(mse.item()))


if __name__ == "__main__":
    main()
