import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Verify prefix injection in the LeRobot-backed chunk actor."""

import torch

from lerobot.policies.act.modeling_act import ACTPolicy

from src.lerobot_act import ACTION_DIM, CHUNK, OBS_DIM, LeRobotChunkActor, build_config


def main():
    device = "cpu"
    policy = ACTPolicy(build_config(device)).to(device)
    actor = LeRobotChunkActor(policy, device=device, init_std=0.05)

    b, d = 4, 3
    obs = torch.randn(b, OBS_DIM)
    prefix = torch.randn(b, d, ACTION_DIM)

    no_prefix = actor.mean(obs)
    with_prefix = actor.mean(obs, prefix=prefix, prefix_len=d)
    assert no_prefix.shape == (b, CHUNK, ACTION_DIM)
    assert with_prefix.shape == (b, CHUNK, ACTION_DIM)
    assert (with_prefix != no_prefix).any(), "prefix should change the prediction"

    sample, logp = actor.sample(obs, c=CHUNK, prefix=prefix, prefix_len=d)
    assert sample.shape == (b, CHUNK, ACTION_DIM)
    assert logp.shape == (b,)
    lp = actor.log_prob(obs, sample, prefix=prefix, prefix_len=d)
    assert lp.shape == (b,) and torch.isfinite(lp).all()

    print("prefix injection changes prediction: OK")
    print("sample/log_prob with prefix: OK")


if __name__ == "__main__":
    main()
