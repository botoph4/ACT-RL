from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Export ACT-RL Franka checkpoints in LeRobot's loadable format.

Writes two checkpoints under ``results_franka_lerobot_rl/lerobot/``:

  act_baseline/     -- frozen BC ACTPolicy (reference weights)
  act_rl_clamped/   -- final RL actor with the ±max_deviation clamp around the
                      frozen reference (a ``franka_act`` plugin policy)

Each directory contains ``config.json``, ``model.safetensors``,
``policy_preprocessor.json`` and ``policy_postprocessor.json`` so it can be
passed to ``lerobot-eval --policy.path=...``.

Run with LeRobot 0.7's uv environment::

    uv run --project /path/to/lerobot-v0.7 --with mujoco \
        python export_franka_lerobot_checkpoint.py
"""


import dataclasses
import shutil
import sys
from pathlib import Path

import torch

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from src.lerobot_act import build_config


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_franka_lerobot_rl"
OUT = RESULTS / "lerobot"
CKPT = RESULTS / "checkpoint.pt"

# Make the plugin importable without installing it; lerobot-eval runs need
# `--with ./integrations/lerobot_policy_franka_act` (or an editable install).
sys.path.insert(0, str(ROOT / "integrations" / "lerobot_policy_franka_act"))
from lerobot_policy_franka_act import FrankaActConfig, FrankaActPolicy  # noqa: E402


def save_checkpoint(policy, config, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    policy.save_pretrained(out)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=config)
    preprocessor.save_pretrained(out)
    postprocessor.save_pretrained(out)
    print("wrote", out)


def main() -> None:
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)

    base_cfg = build_config("cpu")
    baseline = ACTPolicy(base_cfg)
    baseline.model.load_state_dict(ckpt["reference"])
    baseline.eval()
    save_checkpoint(baseline, base_cfg, OUT / "act_baseline")

    rl_cfg = FrankaActConfig(
        **{field.name: getattr(base_cfg, field.name) for field in dataclasses.fields(ACTConfig)}
    )
    rl_cfg.max_deviation = float(ckpt.get("max_deviation", 0.003))
    rl_policy = FrankaActPolicy(rl_cfg)
    actor_state = {
        key.removeprefix("model."): value
        for key, value in ckpt["actor"].items()
        if key.startswith("model.")
    }
    rl_policy.model.load_state_dict(actor_state)
    rl_policy.reference.load_state_dict(ckpt["reference"])
    rl_policy.eval()
    save_checkpoint(rl_policy, rl_cfg, OUT / "act_rl_clamped")

    (OUT / "README.md").write_text(
        "# LeRobot-format checkpoints\n\n"
        "`act_baseline` is the frozen BC policy. `act_rl_clamped` is the final\n"
        "RL actor with its mean clamped to the frozen BC mean by\n"
        f"±{rl_cfg.max_deviation} per action element; the reference weights are stored\n"
        "inside the checkpoint.\n\n"
        "Loading `act_rl_clamped` requires the `franka_act` plugin:\n\n"
        "```bash\n"
        "uv run --project /path/to/lerobot-v0.7 --with mujoco \\\n"
        "  --with ./integrations/lerobot_policy_franka_act lerobot-eval \\\n"
        "  --policy.path=results_franka_lerobot_rl/lerobot/act_rl_clamped \\\n"
        "  --env.type=envhub \\\n"
        "  --env.hub_path=integrations/franka_envhub \\\n"
        "  --env.use_native_batch=true --env.trust_remote_code=true \\\n"
        "  --eval.n_episodes=1 --eval.batch_size=1 --policy.device=cpu \\\n"
        "  --output_dir=results_franka_lerobot_rl/lerobot_eval_rl\n"
        "```\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
