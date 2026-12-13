from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Load a results/pointmass/recap_grpo checkpoint and evaluate the deployment variants."""


import json
from pathlib import Path

import torch

import run_experiment
from run_experiment import CFG, EXEC, evaluate
from src.act_model import ACTVAE, ProgressHead
from src.env import action_dim, obs_dim
from src.recap_grpo import AdvantageConditionedChunkActor


ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "results/pointmass/recap_grpo" / "checkpoint.pt"


def main():
    run_experiment.DEVICE = torch.device("cpu")
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    act = ACTVAE(obs_dim(), action_dim(), 8, hidden_dim=128, latent_dim=8, num_layers=2, num_heads=4)
    act.load_state_dict(ckpt["act"])
    act.eval()
    for p in act.parameters():
        p.requires_grad_(False)

    progress_head = ProgressHead(obs_dim(), hidden_dim=128)
    progress_head.load_state_dict(ckpt["progress_head"])
    progress_head.eval()

    def reference_mean(obs):
        with torch.no_grad():
            z = torch.zeros(obs.shape[0], 8, device=obs.device)
            return act.decode(obs, z)

    actor = AdvantageConditionedChunkActor(
        act,
        init_std=0.05,
        ref_mean_fn=reference_mean,
        max_deviation=None,
    )
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    baseline = evaluate(act, progress_head, n_envs=cfg["eval_envs"], max_steps=cfg["max_steps"])

    from run_recap_grpo import evaluate_conditioned

    positive = actor.positive_advantage_class
    neutral = actor.neutral_advantage_class

    unclamped_positive = evaluate_conditioned(
        actor,
        progress_head,
        advantage_class=positive,
        n_envs=cfg["eval_envs"],
        max_steps=cfg["max_steps"],
    )
    clamped_positive = evaluate_conditioned(
        actor,
        progress_head,
        advantage_class=positive,
        n_envs=cfg["eval_envs"],
        max_steps=cfg["max_steps"],
        reference_mean_fn=reference_mean,
        max_deviation_to_reference=cfg["deploy_max_deviation"],
    )
    clamped_neutral = evaluate_conditioned(
        actor,
        progress_head,
        advantage_class=neutral,
        n_envs=cfg["eval_envs"],
        max_steps=cfg["max_steps"],
        reference_mean_fn=reference_mean,
        max_deviation_to_reference=cfg["deploy_max_deviation"],
    )

    result = {
        "baseline_act": baseline,
        "recap_grpo_positive_unclamped": unclamped_positive,
        "recap_grpo_positive_clamped": clamped_positive,
        "recap_grpo_neutral_clamped": clamped_neutral,
        "deploy_max_deviation": cfg["deploy_max_deviation"],
    }
    print(json.dumps(result, indent=2))
    out = ROOT / "results/pointmass/recap_grpo" / "eval_loaded_checkpoint.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
