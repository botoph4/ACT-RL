#!/usr/bin/env python3
"""Resize an ACT stack checkpoint to a different action chunk length."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    parser.add_argument("--exec-horizon", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    checkpoint = torch.load(args.input_checkpoint, map_location="cpu")
    config = dict(checkpoint.get("config", {}))
    old_chunk = int(config.get("chunk_size", 8))
    new_chunk = int(args.chunk_size)
    new_exec = (
        int(args.exec_horizon)
        if args.exec_horizon is not None
        else min(int(config.get("exec_horizon", 6)), new_chunk)
    )
    if new_exec < 1 or new_exec > new_chunk:
        raise ValueError(
            f"exec horizon must be in [1, {new_chunk}], got {new_exec}"
        )
    state = dict(checkpoint["policy"])

    decoder_key = "model.decoder_pos_embed.weight"
    decoder = state[decoder_key]
    new_decoder = decoder.new_zeros((new_chunk, decoder.shape[1]))
    copied_decoder = min(old_chunk, new_chunk)
    new_decoder[:copied_decoder] = decoder[:copied_decoder]
    state[decoder_key] = new_decoder

    vae_key = "model.vae_encoder_pos_enc"
    vae = state[vae_key]
    expected_old = old_chunk + 2
    expected_new = new_chunk + 2
    if vae.shape[1] != expected_old:
        raise ValueError(
            f"Unexpected VAE position shape {tuple(vae.shape)} for "
            f"chunk_size={old_chunk}"
        )
    new_vae = vae.new_zeros((vae.shape[0], expected_new, vae.shape[2]))
    action_positions = min(old_chunk, new_chunk)
    new_vae[:, : action_positions + 1] = vae[:, : action_positions + 1]
    new_vae[:, -1] = vae[:, -1]
    state[vae_key] = new_vae

    checkpoint["policy"] = state
    config["chunk_size"] = new_chunk
    config["exec_horizon"] = new_exec
    checkpoint["config"] = config
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output_checkpoint)
    print(
        f"resized checkpoint chunk {old_chunk}->{new_chunk}, "
        f"exec_horizon={new_exec}; wrote {args.output_checkpoint}"
    )


if __name__ == "__main__":
    main()
