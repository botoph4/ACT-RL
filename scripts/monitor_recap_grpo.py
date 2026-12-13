import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

"""Tail a RECAP+GRPO training log and stream it to TensorBoard.

The running trainer writes lines such as::

    iteration 495: reward=-0.2144 value=1.1123 recap=0.0000 grpo=-0.0016 (381.2s)

This script follows the log, parses every numeric ``key=value`` pair, and writes
TensorBoard scalars (reward, value loss, RECAP/GRPO losses, elapsed time, ETA).
It works on a training process that is already running; no restart is needed.

    # terminal 1: bridge the existing log
    uv run --project /path/to/lerobot-v0.7 --with tensorboard \
        python monitor_recap_grpo.py \
        --log results/franka/recap_grpo/train_5000.log \
        --logdir results/franka/recap_grpo/tensorboard \
        --total 5000

    # terminal 2: web UI
    uv run --project /path/to/lerobot-v0.7 --with tensorboard \
        tensorboard --logdir results/franka/recap_grpo/tensorboard --port 6006

Open http://localhost:6006.

For future runs the trainer itself can write events directly:
``python run_franka_recap_grpo.py --tensorboard-dir results/franka/recap_grpo/tensorboard``.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


ITER_RE = re.compile(r"iteration\s+(\d+):(.*?)\(([\d.]+)s\)")
KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(-?[\d.]+(?:[eE][-+]?\d+)?)")
ALIASES = {
    "reward": "mean_reward",
    "value": "value_loss",
    "recap": "recap_action_loss",
    "grpo": "grpo_policy_loss",
}


def format_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes:.0f}m{seconds:02.0f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:.0f}h{minutes:02.0f}m"


def process_line(
    line: str,
    writer: SummaryWriter,
    *,
    total: int,
    quiet: bool,
) -> bool:
    """Log one complete log line.  Returns True when the trainer finished."""
    match = ITER_RE.search(line)
    if match is None:
        if "wrote" in line and "metrics.json" in line:
            return True
        return False

    iteration = int(match.group(1))
    payload = match.group(2)
    elapsed = float(match.group(3))
    values = {key: float(value) for key, value in KV_RE.findall(payload)}

    for key, value in values.items():
        tag = ALIASES.get(key, key)
        writer.add_scalar(f"train/{tag}", value, iteration)
    writer.add_scalar("progress/iteration", iteration, iteration)
    writer.add_scalar("time/elapsed_s", elapsed, iteration)
    if total > 0 and iteration >= 0:
        eta = elapsed / (iteration + 1) * max(0, total - iteration - 1)
        writer.add_scalar("time/eta_s", eta, iteration)
    writer.flush()

    if not quiet:
        reward = values.get("reward")
        value = values.get("value")
        eta = (
            elapsed / (iteration + 1) * max(0, total - iteration - 1)
            if total > 0
            else float("nan")
        )
        parts = [f"iteration {iteration}/{total if total > 0 else '?'}"]
        if reward is not None:
            parts.append(f"reward={reward:.4f}")
        if value is not None:
            parts.append(f"value={value:.4f}")
        parts.append(f"elapsed={format_duration(elapsed)}")
        if total > 0:
            parts.append(f"eta={format_duration(eta)}")
        print(" | ".join(parts), flush=True)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--total", type=int, default=0, help="total iterations for ETA")
    parser.add_argument("--poll", type=float, default=1.0, help="seconds between tail reads")
    parser.add_argument("--once", action="store_true", help="process current log and exit")
    parser.add_argument("--from-end", action="store_true", help="skip existing lines and tail only new ones")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    args.logdir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.logdir))
    print(f"TensorBoard logdir: {args.logdir}", flush=True)
    print(f"following log: {args.log}", flush=True)

    while not args.log.exists():
        print(f"waiting for {args.log} ...", flush=True)
        time.sleep(args.poll)

    with args.log.open("r", encoding="utf-8", errors="replace") as handle:
        if args.from_end:
            handle.seek(0, 2)
        pending = ""
        while True:
            line = handle.readline()
            if not line:
                if args.once:
                    break
                time.sleep(args.poll)
                continue
            if not line.endswith("\n"):
                pending += line
                if args.once:
                    break
                time.sleep(args.poll)
                continue
            line = pending + line
            pending = ""
            if process_line(line, writer, total=args.total, quiet=args.quiet):
                print("trainer finished (saw metrics.json write); closing bridge", flush=True)
                break

    writer.flush()
    writer.close()
    print("bridge stopped", flush=True)


if __name__ == "__main__":
    main()
