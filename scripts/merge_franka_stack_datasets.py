#!/usr/bin/env python3
"""Merge compatible LeRobot 0.7 Franka contact datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/franka_stack_contact_300")
    parser.add_argument(
        "--source-repo-id",
        default="local/franka_stack_wrist",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = [path.resolve() for path in args.sources]
    output = args.output.resolve()
    for source in sources:
        if not (source / "meta" / "info.json").exists():
            raise FileNotFoundError(f"Not a LeRobot dataset: {source}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    aggregate_datasets(
        repo_ids=[args.source_repo_id] * len(sources),
        roots=sources,
        aggr_repo_id=args.repo_id,
        aggr_root=output,
    )
    print(f"merged {len(sources)} datasets into {output}")


if __name__ == "__main__":
    main()
