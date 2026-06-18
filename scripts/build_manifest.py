#!/usr/bin/env python
"""Build a manifest CSV from root/family/method/image folders."""

from __future__ import annotations

import argparse
from pathlib import Path

from freqfed_df.splits import assign_clients, assign_splits, discover_images, write_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strategy", choices=["family_skew", "iid", "method_skew"], default="family_skew")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--mixed-fraction", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = discover_images(args.root)
    rows = assign_splits(rows, seed=args.seed, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    rows = assign_clients(rows, strategy=args.strategy, seed=args.seed, mixed_fraction=args.mixed_fraction)
    write_manifest(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
