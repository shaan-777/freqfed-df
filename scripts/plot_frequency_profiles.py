#!/usr/bin/env python
"""Plot mean FFT-band profiles for real, GAN, and diffusion samples."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from freqfed_df.data import make_loader
from freqfed_df.frequency import fft_band_features
from freqfed_df.splits import read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/frequency_profiles.png"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_manifest(args.manifest)
    loader = make_loader(rows, args.image_size, args.batch_size, shuffle=False, num_workers=args.num_workers)
    values = defaultdict(list)

    with torch.no_grad():
        for batch in loader:
            features = fft_band_features(batch["image"])
            for family, feature in zip(batch["family"], features):
                values[family].append(feature[:3].numpy())

    labels = ["low", "mid", "high"]
    for family, family_values in sorted(values.items()):
        mean_values = torch.tensor(family_values).float().mean(dim=0).numpy()
        plt.plot(labels, mean_values, marker="o", label=family)

    plt.xlabel("Frequency band")
    plt.ylabel("Mean log magnitude")
    plt.title("Frequency profiles by generation family")
    plt.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

