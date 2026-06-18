# FreqFed-DF: Frequency-Aware Federated Detection of Diffusion-Era Deepfakes

This repository contains a Colab-feasible research scaffold for **Federated Detection of Diffusion-Era Deepfakes**. The central hypothesis is that federated deepfake detection should treat generation-family heterogeneity as a first-class non-IID setting: GAN-era and diffusion-era fakes can push frequency-domain detector updates in different directions, so vanilla FedAvg may wash out useful artifact signals.

## What Is Included

- A student-conference paper draft in `paper/main.tex`.
- BibTeX entries for the core related work in `paper/references.bib`.
- A lightweight PyTorch experiment package in `src/freqfed_df`.
- Manifest and split tooling for DF40-light or fallback datasets.
- A sequential federated simulator with FedAvg and frequency-aware aggregation.
- Minimal tests for split and aggregation behavior.

## Proposed Method

The detector has three parts:

1. A shared spatial CNN branch for general face-forgery evidence.
2. A GAN-frequency expert for high-frequency surplus-style artifacts.
3. A diffusion-frequency expert for high-frequency deficit/reconstruction-style artifacts.

The federated strategy keeps the spatial branch globally averaged across all clients, while routing frequency-expert aggregation by client generation family. GAN-heavy clients update the GAN expert, diffusion-heavy clients update the diffusion expert, and mixed clients contribute to both.

## Repository Layout

```text
paper/                  LaTeX paper draft and references
src/freqfed_df/          Experiment package
scripts/                 CLI entry points
configs/                 Example experiment configuration
tests/                   Lightweight unit tests
data/                    Placeholder for local manifests and datasets
```

## Quick Start

Create a Python environment, then install the project requirements:

```bash
pip install -r requirements.txt
```

Build a manifest from a dataset arranged like this:

```text
data/raw/
  real/
    original/
      *.jpg
  gan/
    FaceSwap/
      *.jpg
  diffusion/
    DiffusionFace/
      *.jpg
```

Then run:

```bash
python scripts/build_manifest.py \
  --root data/raw \
  --output data/manifest.csv \
  --strategy family_skew \
  --mixed-fraction 0.2 \
  --seed 7
```

Run a small federated experiment:

```bash
python scripts/run_experiment.py \
  --manifest data/manifest.csv \
  --rounds 5 \
  --local-epochs 1 \
  --aggregation freqaware \
  --backbone simple
```

Use `--backbone mobilenet_v3_small` for the intended Colab configuration. The `simple` backbone is for fast smoke tests.

## Dataset Recommendation

Primary setup:

- DF40-light subset with 2 GAN-era methods, 2 diffusion-era methods, and matched real images.
- 1,000-2,000 images per fake family plus equivalent real samples.

Fallback setup:

- GAN-era: FaceForensics++, Celeb-DF, or DFDC-style subsets.
- Diffusion-era: DiffusionFace, DIRE benchmark images, or a controlled self-generated diffusion subset.

## Main Experimental Comparisons

- Centralized training on pooled data.
- Local-only client training.
- Vanilla FedAvg under IID and family-skewed clients.
- Frequency-aware aggregation under the same family-skewed clients.
- CNN-only versus CNN plus frequency experts.

Report accuracy, F1, AUC, GAN-subset AUC/F1, diffusion-subset AUC/F1, communication rounds, and model-update size.

## Paper Workflow

1. Fill dataset details in `paper/main.tex` after the actual DF40-light subset is selected.
2. Run baselines and proposed method with `scripts/run_experiment.py`.
3. Replace the placeholder result table in the paper with measured values.
4. Add frequency-profile plots from `scripts/plot_frequency_profiles.py`.
# freqfed-df
