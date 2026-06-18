"""Frequency-domain feature extraction."""

from __future__ import annotations

import torch


def fft_band_features(images: torch.Tensor) -> torch.Tensor:
    """Return compact FFT band statistics for BCHW images in [0, 1] or normalized space.

    Features are:
    low mean, mid mean, high mean, low std, mid std, high std,
    high-minus-mid, high-minus-low.
    """
    if images.ndim != 4:
        raise ValueError("Expected images with shape [batch, channels, height, width].")

    gray = images.mean(dim=1)
    spectrum = torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho"), dim=(-2, -1))
    mag = torch.log1p(torch.abs(spectrum))

    _, height, width = mag.shape
    yy = torch.linspace(-1.0, 1.0, height, device=mag.device)
    xx = torch.linspace(-1.0, 1.0, width, device=mag.device)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    radius = torch.sqrt(grid_x.square() + grid_y.square())

    low_mask = radius < 0.25
    mid_mask = (radius >= 0.25) & (radius < 0.55)
    high_mask = radius >= 0.55

    stats = []
    means = []
    for mask in (low_mask, mid_mask, high_mask):
        values = mag[:, mask]
        mean = values.mean(dim=1)
        std = values.std(dim=1, unbiased=False)
        means.append(mean)
        stats.extend([mean, std])

    low_mean, mid_mean, high_mean = means
    stats.append(high_mean - mid_mean)
    stats.append(high_mean - low_mean)
    return torch.stack(stats, dim=1)


def frequency_polarity(features: torch.Tensor) -> torch.Tensor:
    """Signed high-frequency polarity used for deterministic expert routing."""
    if features.shape[-1] < 8:
        raise ValueError("Expected at least 8 frequency features.")
    return features[..., 6]

