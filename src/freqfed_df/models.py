"""Model definitions for FreqFed-DF."""

from __future__ import annotations

import torch
from torch import nn

from .frequency import fft_band_features, frequency_polarity


class SimpleBackbone(nn.Module):
    """Small fallback CNN for tests and quick smoke runs."""

    def __init__(self, output_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, output_dim)
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)
        return self.proj(x)


def build_backbone(name: str = "mobilenet_v3_small") -> tuple[nn.Module, int]:
    """Build an image encoder."""
    if name == "simple":
        backbone = SimpleBackbone()
        return backbone, backbone.output_dim

    try:
        from torchvision import models
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError("torchvision is required for pretrained backbones.") from exc

    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        feature_dim = model.classifier[0].in_features
        encoder = nn.Sequential(model.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        return encoder, feature_dim
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        feature_dim = model.classifier[1].in_features
        encoder = nn.Sequential(model.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        return encoder, feature_dim

    raise ValueError(f"Unsupported backbone: {name}")


class FrequencyExpert(nn.Module):
    def __init__(self, frequency_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(frequency_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class FreqFedDetector(nn.Module):
    """Shared spatial detector plus GAN and diffusion frequency experts."""

    def __init__(
        self,
        backbone: str = "mobilenet_v3_small",
        use_frequency: bool = True,
        frequency_dim: int = 8,
        frequency_hidden_dim: int = 64,
        gate_scale: float = 6.0,
    ) -> None:
        super().__init__()
        self.encoder, feature_dim = build_backbone(backbone)
        self.spatial_head = nn.Linear(feature_dim, 2)
        self.use_frequency = use_frequency
        self.gate_scale = gate_scale

        if use_frequency:
            self.gan_expert = FrequencyExpert(frequency_dim, frequency_hidden_dim)
            self.diffusion_expert = FrequencyExpert(frequency_dim, frequency_hidden_dim)
        else:
            self.gan_expert = None
            self.diffusion_expert = None

    def forward(self, images: torch.Tensor, route: str = "auto") -> torch.Tensor:
        logits = self.spatial_head(self.encoder(images))
        if not self.use_frequency:
            return logits

        freq = fft_band_features(images)
        gan_logits = self.gan_expert(freq)
        diffusion_logits = self.diffusion_expert(freq)

        if route == "gan":
            gate = torch.ones(images.shape[0], 1, device=images.device)
        elif route == "diffusion":
            gate = torch.zeros(images.shape[0], 1, device=images.device)
        elif route == "auto":
            polarity = frequency_polarity(freq).unsqueeze(1)
            gate = torch.sigmoid(self.gate_scale * polarity)
        else:
            raise ValueError(f"Unknown route: {route}")

        return logits + gate * gan_logits + (1.0 - gate) * diffusion_logits


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

