"""The M6 neural baselines (PROJECT_PLAN "Baselines"; PRD 13, M6).

Every model maps a batch dict from ``nilevit.data.nile_compound`` to pixel logits
``(B, 4, 224, 224)``, so one training loop and one metric suite serve them all:

- ``resnet50``        imagery only, ResNet-50 encoder (from scratch by default), 1x1 head
                      on the stride-32 features, bilinear upsampling
- ``vit_s16``         imagery only, ViT-S/16 from scratch (timm), 1x1 head on the 14x14
                      token grid, bilinear upsampling
- ``prithvi_probe``   imagery only, frozen Prithvi-EO-2.0-300M (T=1), linear 1x1 probe on
                      the last layer's 14x14 tokens: tests what the frozen GeoFM knows
- ``lstm_meteo``      meteo only, 2-layer LSTM over the 90-day series (+ validity flags);
                      one class per patch, broadcast to every pixel

The decoders are deliberately thin. Labels are close to patch-level (a 6.7 km patch
spans one or two 5.5 km label cells, deviation B1), so a heavy decoder buys little.
Heavy imports (torchvision, timm, terratorch) are lazy.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from nilevit.schemas import NUM_CLASSES

IMAGE_SIZE = 224
PRITHVI_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]


def _upsample(logits: torch.Tensor, size: int = IMAGE_SIZE) -> torch.Tensor:
    return F.interpolate(logits, size=(size, size), mode="bilinear", align_corners=False)


class ResNet50Seg(nn.Module):
    """ResNet-50 encoder (6 input bands) with a 1x1 classifier and bilinear upsampling."""

    modality = "image"

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.1) -> None:
        super().__init__()
        from torchvision.models import resnet50

        net = resnet50(weights=None)
        net.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.encoder = nn.Sequential(*list(net.children())[:-2])  # -> (B, 2048, 7, 7)
        self.head = nn.Sequential(nn.Dropout2d(dropout), nn.Conv2d(2048, num_classes, 1))

    def forward(self, batch: dict) -> torch.Tensor:
        return _upsample(self.head(self.encoder(batch["image"])))


class ViTS16Seg(nn.Module):
    """ViT-S/16 from scratch (timm, 6 bands) with a 1x1 head on the 14x14 token grid."""

    modality = "image"

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.1) -> None:
        super().__init__()
        import timm

        self.vit = timm.create_model(
            "vit_small_patch16_224", pretrained=False, in_chans=6, num_classes=0
        )
        self.grid = IMAGE_SIZE // 16
        self.head = nn.Sequential(
            nn.Dropout2d(dropout), nn.Conv2d(self.vit.embed_dim, num_classes, 1)
        )

    def forward(self, batch: dict) -> torch.Tensor:
        tokens = self.vit.forward_features(batch["image"])  # (B, 1 + 196, D)
        tokens = tokens[:, self.vit.num_prefix_tokens :]
        b, _n, d = tokens.shape
        grid = tokens.transpose(1, 2).reshape(b, d, self.grid, self.grid)
        return _upsample(self.head(grid))


class PrithviProbe(nn.Module):
    """Frozen Prithvi-EO-2.0-300M (single frame) + a linear 1x1 probe on the last layer.

    ``pretrained=False`` builds random weights (tests, offline CI). The backbone runs
    under ``no_grad`` in eval mode whatever the module's mode; only the probe trains.
    """

    modality = "image"

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        *,
        pretrained: bool = True,
        backbone: str = "terratorch_prithvi_eo_v2_300",
    ) -> None:
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY

        self.backbone = BACKBONE_REGISTRY.build(
            backbone, pretrained=pretrained, bands=PRITHVI_BANDS, num_frames=1
        )
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        dim = 1024 if "300" in backbone else self.backbone.embed_dim
        self.norm = nn.BatchNorm2d(dim, affine=False)  # standard for linear probes
        self.probe = nn.Conv2d(dim, num_classes, 1)
        self.grid = IMAGE_SIZE // 16

    def train(self, mode: bool = True) -> PrithviProbe:
        super().train(mode)
        self.backbone.eval()  # frozen: never switch to train mode
        return self

    def embed(self, image: torch.Tensor) -> torch.Tensor:
        """(B, 6, 224, 224) -> (B, 1024, 14, 14) last-layer patch tokens."""
        with torch.no_grad():
            feats = self.backbone(image)
        tokens = feats[-1] if isinstance(feats, list | tuple) else feats
        tokens = tokens[:, -self.grid * self.grid :]  # drop the CLS token
        b, _n, d = tokens.shape
        return tokens.transpose(1, 2).reshape(b, d, self.grid, self.grid).float()

    def forward(self, batch: dict) -> torch.Tensor:
        return _upsample(self.probe(self.norm(self.embed(batch["image"]))))


class LSTMMeteo(nn.Module):
    """Meteo-only: LSTM over (90 days x [7 z-scored channels + 7 validity flags]).

    Predicts one class distribution per patch and broadcasts it to every pixel, the
    natural form for a point series (deviation C5) against near-uniform patch labels.
    """

    modality = "meteo"

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        *,
        hidden: int = 128,
        layers: int = 2,
        dropout: float = 0.2,
        channels: int = 7,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            2 * channels, hidden, num_layers=layers, batch_first=True, dropout=dropout
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, batch: dict) -> torch.Tensor:
        x = torch.cat([batch["meteo"], batch["meteo_valid"].to(batch["meteo"].dtype)], dim=-1)
        _, (h, _) = self.lstm(x)
        logits = self.head(h[-1])  # (B, C)
        return logits[:, :, None, None].expand(-1, -1, IMAGE_SIZE, IMAGE_SIZE)


BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "resnet50": ResNet50Seg,
    "vit_s16": ViTS16Seg,
    "prithvi_probe": PrithviProbe,
    "lstm_meteo": LSTMMeteo,
}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in BUILDERS:
        raise ValueError(f"unknown baseline {name!r}; choose from {sorted(BUILDERS)}")
    return BUILDERS[name](**kwargs)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, frozen) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen
