"""Losses for M6/M7. Class-weighted cross-entropy, optionally focal (PRD 5.3), ignoring
nodata pixels. Weights come from ``configs/class_weights_v1.json`` (median frequency)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F  # noqa: N812

from nilevit.schemas import LABEL_NODATA


def load_class_weights(path: str | Path) -> list[float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    weights = data.get("class_weights_median_freq") or data.get("weights")
    if weights is None:
        raise KeyError(f"{path}: no class_weights_median_freq entry")
    return [float(w) for w in weights]


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    gamma: float = 0.0,
    ignore_index: int = LABEL_NODATA,
) -> torch.Tensor:
    """Weighted CE; with ``gamma > 0`` the focal form ``(1 - p_t)^gamma * CE``."""
    logits = logits.float()
    ce = F.cross_entropy(logits, target, weight=weight, ignore_index=ignore_index, reduction="none")
    valid = target != ignore_index
    if gamma > 0:
        logp = F.log_softmax(logits, dim=1)
        safe = torch.where(valid, target, torch.zeros_like(target))
        pt = logp.gather(1, safe[:, None]).squeeze(1).exp()
        ce = ce * (1 - pt).pow(gamma)
    if weight is None:
        return ce[valid].mean() if valid.any() else ce.sum() * 0
    norm = weight[torch.where(valid, target, torch.zeros_like(target))][valid].sum()
    return ce.sum() / norm.clamp_min(1e-12)
