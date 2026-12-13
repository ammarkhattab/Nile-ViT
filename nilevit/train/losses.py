"""Losses for M6/M7. Class-weighted cross-entropy, optionally focal (PRD 5.3), plus the
Dice term and the patch target for Nile-ViT's meteo head; nodata pixels are ignored.
Weights come from ``configs/class_weights_v1.json`` (median frequency)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F  # noqa: N812

from nilevit.schemas import LABEL_NODATA, NUM_CLASSES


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


def dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    classes: tuple[int, ...] = (1, 2, 3),
    ignore_index: int = LABEL_NODATA,
    eps: float = 1.0,
) -> torch.Tensor:
    """Soft Dice over ``classes`` (class 0 left out, PRD 5.3), nodata pixels ignored.

    Sums over the whole batch per class, then averages ``1 - dice`` over the classes, so a
    class absent from the batch with no predicted mass costs ~0."""
    prob = F.softmax(logits.float(), dim=1)
    valid = (target != ignore_index)[:, None]
    safe = torch.where(target == ignore_index, torch.zeros_like(target), target)
    onehot = F.one_hot(safe, prob.shape[1]).permute(0, 3, 1, 2).to(prob.dtype)
    idx = list(classes)
    p = (prob * valid)[:, idx]
    t = (onehot * valid)[:, idx]
    inter = (p * t).sum(dim=(0, 2, 3))
    denom = p.sum(dim=(0, 2, 3)) + t.sum(dim=(0, 2, 3))
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def patch_majority(target: torch.Tensor, ignore_index: int = LABEL_NODATA) -> torch.Tensor:
    """(B, H, W) pixel labels -> (B,) majority class over valid pixels (``ignore_index`` if
    the patch has none). The target for the patch-level meteo head."""
    b = target.shape[0]
    flat = target.reshape(b, -1)
    valid = flat != ignore_index
    safe = torch.where(valid, flat, torch.zeros_like(flat)).long()
    counts = torch.zeros(b, NUM_CLASSES, device=target.device, dtype=torch.long)
    counts.scatter_add_(1, safe, valid.long())
    out = counts.argmax(dim=1)
    return torch.where(valid.any(dim=1), out, torch.full_like(out, ignore_index))
