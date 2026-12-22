"""Segmentation metrics for Nile-ViT (PRD 7.1), shared by every baseline and model.

Everything is accumulated in fixed-size state, so a full test split never has to sit
in memory: a 4x4 confusion matrix for P/R/F1/IoU, macro-F1, pixel accuracy and
Cohen's kappa, and a binned score histogram for the compound PR-AUC.

- **Macro-F1 excludes class 0** (macro over drought, heat, compound): the headline.
- **Compound PR-AUC** is average precision of p(class 3) vs the rest, from
  ``n_bins`` score bins (exact up to ties inside a bin; 1,000 bins is ample).
- Pixels whose target is ``ignore_index`` (255) are excluded everywhere.

Inputs may be numpy arrays or torch tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nilevit.schemas import CLASS_NAMES, LABEL_NODATA, NUM_CLASSES

HEADLINE_CLASSES: tuple[int, ...] = (1, 2, 3)
COMPOUND = 3


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def scores_from_confusion(cm: np.ndarray) -> dict:
    """Per-class and overall scores from a confusion matrix (rows = target)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    total = cm.sum()
    precision = _safe_div(tp, predicted)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2 * tp, support + predicted)
    iou = _safe_div(tp, support + predicted - tp)
    accuracy = float(tp.sum() / total) if total else 0.0
    expected = float((support * predicted).sum() / total**2) if total else 0.0
    kappa = (accuracy - expected) / (1 - expected) if expected < 1 else 0.0
    headline = list(HEADLINE_CLASSES)
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "iou": iou.tolist(),
        "support": support.astype(int).tolist(),
        "macro_f1": float(f1[headline].mean()),
        "macro_f1_all": float(f1.mean()),
        "miou": float(iou[headline].mean()),
        "pixel_accuracy": accuracy,
        "kappa": float(kappa),
        "confusion_normalized": _safe_div(cm, support[:, None]).tolist(),
    }


def sample_confusions(output, target, *, ignore_index: int = LABEL_NODATA) -> np.ndarray:
    """(B, C, H, W) scores + (B, H, W) target -> (B, C, C) confusion matrix per sample (rows =
    target). Summed over samples it equals ``SegmentationMetrics.confusion``; kept per sample
    it is all the paired bootstrap needs (``nilevit.eval.bootstrap``)."""
    scores, tgt = _np(output), _np(target).astype(np.int64)
    b, c = scores.shape[:2]
    pred = scores.argmax(axis=1)
    keep = tgt != ignore_index
    sample = np.broadcast_to(np.arange(b)[:, None, None], tgt.shape)[keep]
    idx = (sample * c + tgt[keep]) * c + pred[keep]
    return np.bincount(idx, minlength=b * c * c).reshape(b, c, c)


def average_precision_from_bins(pos: np.ndarray, neg: np.ndarray) -> float:
    """AP from per-bin positive/negative counts (bins in ascending score order)."""
    pos = np.asarray(pos, dtype=np.float64)[::-1]
    neg = np.asarray(neg, dtype=np.float64)[::-1]
    n_pos = pos.sum()
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(pos)
    fp = np.cumsum(neg)
    keep = (pos + neg) > 0
    precision = tp[keep] / (tp[keep] + fp[keep])
    recall_step = pos[keep] / n_pos
    return float((precision * recall_step).sum())


@dataclass
class SegmentationMetrics:
    """Streaming accumulator. ``update`` with logits/probabilities or hard predictions."""

    num_classes: int = NUM_CLASSES
    ignore_index: int = LABEL_NODATA
    n_bins: int = 1000
    confusion: np.ndarray = field(init=False)
    pos_hist: np.ndarray = field(init=False)
    neg_hist: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.pos_hist = np.zeros(self.n_bins, dtype=np.int64)
        self.neg_hist = np.zeros(self.n_bins, dtype=np.int64)

    def update(self, output, target, *, probabilities: bool = False) -> None:
        """``output``: (B, C, H, W) logits (or probabilities) or (B, H, W) class ids.

        ``target``: (B, H, W) ints with ``ignore_index`` for nodata.
        """
        out = _np(output)
        tgt = _np(target).astype(np.int64)
        if out.ndim == tgt.ndim + 1:
            scores = out.astype(np.float64)
            if not probabilities:
                scores = scores - scores.max(axis=1, keepdims=True)
                np.exp(scores, out=scores)
                scores /= scores.sum(axis=1, keepdims=True)
            pred = scores.argmax(axis=1)
            p_compound = scores[:, COMPOUND]
        elif out.shape == tgt.shape:
            pred = out.astype(np.int64)
            p_compound = None
        else:
            raise ValueError(f"output shape {out.shape} does not fit target {tgt.shape}")

        keep = tgt != self.ignore_index
        t = tgt[keep]
        p = pred[keep]
        if t.size and (t.min() < 0 or t.max() >= self.num_classes):
            raise ValueError("target holds class ids outside [0, num_classes)")
        idx = t * self.num_classes + p
        self.confusion += np.bincount(idx, minlength=self.num_classes**2).reshape(
            self.num_classes, self.num_classes
        )
        if p_compound is not None:
            s = p_compound[keep]
            bins = np.clip((s * self.n_bins).astype(np.int64), 0, self.n_bins - 1)
            positive = t == COMPOUND
            self.pos_hist += np.bincount(bins[positive], minlength=self.n_bins)
            self.neg_hist += np.bincount(bins[~positive], minlength=self.n_bins)

    def compute(self) -> dict:
        result = scores_from_confusion(self.confusion)
        has_scores = (self.pos_hist.sum() + self.neg_hist.sum()) > 0
        result["compound_pr_auc"] = (
            average_precision_from_bins(self.pos_hist, self.neg_hist) if has_scores else None
        )
        result["class_names"] = [CLASS_NAMES[i] for i in range(self.num_classes)]
        return result

    def merge(self, other: SegmentationMetrics) -> None:
        self.confusion += other.confusion
        self.pos_hist += other.pos_hist
        self.neg_hist += other.neg_hist


def flat_metrics(result: dict, prefix: str = "") -> dict[str, float]:
    """Scalar view for loggers (W&B): headline numbers plus per-class F1/IoU."""
    flat = {
        f"{prefix}macro_f1": result["macro_f1"],
        f"{prefix}miou": result["miou"],
        f"{prefix}pixel_accuracy": result["pixel_accuracy"],
        f"{prefix}kappa": result["kappa"],
    }
    if result.get("compound_pr_auc") is not None:
        flat[f"{prefix}compound_pr_auc"] = result["compound_pr_auc"]
    for i, name in enumerate(result["class_names"]):
        flat[f"{prefix}f1_{name}"] = result["f1"][i]
        flat[f"{prefix}iou_{name}"] = result["iou"][i]
    return flat
