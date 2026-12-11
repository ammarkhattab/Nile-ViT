"""PRD 7.1 metrics: invariants, hand-checked values, and AP against scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest

from nilevit.eval.metrics import (
    SegmentationMetrics,
    average_precision_from_bins,
    flat_metrics,
    scores_from_confusion,
)


def test_perfect_prediction_scores_one() -> None:
    rng = np.random.default_rng(0)
    target = rng.integers(0, 4, size=(3, 16, 16))
    m = SegmentationMetrics()
    m.update(target, target)
    r = m.compute()
    assert r["macro_f1"] == pytest.approx(1.0)
    assert r["pixel_accuracy"] == pytest.approx(1.0)
    assert r["kappa"] == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in r["f1"])
    assert r["compound_pr_auc"] is None  # hard labels carry no scores


def test_ignore_index_excluded() -> None:
    target = np.array([[[0, 1, 255, 255]]])
    pred = np.array([[[0, 1, 3, 3]]])
    m = SegmentationMetrics()
    m.update(pred, target)
    assert m.confusion.sum() == 2
    assert m.compute()["support"] == [1, 1, 0, 0]


def test_hand_checked_confusion() -> None:
    # rows = target, cols = prediction
    cm = np.array([[5, 0, 0, 0], [1, 3, 0, 0], [0, 0, 2, 2], [0, 0, 1, 1]])
    r = scores_from_confusion(cm)
    assert r["f1"][1] == pytest.approx(2 * 3 / (4 + 3))
    assert r["f1"][2] == pytest.approx(2 * 2 / (4 + 3))
    assert r["f1"][3] == pytest.approx(2 * 1 / (2 + 3))
    assert r["macro_f1"] == pytest.approx(np.mean([6 / 7, 4 / 7, 2 / 5]))
    assert r["iou"][3] == pytest.approx(1 / (2 + 3 - 1))
    assert r["pixel_accuracy"] == pytest.approx(11 / 15)
    assert all(0.0 <= v <= 1.0 for v in r["f1"] + r["iou"] + r["precision"] + r["recall"])


def test_absent_class_scores_zero_not_nan() -> None:
    r = scores_from_confusion(np.diag([3, 3, 3, 0]))
    assert r["f1"][3] == 0.0 and not np.isnan(r["macro_f1"])


def test_logits_and_pr_auc_match_sklearn() -> None:
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(1)
    target = rng.integers(0, 4, size=(4, 32, 32))
    logits = rng.normal(size=(4, 4, 32, 32))
    logits[:, 3] += 2.0 * (target == 3)  # informative but imperfect
    target[0, 0, :5] = 255
    m = SegmentationMetrics(n_bins=100_000)
    # Two updates == one update: the state is additive.
    m.update(logits[:2], target[:2])
    m.update(logits[2:], target[2:])

    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob = e / e.sum(axis=1, keepdims=True)
    keep = target != 255
    expected = average_precision_score((target == 3)[keep], prob[:, 3][keep])
    assert m.compute()["compound_pr_auc"] == pytest.approx(expected, abs=1e-3)
    # argmax path agrees with the hard-label path
    hard = SegmentationMetrics()
    hard.update(prob.argmax(axis=1), target)
    assert np.array_equal(hard.confusion, m.confusion)


def test_ap_from_bins_edge_cases() -> None:
    assert np.isnan(average_precision_from_bins(np.zeros(5), np.ones(5)))
    assert average_precision_from_bins(np.array([0, 0, 0, 0, 3]), np.array([2, 0, 0, 0, 0])) == 1.0


def test_flat_metrics_keys() -> None:
    m = SegmentationMetrics()
    m.update(np.zeros((1, 4, 2, 2)), np.zeros((1, 2, 2), dtype=int))
    flat = flat_metrics(m.compute(), prefix="val/")
    assert {"val/macro_f1", "val/f1_compound", "val/compound_pr_auc"} <= set(flat)


def test_torch_inputs() -> None:
    torch = pytest.importorskip("torch")
    target = torch.randint(0, 4, (2, 8, 8))
    m = SegmentationMetrics()
    m.update(torch.nn.functional.one_hot(target, 4).permute(0, 3, 1, 2).float() * 10, target)
    assert m.compute()["macro_f1"] == pytest.approx(1.0)
