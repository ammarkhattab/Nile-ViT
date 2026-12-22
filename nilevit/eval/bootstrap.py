"""Per-tile paired bootstrap of macro-F1 and compound F1 (PRD 7.3).

Works from the per-patch confusion matrices that every run saves. **The resampling unit is the
MGRS tile**, not the patch: neighbouring patches share a scene, a weather series and often a
label cell, so treating them as independent would make the intervals far too narrow. All
arms see the same resampled tiles in each draw (paired), and an arm's score in a draw is the
mean of its seeds' scores.

The intervals cover the choice of test tiles. They do not cover training randomness, which the
table reports separately as the standard deviation over seeds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from nilevit.eval.metrics import HEADLINE_CLASSES

METRICS = ("macro_f1", "compound_f1")


def f1_scores(cm: np.ndarray) -> np.ndarray:
    """(..., 4, 4) confusion counts -> (..., 2): macro-F1 over classes 1-3, compound F1."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(axis=-1) + cm.sum(axis=-2)
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return np.stack([f1[..., list(HEADLINE_CLASSES)].mean(axis=-1), f1[..., 3]], axis=-1)


def tile_of(sample_ids: Sequence[str]) -> np.ndarray:
    """``T36RUU_2023-08-15_R000`` -> ``T36RUU``."""
    return np.asarray([str(s).split("_", 1)[0] for s in sample_ids])


def by_cluster(confusion: np.ndarray, clusters: np.ndarray, names: np.ndarray) -> np.ndarray:
    """(N, 4, 4) per patch -> (T, 4, 4) per cluster, in the order of ``names``."""
    out = np.zeros((len(names), *confusion.shape[1:]), dtype=np.float64)
    np.add.at(out, np.searchsorted(names, clusters), confusion)
    return out


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


class PairedBootstrap:
    """``arms``: name -> one ``(sample_ids, (N, 4, 4) confusion)`` pair per seed. Every run must
    cover exactly the same samples (in any order)."""

    def __init__(
        self,
        arms: dict[str, list[tuple[np.ndarray, np.ndarray]]],
        *,
        resamples: int = 10_000,
        seed: int = 20260519,
        level: float = 0.95,
    ) -> None:
        reference = np.sort(next(iter(arms.values()))[0][0])
        if len(np.unique(reference)) != len(reference):
            raise ValueError("duplicate sample ids")
        names = np.unique(tile_of(reference))
        self.n_samples, self.n_tiles, self.level = len(reference), len(names), level
        rng = np.random.default_rng(seed)
        picks = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=resamples)
        self.seed_scores: dict[str, np.ndarray] = {}  # (S, 2)
        self.draws: dict[str, np.ndarray] = {}  # (resamples, 2)
        for arm, runs in arms.items():
            points, draws = [], []
            for ids, confusion in runs:
                if not np.array_equal(np.sort(ids), reference):
                    raise ValueError(f"{arm}: its samples differ from the other runs'")
                tiles = by_cluster(confusion, tile_of(ids), names)
                points.append(f1_scores(tiles.sum(axis=0)))
                draws.append(f1_scores(np.tensordot(picks.astype(float), tiles, axes=1)))
            self.seed_scores[arm] = np.stack(points)
            self.draws[arm] = np.mean(draws, axis=0)

    def _interval(self, estimate: np.ndarray, draws: np.ndarray) -> dict[str, Interval]:
        tail = 100 * (1 - self.level) / 2
        low, high = np.percentile(draws, [tail, 100 - tail], axis=0)
        return {
            m: Interval(float(estimate[i]), float(low[i]), float(high[i]))
            for i, m in enumerate(METRICS)
        }

    def score(self, arm: str) -> dict[str, Interval]:
        return self._interval(self.seed_scores[arm].mean(axis=0), self.draws[arm])

    def seed_sd(self, arm: str) -> dict[str, float | None]:
        s = self.seed_scores[arm]
        if len(s) < 2:
            return dict.fromkeys(METRICS)
        return dict(zip(METRICS, s.std(axis=0, ddof=1).tolist(), strict=True))

    def difference(self, a: str, b: str) -> dict[str, Interval]:
        """a - b, paired by tile."""
        point = self.seed_scores[a].mean(axis=0) - self.seed_scores[b].mean(axis=0)
        return self._interval(point, self.draws[a] - self.draws[b])
