"""Per-patch tabular features for the Random Forest baseline (M6).

The RF sees the same inputs as the deep baselines, summarised per patch:

- **Meteo** (raw units), per channel: mean over the last 7, 30 and 90 days, 90-day
  min / max / std, and the fraction of finite days.
- **Imagery** (valid pixels only), per band: mean, std, 10th and 90th percentile;
  plus NDVI and NDWI (McFeeters) mean and std, and the valid-pixel fraction.

The target is the patch's majority label (labels are near-uniform per patch, B1);
predictions are broadcast back to every pixel and scored with the same pixel metrics
as every other model, so the RF row in the table is directly comparable.
"""

from __future__ import annotations

import warnings

import numpy as np

from nilevit.data.nile_compound import _column, decode_image
from nilevit.hf_publish import BANDS, IMAGE_SHAPE, LABEL_SHAPE, METEO_CHANNELS, METEO_SHAPE

IGNORE = 255
METEO_STATS = ("mean7", "mean30", "mean90", "min90", "max90", "std90", "finite")
IMAGE_STATS = ("mean", "std", "p10", "p90")
RED, GREEN, NIR = 2, 1, 3


def feature_names() -> list[str]:
    names = [f"{c}_{s}" for c in METEO_CHANNELS for s in METEO_STATS]
    names += [f"{b}_{s}" for b in BANDS for s in IMAGE_STATS]
    names += ["ndvi_mean", "ndvi_std", "ndwi_mean", "ndwi_std", "valid_frac"]
    return names


def _nan_stats(x: np.ndarray, axis: int) -> list[np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return [
            np.nanmean(x[:, -7:], axis=axis),
            np.nanmean(x[:, -30:], axis=axis),
            np.nanmean(x, axis=axis),
            np.nanmin(x, axis=axis),
            np.nanmax(x, axis=axis),
            np.nanstd(x, axis=axis),
            np.isfinite(x).mean(axis=axis),
        ]


def meteo_features(meteo: np.ndarray) -> np.ndarray:
    """(N, 90, 7) raw -> (N, 7 * len(METEO_STATS)), channel-major like ``feature_names``."""
    stats = _nan_stats(meteo, axis=1)  # each (N, 7)
    return np.stack(stats, axis=2).reshape(len(meteo), -1)


def image_features(reflectance: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(N, 6, H, W) reflectance x1e4 + (N, H, W) mask -> (N, 6 * 4 + 5)."""
    n = len(reflectance)
    out = np.full((n, 6 * len(IMAGE_STATS) + 5), np.nan, dtype=np.float64)
    for i in range(n):
        v = valid[i]
        if not v.any():
            continue
        px = reflectance[i][:, v].astype(np.float64)  # (6, n_valid)
        p10, p90 = np.percentile(px, [10, 90], axis=1)
        band = np.stack([px.mean(axis=1), px.std(axis=1), p10, p90], axis=1).reshape(-1)
        red, green, nir = px[RED], px[GREEN], px[NIR]
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = np.where(nir + red != 0, (nir - red) / (nir + red), np.nan)
            ndwi = np.where(green + nir != 0, (green - nir) / (green + nir), np.nan)
        idx = [np.nanmean(ndvi), np.nanstd(ndvi), np.nanmean(ndwi), np.nanstd(ndwi), v.mean()]
        out[i] = np.concatenate([band, idx])
    return out


def majority_label(labels: np.ndarray) -> np.ndarray:
    """(N, H, W) -> (N,) most frequent non-nodata class; -1 if a patch is all nodata."""
    out = np.full(len(labels), -1, dtype=np.int64)
    for i, lab in enumerate(labels):
        v = lab[lab != IGNORE]
        if v.size:
            out[i] = int(np.bincount(v, minlength=4).argmax())
    return out


def table_features(table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arrow rows -> (features (N, F), majority target (N,), pixel labels (N, H, W))."""
    refl, valid = decode_image(_column(table, "image", IMAGE_SHAPE, "uint16"))
    labels = _column(table, "label", LABEL_SHAPE, "uint8")
    meteo = _column(table, "meteo", METEO_SHAPE, "float32")
    x = np.concatenate([meteo_features(meteo), image_features(refl, valid)], axis=1)
    return x, majority_label(labels), labels


def dataset_features(dataset, *, chunk: int = 128, keep_labels: bool = False):
    """Features for every row of a ``NileCompound`` split.

    Returns (X, y) or, with ``keep_labels``, (X, y, pixel_labels).
    """
    xs, ys, labs = [], [], []
    for start in range(0, len(dataset), chunk):
        rows = [int(i) for i in dataset.indices[start : start + chunk]]
        x, y, lab = table_features(dataset.data[rows])
        xs.append(x)
        ys.append(y)
        if keep_labels:
            labs.append(lab)
    x, y = np.concatenate(xs), np.concatenate(ys)
    return (x, y, np.concatenate(labs)) if keep_labels else (x, y)
