"""PyTorch access to the published Nile-Compound dataset (M6 data layer).

Reads ``ammarkhattab/nile-compound-2017-2024`` (or the local release folder built by
``08_publish_hf_dataset.py``) through ``datasets.load_dataset`` and serves model-ready
tensors. Two things every consumer must get right are handled here once:

- **Image decoding.** HLS scaled reflectance is int16 with fill ``-9999``; the release
  stores it in a uint16 array, so fill and the rare small negatives appear wrapped
  (``-9999`` reads as 55537). ``decode_image`` reinterprets the bits as int16, which
  is lossless, and returns a validity mask.
- **Split protocols** (PRD 4.5). ``spatial`` uses the Hub splits as published.
  ``temporal`` (R5) pools every split and selects on ``temporal_split``: train on
  2017-2022, ``test`` = 2023, ``ood_time`` = 2024. R5 has no validation set, so the
  2017-2022 samples of the spatial ``val`` cells serve as one (early stopping only).

Normalisation: imagery is z-scored per band, either with Prithvi-EO-2.0's pretraining
statistics (``"prithvi"``, required for the Prithvi probe) or with train-split
statistics (``configs/image_norm_v1.json``). Meteo uses the train-only statistics in
``configs/meteo_norm_v1.json``. Invalid pixels and NaN meteo become 0 after
normalisation (the mean) and are flagged in the ``*_valid`` masks.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nilevit.hf_publish import IMAGE_SHAPE, LABEL_SHAPE, METEO_CHANNELS, METEO_SHAPE, REPO_ID

HLS_FILL = -9999
IGNORE_INDEX = 255

# Prithvi-EO-2.0-300M pretrained_cfg (config.json on the Hub), bands B02..B07 (HLS).
PRITHVI_MEAN: tuple[float, ...] = (1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0)
PRITHVI_STD: tuple[float, ...] = (2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0)

PROTOCOLS = ("spatial", "temporal")
SPLITS = {
    "spatial": ("train", "validation", "test"),
    "temporal": ("train", "validation", "test", "ood_time"),
}


@dataclass(frozen=True)
class Norm:
    """Per-channel z-score statistics."""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    def arrays(self, ndim_after: int) -> tuple[np.ndarray, np.ndarray]:
        shape = (-1,) + (1,) * ndim_after
        mean = np.asarray(self.mean, dtype=np.float32).reshape(shape)
        std = np.asarray(self.std, dtype=np.float32).reshape(shape)
        return mean, std


PRITHVI_NORM = Norm(PRITHVI_MEAN, PRITHVI_STD)

# Clay v1 (configs/metadata.yaml, tag v1.0, sentinel-2-l2a): blue, green, red, nir08, swir16,
# swir22. Clay v1 has no HLS entry; Sentinel-2 L2A is the closest (reflectance x10000, as HLS).
CLAY_NORM = Norm(
    (1105.0, 1355.0, 1552.0, 2785.0, 2388.0, 1835.0),
    (1809.0, 1757.0, 1888.0, 1648.0, 1470.0, 1379.0),
)


def load_image_norm(kind: str | Path = "prithvi") -> Norm:
    """``"prithvi"``, ``"clay"`` or a JSON file with ``{"mean": [6], "std": [6]}``."""
    if str(kind) == "prithvi":
        return PRITHVI_NORM
    if str(kind) == "clay":
        return CLAY_NORM
    data = json.loads(Path(kind).read_text(encoding="utf-8"))
    return Norm(tuple(map(float, data["mean"])), tuple(map(float, data["std"])))


def load_meteo_norm(path: str | Path) -> Norm:
    """Read ``meteo_norm_v1.json`` (train-only z-score fit) in the release channel order."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if list(data["channels"]) != list(METEO_CHANNELS):
        raise ValueError(f"{path}: channel order {data['channels']} != {list(METEO_CHANNELS)}")
    stats = data["stats"]
    return Norm(
        tuple(float(stats[c]["mean"]) for c in METEO_CHANNELS),
        tuple(float(stats[c]["std"]) for c in METEO_CHANNELS),
    )


def decode_image(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """uint16 release array -> (float32 reflectance x10000, valid mask over y, x).

    A pixel is valid only if no band holds the HLS fill value.
    """
    signed = np.ascontiguousarray(raw).view(np.int16)
    valid = (signed != HLS_FILL).all(axis=-3)
    return signed.astype(np.float32), valid


def normalise_image(reflectance: np.ndarray, valid: np.ndarray, norm: Norm) -> np.ndarray:
    """Z-score per band; invalid pixels set to 0 (the band mean)."""
    mean, std = norm.arrays(2)
    out = (reflectance - mean) / std
    out *= valid[..., None, :, :]
    return out.astype(np.float32, copy=False)


def normalise_meteo(meteo: np.ndarray, norm: Norm) -> tuple[np.ndarray, np.ndarray]:
    """Z-score per channel (last axis); NaN -> 0. Returns (values, finite mask)."""
    mean = np.asarray(norm.mean, dtype=np.float32)
    std = np.asarray(norm.std, dtype=np.float32)
    finite = np.isfinite(meteo)
    out = np.where(finite, (meteo - mean) / std, 0.0).astype(np.float32)
    return out, finite


def augment(
    image: np.ndarray,
    label: np.ndarray,
    valid: np.ndarray,
    rng: np.random.Generator,
    *,
    jitter: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PRD 6.2 imagery augmentations, applied jointly: flips, 90-degree rotations, and a
    per-band multiplicative jitter of +-``jitter`` on reflectance (before normalising).
    Meteo is never augmented."""
    k = int(rng.integers(4))
    flip_h, flip_v = bool(rng.integers(2)), bool(rng.integers(2))

    def geo(a: np.ndarray) -> np.ndarray:
        a = np.rot90(a, k, axes=(-2, -1))
        if flip_h:
            a = a[..., :, ::-1]
        if flip_v:
            a = a[..., ::-1, :]
        return np.ascontiguousarray(a)

    scale = rng.uniform(1 - jitter, 1 + jitter, size=(image.shape[-3], 1, 1)).astype(np.float32)
    return geo(image) * scale, geo(label), geo(valid)


def _column(table, name: str, shape: Sequence[int], dtype: str) -> np.ndarray:
    from nilevit.hf_publish import column_to_numpy

    return column_to_numpy(table.column(name), shape, dtype)


def select_indices(table, protocol: str, split: str) -> np.ndarray:
    """Row indices of a pooled index table (columns ``split``, ``temporal_split``)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    if split not in SPLITS[protocol]:
        raise ValueError(f"{protocol} splits are {SPLITS[protocol]}, not {split!r}")
    spatial = np.asarray(table.column("split").to_pylist())
    if protocol == "spatial":
        want = "val" if split == "validation" else split
        return np.flatnonzero(spatial == want)
    temporal = np.asarray(table.column("temporal_split").to_pylist())
    if split == "train":
        return np.flatnonzero((temporal == "train") & (spatial != "val"))
    if split == "validation":
        return np.flatnonzero((temporal == "train") & (spatial == "val"))
    return np.flatnonzero(temporal == split)


class NileCompound:
    """A map-style dataset (``torch.utils.data.Dataset`` protocol) over the release.

    ``source`` is a Hub repo id or a local release folder. Items are dicts of numpy
    arrays (the default collate turns them into tensors):

    - ``image`` (6, 224, 224) float32, ``image_valid`` (224, 224) bool
    - ``label`` (224, 224) int64, ``IGNORE_INDEX`` (255) where nodata
    - ``meteo`` (90, 7) float32, ``meteo_valid`` (90, 7) bool
    - ``sample_id`` str, ``year`` int

    ``__getitems__`` fetches a whole batch in one Arrow slice, which the DataLoader
    uses automatically.
    """

    def __init__(
        self,
        source: str | Path = REPO_ID,
        split: str = "train",
        *,
        protocol: str = "spatial",
        image_norm: Norm = PRITHVI_NORM,
        meteo_norm: Norm | None = None,
        train_augment: bool = False,
        seed: int = 20260519,
        cache_dir: str | None = None,
        with_image: bool = True,
    ) -> None:
        import datasets

        if train_augment and not with_image:
            raise ValueError("train_augment needs the image; set with_image=True")

        hub = datasets.load_dataset(str(source), cache_dir=cache_dir)
        hub = datasets.concatenate_datasets([hub[s] for s in hub])
        index = hub.select_columns(["split", "temporal_split"]).with_format("arrow")[:]
        self.indices = select_indices(index, protocol, split)
        if not with_image:  # meteo-only models: never read or decode the imagery
            hub = hub.select_columns([c for c in hub.column_names if c != "image"])
        self.data = hub.with_format("arrow")
        self.with_image = with_image
        self.protocol, self.split = protocol, split
        self.image_norm = image_norm
        self.meteo_norm = meteo_norm
        self.train_augment = train_augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Changes the augmentation draws; call once per epoch."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        return self.__getitems__([i])[0]

    def __getitems__(self, items: Sequence[int]) -> list[dict]:
        rows = [int(self.indices[i]) for i in items]
        table = self.data[rows]
        return decode_rows(
            table,
            positions=list(items),
            image_norm=self.image_norm,
            meteo_norm=self.meteo_norm,
            augment_seed=(self.seed, self.epoch) if self.train_augment else None,
            with_image=self.with_image,
        )


def decode_rows(
    table,
    *,
    positions: Sequence[int],
    image_norm: Norm,
    meteo_norm: Norm | None,
    augment_seed: tuple[int, int] | None = None,
    with_image: bool = True,
) -> list[dict]:
    """Arrow rows -> model-ready item dicts (see ``NileCompound``).

    With ``with_image=False`` the items carry empty ``image`` / ``image_valid`` arrays.
    """
    n = table.num_rows
    if with_image:
        reflectance, valid = decode_image(_column(table, "image", IMAGE_SHAPE, "uint16"))
    else:
        reflectance = np.zeros((n, 0), dtype=np.float32)
        valid = np.zeros((n, 0), dtype=bool)
    labels = _column(table, "label", LABEL_SHAPE, "uint8").astype(np.int64)
    meteo_raw = _column(table, "meteo", METEO_SHAPE, "float32")
    ids = table.column("sample_id").to_pylist()
    years = table.column("year").to_pylist()

    items = []
    for j, pos in enumerate(positions):
        img, lab, val = reflectance[j], labels[j], valid[j]
        if augment_seed is not None:
            rng = np.random.default_rng((*augment_seed, int(pos)))
            img, lab, val = augment(img, lab, val, rng)
        if meteo_norm is not None:
            met, met_valid = normalise_meteo(meteo_raw[j], meteo_norm)
        else:
            met_valid = np.isfinite(meteo_raw[j])
            met = np.where(met_valid, meteo_raw[j], 0.0).astype(np.float32)
        items.append(
            {
                "image": normalise_image(img, val, image_norm) if with_image else img,
                "image_valid": val,
                "label": lab,
                "meteo": met,
                "meteo_valid": met_valid,
                "sample_id": ids[j],
                "year": int(years[j]),
            }
        )
    return items


def image_band_stats(dataset: NileCompound, *, max_samples: int = 2000, seed: int = 0) -> Norm:
    """Per-band mean/std of valid reflectance over a random subset of ``dataset``'s rows."""
    rng = np.random.default_rng(seed)
    n = min(max_samples, len(dataset))
    picks = np.sort(rng.choice(len(dataset), size=n, replace=False))
    total = np.zeros(6)
    total_sq = np.zeros(6)
    count = 0
    for start in range(0, n, 64):
        rows = [int(dataset.indices[i]) for i in picks[start : start + 64]]
        refl, valid = decode_image(_column(dataset.data[rows], "image", IMAGE_SHAPE, "uint16"))
        mask = np.broadcast_to(valid[:, None], refl.shape)
        x = np.where(mask, refl, 0.0).astype(np.float64)
        total += x.sum(axis=(0, 2, 3))
        total_sq += (x**2).sum(axis=(0, 2, 3))
        count += int(valid.sum())
    mean = total / count
    std = np.sqrt(total_sq / count - mean**2)
    return Norm(tuple(mean.round(2).tolist()), tuple(std.round(2).tolist()))
