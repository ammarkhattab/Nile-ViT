"""Hugging Face packaging for the M5 dataset release (PRD section 13, M5).

Turns the M4 dataset index (``data/processed/dataset_v1.parquet``) and its per
tile-year sidecar Zarr stores into self-contained Parquet shards that
``datasets.load_dataset`` reads with no loading script (``datasets`` >= 4.0
dropped script support). One row is one ``TileSample`` with its arrays inlined:

- ``image``  (6, 224, 224) uint16 HLS reflectance, single date (T=1, deviation C3)
- ``label``  (224, 224) uint8 in {0, 1, 2, 3}, nodata 255
- ``meteo``  (90, 7) float32, raw (z-score with ``meteo_norm_v1.json``), NaN over sea

HF splits are the spatial-block CV splits (``val`` is published as
``validation``); the R5 temporal protocol travels as the ``temporal_split`` column.
Buffer samples are not dataset members and are not published (deviation D1).

Pure helpers, offline-testable on synthetic stores; heavy imports are lazy.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

REPO_ID = "ammarkhattab/nile-compound-2017-2024"
DATASET_VERSION = "v1"

IMAGE_SHAPE: tuple[int, int, int] = (6, 224, 224)
LABEL_SHAPE: tuple[int, int] = (224, 224)
METEO_SHAPE: tuple[int, int] = (90, 7)

BANDS: tuple[str, ...] = ("blue", "green", "red", "nir_narrow", "swir1", "swir2")
METEO_CHANNELS: tuple[str, ...] = (
    "era5_t2m",
    "era5_swvl1",
    "era5_e",
    "era5_tp",
    "chirps_p",
    "chirts_tmax",
    "chirts_tmin",
)

# Index split -> HF split name. Order fixes the shard plan order.
HF_SPLITS: dict[str, str] = {"train": "train", "val": "validation", "test": "test"}

# Scalar columns copied from the index, in published order, with their HF dtypes.
META_COLUMNS: dict[str, str] = {
    "sample_id": "string",
    "mgrs_tile": "string",
    "date": "string",
    "label_date": "string",
    "year": "int32",
    "sensor": "string",
    "region": "string",
    "split": "string",
    "temporal_split": "string",
    "center_lon": "float64",
    "center_lat": "float64",
    "row": "int32",
    "col": "int32",
    "cloud_pct": "float32",
    "valid_pct": "float32",
    "label_valid_pct": "float32",
    "meteo_coverage": "float32",
}

DEFAULT_ROWS_PER_SHARD = 500
DEFAULT_ROW_GROUP_SIZE = 50


def hf_features():
    """The ``datasets.Features`` of one published row."""
    import datasets

    feats = {name: datasets.Value(dtype) for name, dtype in META_COLUMNS.items()}
    feats["image"] = datasets.Array3D(shape=IMAGE_SHAPE, dtype="uint16")
    feats["label"] = datasets.Array2D(shape=LABEL_SHAPE, dtype="uint8")
    feats["meteo"] = datasets.Array2D(shape=METEO_SHAPE, dtype="float32")
    return datasets.Features(feats)


def parse_store_ref(ref: str) -> tuple[str, str]:
    """Split an index reference ``"tiles_X_2017.zarr::image"`` into (store, variable)."""
    store, sep, var = str(ref).partition("::")
    if not sep or not store or not var:
        raise ValueError(f"bad store reference {ref!r} (expected 'store.zarr::variable')")
    return store, var


@dataclass(frozen=True)
class Shard:
    """One output Parquet file: an HF split and the sample_ids it holds, in order."""

    hf_split: str
    index: int
    count: int
    sample_ids: tuple[str, ...] = field(repr=False)

    @property
    def relpath(self) -> str:
        return f"data/{self.hf_split}-{self.index:05d}-of-{self.count:05d}.parquet"


REF_COLUMNS: tuple[str, ...] = ("image_path", "label_path", "meteo_path")


def missing_refs(index) -> dict[tuple[str, str], int]:
    """Members lacking a usable image/label/meteo reference, counted per (tile, year)."""
    bad = None
    for column in REF_COLUMNS:
        if column not in index:
            raise ValueError(f"index has no {column} column")
        values = index[column]
        broken = values.isna() | ~values.astype("string").str.contains("::", regex=False).fillna(
            False
        )
        bad = broken if bad is None else bad | broken
    rows = index[bad]
    counts: dict[tuple[str, str], int] = {}
    for tile, date in zip(rows["mgrs_tile"], rows["date"], strict=True):
        key = (str(tile), str(date)[:4])
        counts[key] = counts.get(key, 0) + 1
    return counts


def plan_shards(index, rows_per_shard: int = DEFAULT_ROWS_PER_SHARD) -> list[Shard]:
    """Deterministic shard plan: per split, sample_ids sorted, cut into equal-size chunks.

    Sorting by sample_id (``<tile>_<date>_rXXcYY``) keeps one tile-year's samples
    together, so each shard opens few Zarr stores. Raises on unknown splits or
    duplicate ids, since either would silently corrupt the release.
    """
    if rows_per_shard < 1:
        raise ValueError("rows_per_shard must be >= 1")
    unknown = sorted(set(index["split"]) - set(HF_SPLITS))
    if unknown:
        raise ValueError(f"index has splits that are not published: {unknown}")
    if not index["sample_id"].is_unique:
        raise ValueError("index sample_id is not unique")
    gaps = missing_refs(index)
    if gaps:
        listed = ", ".join(f"{tile}_{year} ({n})" for (tile, year), n in sorted(gaps.items()))
        raise ValueError(
            f"{sum(gaps.values())} member(s) have no store reference, by tile-year: {listed}. "
            "Re-package those tile-years and re-assemble the index before publishing."
        )

    shards: list[Shard] = []
    for split, hf_split in HF_SPLITS.items():
        ids = sorted(str(s) for s in index.loc[index["split"] == split, "sample_id"])
        if not ids:
            continue
        count = math.ceil(len(ids) / rows_per_shard)
        for i in range(count):
            chunk = tuple(ids[i * rows_per_shard : (i + 1) * rows_per_shard])
            shards.append(Shard(hf_split=hf_split, index=i, count=count, sample_ids=chunk))
    return shards


class StoreReader:
    """Reads sample arrays out of the sidecar Zarr stores, caching open stores."""

    def __init__(self, interim: Path) -> None:
        self.interim = Path(interim)
        self._arrays: dict[tuple[str, str], object] = {}
        self._positions: dict[str, dict[str, int]] = {}

    def _open(self, store: str, var: str):
        key = (store, var)
        if key not in self._arrays:
            import zarr

            group = zarr.open_group(str(self.interim / store), mode="r")
            self._arrays[key] = group[var]
            if store not in self._positions:
                ids = [str(s) for s in group["sample"][:]]
                self._positions[store] = {sid: i for i, sid in enumerate(ids)}
        return self._arrays[key]

    def read(self, ref: str, sample_ids: Sequence[str]):
        """Return a stacked array for ``sample_ids`` from the store named by ``ref``."""
        import numpy as np

        store, var = parse_store_ref(ref)
        array = self._open(store, var)
        positions = self._positions[store]
        missing = [s for s in sample_ids if s not in positions]
        if missing:
            raise KeyError(f"{len(missing)} sample(s) not in {store}, e.g. {missing[0]}")
        idx = np.array([positions[s] for s in sample_ids], dtype=np.int64)
        order = np.argsort(idx, kind="stable")
        sorted_idx = idx[order]
        data = array.get_orthogonal_selection((sorted_idx,))
        out = np.empty_like(data)
        out[order] = data
        return out


def read_rows(reader: StoreReader, rows) -> dict[str, object]:
    """Read image/label/meteo for an index slice, preserving the slice's row order."""
    import numpy as np

    n = len(rows)
    image = np.empty((n, *IMAGE_SHAPE), dtype=np.uint16)
    label = np.empty((n, *LABEL_SHAPE), dtype=np.uint8)
    meteo = np.empty((n, *METEO_SHAPE), dtype=np.float32)
    targets = (("image_path", image), ("label_path", label), ("meteo_path", meteo))
    for column, out in targets:
        refs = rows[column].astype(str).to_numpy()
        for ref in sorted(set(refs)):
            pos = np.flatnonzero(refs == ref)
            ids = rows["sample_id"].iloc[pos].astype(str).tolist()
            data = reader.read(ref, ids)
            if data.shape[1:] != out.shape[1:]:
                raise ValueError(f"{ref}: shape {data.shape[1:]} != {out.shape[1:]}")
            out[pos] = data
    return {"image": image, "label": label, "meteo": meteo}


def meta_frame(rows):
    """The published scalar columns for an index slice (derives ``year``)."""
    out = rows.copy()
    out["year"] = out["date"].astype(str).str[:4].astype(int)
    return out[list(META_COLUMNS)].reset_index(drop=True)


def build_table(rows, arrays: dict[str, object]):
    """Assemble one shard as a ``pyarrow.Table`` carrying the HF features metadata."""
    import pyarrow as pa
    from datasets.features.features import numpy_to_pyarrow_listarray

    features = hf_features()
    schema = features.arrow_schema
    meta = meta_frame(rows)
    columns = {}
    for name in schema.names:
        arrow_type = schema.field(name).type
        if name in arrays:
            storage = numpy_to_pyarrow_listarray(arrays[name])
            columns[name] = pa.ExtensionArray.from_storage(arrow_type, storage)
        else:
            columns[name] = pa.array(meta[name].tolist(), type=arrow_type)
    return pa.Table.from_pydict(columns, schema=schema)


def shard_is_complete(path: Path, shard: Shard) -> bool:
    """True if ``path`` exists, opens, and holds exactly the shard's sample_ids."""
    import pyarrow.parquet as pq

    if not path.exists():
        return False
    try:
        ids = pq.read_table(path, columns=["sample_id"]).column("sample_id").to_pylist()
    except Exception:  # unreadable / truncated file -> rebuild it
        return False
    return tuple(ids) == shard.sample_ids


def write_shard(
    index,
    shard: Shard,
    reader: StoreReader,
    out_dir: Path,
    *,
    row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
) -> Path:
    """Build and atomically write one shard (``.part`` then rename)."""
    import pyarrow.parquet as pq

    rows = index.set_index("sample_id", drop=False).loc[list(shard.sample_ids)]
    arrays = read_rows(reader, rows)
    table = build_table(rows, arrays)
    path = Path(out_dir) / shard.relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".parquet.part")
    pq.write_table(table, part, compression="zstd", row_group_size=row_group_size)
    part.replace(path)
    return path


def column_to_numpy(column, shape: Sequence[int], dtype: str):
    """Decode a nested-list (or HF ArrayND extension) Parquet column to one ndarray."""
    import numpy as np
    import pyarrow as pa

    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    for _ in shape:
        array = array.flatten()
    values = array.to_numpy(zero_copy_only=False)
    return np.asarray(values, dtype=dtype).reshape(-1, *shape)


ARRAY_SPECS: dict[str, tuple[tuple[int, ...], str]] = {
    "image": (IMAGE_SHAPE, "uint16"),
    "label": (LABEL_SHAPE, "uint8"),
    "meteo": (METEO_SHAPE, "float32"),
}


def spot_check(path: Path, reader: StoreReader, index, sample_ids: Iterable[str]) -> list[str]:
    """Compare published arrays with the source stores; return mismatching sample_ids."""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    wanted = list(sample_ids)
    table = pq.read_table(path)
    table = table.filter(pc.is_in(table.column("sample_id"), value_set=pa_strings(wanted)))
    published_ids = table.column("sample_id").to_pylist()
    rows = index.set_index("sample_id", drop=False).loc[published_ids]
    source = read_rows(reader, rows)
    bad = [s for s in wanted if s not in set(published_ids)]
    for name, (shape, dtype) in ARRAY_SPECS.items():
        got = column_to_numpy(table.column(name), shape, dtype)
        for i, sid in enumerate(published_ids):
            same = np.array_equal(got[i], source[name][i], equal_nan=name == "meteo")
            if not same and sid not in bad:
                bad.append(sid)
    return bad


def pa_strings(values: Sequence[str]):
    import pyarrow as pa

    return pa.array([str(v) for v in values], type=pa.string())


def readme_yaml(shards: Sequence[Shard], *, license_id: str = "cc-by-4.0") -> str:
    """YAML front matter for the dataset card: licence, task tags and split files."""
    present = {s.hf_split for s in shards}
    splits = [
        f"      - split: {hf}\n        path: data/{hf}-*.parquet"
        for hf in HF_SPLITS.values()
        if hf in present
    ]
    n = sum(len(s.sample_ids) for s in shards)
    size = "10K<n<100K" if 10_000 <= n < 100_000 else ("1K<n<10K" if n < 10_000 else "100K<n<1M")
    return (
        "---\n"
        f"license: {license_id}\n"
        "pretty_name: Nile-Compound 2017-2024\n"
        "task_categories:\n  - image-segmentation\n"
        "tags:\n  - climate\n  - remote-sensing\n  - earth-observation\n  - drought\n"
        "  - heatwave\n  - compound-extremes\n  - hls\n  - era5\n  - multimodal\n"
        f"size_categories:\n  - {size}\n"
        "configs:\n  - config_name: default\n    data_files:\n" + "\n".join(splits) + "\n---\n"
    )


def split_counts(shards: Sequence[Shard]) -> dict[str, int]:
    """Rows per HF split in a shard plan."""
    return {
        hf: sum(len(s.sample_ids) for s in shards if s.hf_split == hf) for hf in HF_SPLITS.values()
    }


def manifest(shards: Sequence[Shard], index) -> dict:
    """Machine-readable release manifest written next to the shards."""
    counts = split_counts(shards)
    return {
        "repo_id": REPO_ID,
        "version": DATASET_VERSION,
        "n_rows": int(sum(counts.values())),
        "split_counts": counts,
        "temporal_split_counts": {
            str(k): int(v) for k, v in index["temporal_split"].value_counts().sort_index().items()
        },
        "year_counts": {
            str(k): int(v)
            for k, v in index["date"].astype(str).str[:4].value_counts().sort_index().items()
        },
        "shards": [{"path": s.relpath, "rows": len(s.sample_ids)} for s in shards],
        "image": {"shape": list(IMAGE_SHAPE), "dtype": "uint16", "bands": list(BANDS)},
        "label": {"shape": list(LABEL_SHAPE), "dtype": "uint8", "classes": 4, "nodata": 255},
        "meteo": {"shape": list(METEO_SHAPE), "dtype": "float32", "channels": list(METEO_CHANNELS)},
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
