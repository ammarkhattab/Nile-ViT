"""M6 data layer: image decoding, normalisation, augmentation and split protocols,
on a tiny local release written with the M5 publisher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nilevit import hf_publish as hp
from nilevit.data import nile_compound as nc

N = 12


def _index() -> pd.DataFrame:
    rows = []
    spatial = ["train"] * 6 + ["val"] * 3 + ["test"] * 3
    years = [2017, 2020, 2022, 2023, 2024, 2021, 2019, 2023, 2024, 2018, 2023, 2024]
    temporal = {2023: "test", 2024: "ood_time"}
    for i in range(N):
        y = years[i]
        rows.append(
            {
                "sample_id": f"T36RUU_{y}-06-{i + 1:02d}_r00c{i:02d}",
                "mgrs_tile": "T36RUU",
                "date": f"{y}-06-{i + 1:02d}",
                "label_date": f"{y}-06-01",
                "sensor": "S30",
                "region": "delta",
                "split": spatial[i],
                "temporal_split": temporal.get(y, "train"),
                "center_lon": 30.0,
                "center_lat": 31.0,
                "row": 0,
                "col": i,
                "cloud_pct": 0.0,
                "valid_pct": 1.0,
                "label_valid_pct": 1.0,
                "meteo_coverage": 1.0,
            }
        )
    return pd.DataFrame(rows)


def _arrays() -> dict[str, np.ndarray]:
    image = np.zeros((N, 6, 224, 224), dtype=np.int16)
    for i in range(N):
        image[i] = (np.arange(6)[:, None, None] + 1) * 1000 + i
    image[0, :, 0, 0] = nc.HLS_FILL  # fill in every band
    image[0, 2, 0, 1] = -12  # a genuine small negative
    label = np.tile((np.arange(N) % 4).astype(np.uint8)[:, None, None], (1, 224, 224))
    label[:, 0, :3] = 255
    label[1, 10, 20] = 3  # an asymmetric marker to follow through augmentation
    meteo = np.full((N, 90, 7), 300.0, dtype=np.float32)
    meteo[0, :5, 1] = np.nan
    return {"image": image.view(np.uint16), "label": label, "meteo": meteo}


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    import pyarrow.parquet as pq

    out = tmp_path_factory.mktemp("release")
    df = _index()
    arrays = _arrays()
    shards = hp.plan_shards(
        df.assign(
            image_path="x.zarr::image", label_path="x.zarr::label", meteo_path="x.zarr::meteo"
        )
    )
    for shard in shards:
        sel = df.set_index("sample_id", drop=False).loc[list(shard.sample_ids)]
        pos = [int(np.flatnonzero(df["sample_id"] == s)[0]) for s in shard.sample_ids]
        table = hp.build_table(sel, {k: v[pos] for k, v in arrays.items()})
        path = out / shard.relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
    (out / "README.md").write_text(hp.readme_yaml(shards), encoding="utf-8")
    return out


def test_decode_image_recovers_int16() -> None:
    raw = np.array([[[[-9999, 1200], [-12, 30000]]]] * 1, dtype=np.int16)
    raw = np.repeat(raw, 6, axis=1).view(np.uint16)
    assert raw.max() > 32767  # wrapped as stored in the release
    refl, valid = nc.decode_image(raw)
    assert refl[0, 0, 1, 0] == -12.0 and refl[0, 0, 1, 1] == 30000.0
    assert valid.tolist() == [[[False, True], [True, True]]]


def test_normalise_image_zeroes_invalid() -> None:
    refl = np.full((6, 2, 2), 1087.0, dtype=np.float32)
    refl[:, 0, 0] = -9999
    valid = np.array([[False, True], [True, True]])
    out = nc.normalise_image(refl, valid, nc.PRITHVI_NORM)
    assert out[0, 0, 0] == 0.0 and out[0, 1, 1] == pytest.approx(0.0)
    assert out[1, 1, 1] == pytest.approx((1087 - 1342) / 2179)


def test_meteo_norm_file(tmp_path: Path) -> None:
    import json

    stats = {c: {"mean": float(i), "std": 2.0} for i, c in enumerate(hp.METEO_CHANNELS)}
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"channels": list(hp.METEO_CHANNELS), "stats": stats}))
    norm = nc.load_meteo_norm(path)
    met = np.ones((90, 7), dtype=np.float32)
    met[0, 0] = np.nan
    out, finite = nc.normalise_meteo(met, norm)
    assert out[1, 3] == pytest.approx((1 - 3) / 2) and out[0, 0] == 0 and not finite[0, 0]
    bad = {"channels": list(reversed(hp.METEO_CHANNELS)), "stats": stats}
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="channel order"):
        nc.load_meteo_norm(path)


def test_augment_is_joint_and_deterministic() -> None:
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    image = np.zeros((6, 8, 8), dtype=np.float32)
    image[:, 1, 2] = 1.0
    label = np.zeros((8, 8), dtype=np.int64)
    label[1, 2] = 3
    valid = np.ones((8, 8), dtype=bool)
    valid[1, 2] = False
    a = nc.augment(image, label, valid, rng_a)
    b = nc.augment(image, label, valid, rng_b)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    img, lab, val = a
    (y, x) = np.argwhere(lab == 3)[0]
    assert img[0, y, x] > 0.9 and not val[y, x]  # moved together
    assert img[:, y, x].min() >= 0.95 and img[:, y, x].max() <= 1.05


@pytest.mark.parametrize(
    ("protocol", "split", "expected"),
    [
        ("spatial", "train", 6),
        ("spatial", "validation", 3),
        ("spatial", "test", 3),
        ("temporal", "train", 5),  # 2017-2022, not spatial val
        ("temporal", "validation", 1),  # 2019 in a val cell
        ("temporal", "test", 3),
        ("temporal", "ood_time", 3),
    ],
)
def test_split_protocols(release: Path, protocol: str, split: str, expected: int) -> None:
    ds = nc.NileCompound(release, split, protocol=protocol)
    assert len(ds) == expected
    years = {ds[i]["year"] for i in range(len(ds))}
    if protocol == "temporal":
        assert (
            years
            <= {
                "train": set(range(2017, 2023)),
                "validation": set(range(2017, 2023)),
                "test": {2023},
                "ood_time": {2024},
            }[split]
        )


def test_bad_split_names(release: Path) -> None:
    with pytest.raises(ValueError):
        nc.NileCompound(release, "ood_time", protocol="spatial")
    with pytest.raises(ValueError):
        nc.NileCompound(release, "train", protocol="random")


def test_items_and_batches(release: Path) -> None:
    ds = nc.NileCompound(release, "train")
    batch = ds.__getitems__(list(range(len(ds))))
    first = next(b for b in batch if b["sample_id"].endswith("r00c00"))
    assert first["image"].shape == (6, 224, 224) and first["image"].dtype == np.float32
    assert not first["image_valid"][0, 0] and first["image"][:, 0, 0].tolist() == [0.0] * 6
    assert first["label"].dtype == np.int64 and first["label"][0, 0] == nc.IGNORE_INDEX
    assert first["meteo"].shape == (90, 7) and not first["meteo_valid"][0, 1]
    assert np.isfinite(first["meteo"]).all()
    expected = (2000 + 0 - nc.PRITHVI_MEAN[1]) / nc.PRITHVI_STD[1]
    assert first["image"][1, 5, 5] == pytest.approx(expected)


def test_meteo_only_skips_imagery(release: Path) -> None:
    full = nc.NileCompound(release, "train")
    lean = nc.NileCompound(release, "train", with_image=False)
    assert "image" not in lean.data.column_names
    a, b = full[0], lean[0]
    assert b["image"].size == 0 and b["image_valid"].size == 0
    assert np.array_equal(a["label"], b["label"]) and np.array_equal(a["meteo"], b["meteo"])
    with pytest.raises(ValueError, match="needs the image"):
        nc.NileCompound(release, "train", with_image=False, train_augment=True)


def test_augmentation_changes_with_epoch(release: Path) -> None:
    ds = nc.NileCompound(release, "train", train_augment=True)
    i = next(j for j in range(len(ds)) if ds[j]["sample_id"].endswith("r00c01"))
    draws = []
    for epoch in range(6):
        ds.set_epoch(epoch)
        draws.append(tuple(np.argwhere(ds[i]["label"] == 3)[0]))
    ds.set_epoch(0)
    assert tuple(np.argwhere(ds[i]["label"] == 3)[0]) == draws[0]
    assert len(set(draws)) > 1


def test_torch_dataloader(release: Path) -> None:
    torch = pytest.importorskip("torch")
    ds = nc.NileCompound(release, "test")
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))
    assert batch["image"].shape == (2, 6, 224, 224) and batch["label"].dtype == torch.int64


def test_image_band_stats(release: Path) -> None:
    ds = nc.NileCompound(release, "train")
    norm = nc.image_band_stats(ds, max_samples=100)
    assert len(norm.mean) == 6 and all(s >= 0 for s in norm.std)
    assert 1000 < norm.mean[0] < 1100 and 6000 < norm.mean[5] < 6100
