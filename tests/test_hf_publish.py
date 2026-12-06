"""M5 Hugging Face packaging: shard plan, store reads, Parquet round-trip, CLI.

Synthetic sidecar stores mirror the real M4 layout: the image store holds every
tiled sample (members, buffer and out-of-ROI), the label/meteo stores only the
packaged ones, in a different order. Published rows must still line up by sample_id.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from nilevit import hf_publish as hp

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "data" / "08_publish_hf_dataset.py"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("publish_hf_dataset", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["publish_hf_dataset"] = module
    spec.loader.exec_module(module)
    return module


def _value(sid: str, salt: int) -> int:
    return (sum(map(ord, sid)) * 31 + salt) % 9973


def _image(sid: str) -> np.ndarray:
    base = _value(sid, 1)
    return (np.arange(6 * 224 * 224, dtype=np.uint32).reshape(6, 224, 224) + base).astype(np.uint16)


def _label(sid: str) -> np.ndarray:
    lab = np.full((224, 224), _value(sid, 2) % 4, dtype=np.uint8)
    lab[0, :5] = 255
    return lab


def _meteo(sid: str) -> np.ndarray:
    met = np.full((90, 7), float(_value(sid, 3)), dtype=np.float32)
    met[:, 2] = np.nan
    return met


def _write_store(path: Path, var: str, ids: list[str], data: np.ndarray, chunk0: int) -> None:
    import zarr

    group = zarr.open_group(str(path), mode="w")
    group.create_dataset("sample", data=np.array(ids, dtype="<U24"), chunks=(max(1, len(ids)),))
    group.create_dataset(var, data=data, chunks=(chunk0, *data.shape[1:]))


def _make_tile(interim: Path, tile: str, year: int, members: list[str], extra: list[str]) -> None:
    every = sorted(members + extra)
    _write_store(
        interim / f"tiles_{tile}_{year}.zarr",
        "image",
        every,
        np.stack([_image(s) for s in every]),
        1,
    )
    packaged = list(reversed(members))  # different order from the image store
    _write_store(
        interim / f"tiles_{tile}_{year}_labels.zarr",
        "label",
        packaged,
        np.stack([_label(s) for s in packaged]),
        3,
    )
    _write_store(
        interim / f"tiles_{tile}_{year}_meteo.zarr",
        "meteo",
        packaged,
        np.stack([_meteo(s) for s in packaged]),
        len(packaged),
    )


def _rows(tile: str, year: int, ids: list[str], splits: list[str]) -> list[dict]:
    rows = []
    for i, (sid, split) in enumerate(zip(ids, splits, strict=True)):
        date = sid.split("_")[1]
        rows.append(
            {
                "sample_id": sid,
                "mgrs_tile": tile,
                "date": date,
                "row": i,
                "col": 3,
                "center_lon": 30.0 + i / 100,
                "center_lat": 31.0,
                "region": "delta",
                "cloud_pct": 0.0,
                "valid_pct": 1.0,
                "sensor": "S30",
                "label_path": f"tiles_{tile}_{year}_labels.zarr::label",
                "split": split,
                "label_valid_pct": 0.9,
                "label_date": date,
                "meteo_path": f"tiles_{tile}_{year}_meteo.zarr::meteo",
                "meteo_coverage": 1.0,
                "image_path": f"tiles_{tile}_{year}.zarr::image",
                "temporal_split": "train" if year < 2023 else "test",
            }
        )
    return rows


@pytest.fixture
def release(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    interim = tmp_path / "interim"
    a = [f"T36RUU_2020-0{m}-15_r0{m}c03" for m in range(1, 8)]
    b = [f"T36SXA_2023-0{m}-01_r1{m}c05" for m in range(1, 6)]
    _make_tile(interim, "T36RUU", 2020, a, ["T36RUU_2020-01-15_r99c99"])
    _make_tile(interim, "T36SXA", 2023, b, ["T36SXA_2023-09-01_r00c00", "T36SXA_2023-09-02_r00c01"])
    rows = _rows("T36RUU", 2020, a, ["train"] * 4 + ["val"] * 2 + ["test"]) + _rows(
        "T36SXA", 2023, b, ["train", "train", "val", "test", "test"]
    )
    return interim, pd.DataFrame(rows)


def test_parse_store_ref() -> None:
    assert hp.parse_store_ref("tiles_T1_2017.zarr::image") == ("tiles_T1_2017.zarr", "image")
    with pytest.raises(ValueError):
        hp.parse_store_ref("tiles_T1_2017.zarr")


def test_plan_is_deterministic_and_complete(release) -> None:
    _, df = release
    shards = hp.plan_shards(df, rows_per_shard=3)
    assert shards == hp.plan_shards(df.sample(frac=1, random_state=0), rows_per_shard=3)
    ids = [s for sh in shards for s in sh.sample_ids]
    assert sorted(ids) == sorted(df["sample_id"]) and len(ids) == len(set(ids))
    train = [s for s in shards if s.hf_split == "train"]
    assert [s.relpath for s in train] == [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ]
    assert {s.hf_split for s in shards} == {"train", "validation", "test"}


def test_plan_rejects_buffer_and_duplicates(release) -> None:
    _, df = release
    with pytest.raises(ValueError, match="not published"):
        hp.plan_shards(df.assign(split=["buffer", *list(df["split"][1:])]))
    with pytest.raises(ValueError, match="unique"):
        hp.plan_shards(pd.concat([df, df.iloc[:1]]))


def test_plan_rejects_missing_store_refs(release) -> None:
    """Regression: 449 members of eight 2022 tile-years had meteo_path NaN in the M4 index
    (their labelled parquet was rewritten after meteo ran). The build crashed mid-way with
    a TypeError; the plan must refuse up front and name the tile-years."""
    _, df = release
    df = df.copy()
    df.loc[df["mgrs_tile"] == "T36SXA", "meteo_path"] = np.nan
    df.loc[0, "label_path"] = "tiles_T36RUU_2020_labels.zarr"  # no '::variable'
    assert hp.missing_refs(df) == {("T36SXA", "2023"): 5, ("T36RUU", "2020"): 1}
    with pytest.raises(ValueError, match=r"6 member\(s\).*T36RUU_2020 \(1\), T36SXA_2023 \(5\)"):
        hp.plan_shards(df)


def test_read_rows_aligns_by_sample_id(release) -> None:
    interim, df = release
    rows = df.iloc[[8, 0, 3, 11]]
    arrays = hp.read_rows(hp.StoreReader(interim), rows)
    for i, sid in enumerate(rows["sample_id"]):
        assert np.array_equal(arrays["image"][i], _image(sid))
        assert np.array_equal(arrays["label"][i], _label(sid))
        assert np.array_equal(arrays["meteo"][i], _meteo(sid), equal_nan=True)


def test_read_rows_missing_sample_raises(release) -> None:
    interim, df = release
    bad = df.iloc[:1].assign(sample_id="T36RUU_2020-12-31_r00c00")
    with pytest.raises(KeyError):
        hp.read_rows(hp.StoreReader(interim), bad)


def test_shard_round_trip_through_load_dataset(release, tmp_path: Path) -> None:
    import datasets

    interim, df = release
    shards = hp.plan_shards(df, rows_per_shard=4)
    reader = hp.StoreReader(interim)
    out = tmp_path / "hf"
    for shard in shards:
        hp.write_shard(df, shard, reader, out, row_group_size=2)
        assert hp.shard_is_complete(out / shard.relpath, shard)
    (out / "README.md").write_text(hp.readme_yaml(shards), encoding="utf-8")

    ds = datasets.load_dataset(str(out))
    assert {k: len(v) for k, v in ds.items()} == {"train": 6, "validation": 3, "test": 3}
    assert ds["train"].features == hp.hf_features()
    row = ds["test"].with_format("numpy")[0]
    sid = row["sample_id"]
    assert np.array_equal(row["image"].astype(np.uint16), _image(sid))
    assert np.array_equal(row["label"].astype(np.uint8), _label(sid))
    assert np.array_equal(row["meteo"], _meteo(sid), equal_nan=True)
    assert row["year"] == int(sid.split("_")[1][:4])

    for shard in shards:
        assert hp.spot_check(out / shard.relpath, reader, df, shard.sample_ids) == []


def test_spot_check_catches_corruption(release, tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    interim, df = release
    shard = hp.plan_shards(df, rows_per_shard=100)[0]
    reader = hp.StoreReader(interim)
    path = hp.write_shard(df, shard, reader, tmp_path)
    # Swap two rows' sample_ids: arrays now sit under the wrong id.
    table = pq.read_table(path)
    ids = table.column("sample_id").to_pylist()
    ids[0], ids[1] = ids[1], ids[0]
    idx = table.schema.get_field_index("sample_id")
    import pyarrow as pa

    pq.write_table(table.set_column(idx, "sample_id", pa.array(ids)), path)
    bad = hp.spot_check(path, reader, df, shard.sample_ids)
    assert set(bad) == {ids[0], ids[1]}
    assert not hp.shard_is_complete(path, shard)


def test_incomplete_shard_detected(release, tmp_path: Path) -> None:
    _, df = release
    shard = hp.plan_shards(df)[0]
    path = tmp_path / shard.relpath
    path.parent.mkdir(parents=True)
    path.write_bytes(b"PAR1 truncated")
    assert not hp.shard_is_complete(path, shard)
    assert not hp.shard_is_complete(tmp_path / "nope.parquet", shard)


def test_readme_yaml_lists_splits(release) -> None:
    _, df = release
    text = hp.readme_yaml(hp.plan_shards(df))
    assert text.startswith("---\nlicense: cc-by-4.0\n") and text.endswith("---\n")
    for split in ("train", "validation", "test"):
        assert f"split: {split}\n        path: data/{split}-*.parquet" in text


def test_cli_build_verify_and_resume(release, tmp_path: Path, monkeypatch) -> None:
    from typer.testing import CliRunner

    interim, df = release
    index = tmp_path / "dataset_v1.parquet"
    df.to_parquet(index)
    card = tmp_path / "DATA_CARD.md"
    card.write_text("---\nold: front\n---\n# Card body\n", encoding="utf-8")
    out = tmp_path / "hf"
    monkeypatch.chdir(tmp_path)  # RELEASE_FILES are repo-relative; none exist here
    mod = _load_script()
    runner = CliRunner()
    common = ["--index", str(index), "--interim", str(interim), "--out", str(out)]

    res = runner.invoke(mod.app, ["build", *common, "--card", str(card), "--rows-per-shard", "4"])
    assert res.exit_code == 0, res.output
    assert "3 written" not in res.output and "12 rows" in res.output
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.count("---\n") == 2 and "# Card body" in readme and "old: front" not in readme
    assert (out / "manifest.json").exists()

    res = runner.invoke(mod.app, ["build", *common, "--card", str(card), "--rows-per-shard", "4"])
    assert res.exit_code == 0 and "0 written" in res.output, res.output

    res = runner.invoke(mod.app, ["verify", *common, "--rows-per-shard", "4"])
    assert res.exit_code == 0, res.output
    assert "verify: PASS" in res.output

    # A different shard size leaves stray files: build refuses, verify fails.
    res = runner.invoke(mod.app, ["build", *common, "--rows-per-shard", "2"])
    assert res.exit_code == 2, res.output
    res = runner.invoke(mod.app, ["verify", *common, "--rows-per-shard", "2"])
    assert res.exit_code == 1 and "FAIL" in res.output
