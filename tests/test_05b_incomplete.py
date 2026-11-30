"""05b must NOT report a tile as done when most of its dates were unreadable.

During a 2017 LP DAAC outage, T34SFG lost 15 of 19 dates, wrote nothing new, exited
0, and was recorded in the tiling manifest as done - so no later pass would retry
it. These tests drive the real ``main`` loop on a synthetic 4-date tile and check:
too many unreadable dates -> exit 3 (still keeping what WAS read); few or none ->
exit 0; and the env-var override for tiles whose files are permanently broken.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TILE_SCRIPT = REPO_ROOT / "scripts" / "data" / "05b_tile.py"

SIDE = 448  # 2 x 2 patches of 224 per date
DATES = [date(2017, 3, 17), date(2017, 4, 16), date(2017, 5, 11), date(2017, 6, 5)]


def _load_05b() -> Any:
    spec = importlib.util.spec_from_file_location("tile_05b_incomplete", TILE_SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["tile_05b_incomplete"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tile_05b() -> Any:
    return _load_05b()


def _red_grid() -> Any:
    import rioxarray  # noqa: F401
    import xarray as xr

    xs = 300_000.0 + 30.0 * np.arange(SIDE) + 15.0
    ys = 3_400_000.0 - 30.0 * np.arange(SIDE) - 15.0
    da = xr.DataArray(
        np.full((1, SIDE, SIDE), 1000, dtype=np.int16),
        dims=("band", "y", "x"),
        coords={"band": [1], "y": ys, "x": xs},
    )
    return da.rio.write_crs("EPSG:32636")


def _run(
    tile_05b: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    n_unreadable: int,
    env: dict[str, str] | None = None,
) -> Any:
    """Tile 4 dates; the first ``n_unreadable`` fail to open (as in the outage)."""
    from typer.testing import CliRunner

    from nilevit.hls_bands import BAND_NAMES

    scenes = {
        d: ("S30", {b: f"fake://{d}/{b}" for b in BAND_NAMES}, f"fake://{d}/Fmask") for d in DATES
    }
    broken = {f"fake://{d}/red" for d in DATES[:n_unreadable]}

    def _open(src: str, **_kwargs: Any) -> Any:
        if src in broken:
            raise RuntimeError(f"failed to open after 5 attempts: {src}")
        return _red_grid()

    def _read(src: str, **_kwargs: Any) -> np.ndarray:
        if src.endswith("/Fmask"):
            return np.zeros((SIDE, SIDE), dtype=np.uint8)
        return np.full((SIDE, SIDE), 1000, dtype=np.int16)

    monkeypatch.setattr(tile_05b, "_resolve_scenes", lambda *_a, **_k: scenes)
    monkeypatch.setattr(tile_05b, "open_raster_with_retry", _open)
    monkeypatch.setattr(tile_05b, "read_band_with_retry", _read)
    monkeypatch.delenv("NILEVIT_MAX_UNREADABLE", raising=False)

    return CliRunner().invoke(
        tile_05b.app,
        [
            "--tile",
            "T34SFG",
            "--year",
            "2017",
            "--source",
            "stac",
            "--catalog",
            "cmr",
            "--all-dates",
            "--output-dir",
            str(tmp_path),
        ],
        env=env,
    )


def _rows(tmp_path: Path) -> int:
    import geopandas as gpd

    parquet = tmp_path / "tiles_T34SFG_2017.parquet"
    return len(gpd.read_parquet(parquet)) if parquet.exists() else 0


def test_mostly_unreadable_tile_is_not_done(
    tile_05b: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """3 of 4 dates unreadable (75%) -> exit 3, but the readable date is kept."""
    result = _run(tile_05b, monkeypatch, tmp_path, n_unreadable=3)

    assert result.exit_code == tile_05b.EXIT_INCOMPLETE, result.output
    assert "INCOMPLETE" in result.output
    assert _rows(tmp_path) == 4  # the one good date's 4 patches were still written


def test_retry_after_recovery_completes_and_keeps_progress(
    tile_05b: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The point of failing: the next pass fills the gaps without duplicating."""
    _run(tile_05b, monkeypatch, tmp_path, n_unreadable=3)

    result = _run(tile_05b, monkeypatch, tmp_path, n_unreadable=0)

    assert result.exit_code == 0, result.output
    assert "4 skipped (dup)" in result.output
    assert _rows(tmp_path) == 16  # 4 dates x 4 patches, no duplicates


def test_one_bad_date_in_four_is_still_done(
    tile_05b: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """25% is the ceiling, not a trigger: ordinary one-off failures still pass."""
    result = _run(tile_05b, monkeypatch, tmp_path, n_unreadable=1)

    assert result.exit_code == 0, result.output
    assert "INCOMPLETE" not in result.output


def test_clean_tile_is_done(tile_05b: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result = _run(tile_05b, monkeypatch, tmp_path, n_unreadable=0)

    assert result.exit_code == 0, result.output
    assert _rows(tmp_path) == 16


def test_env_var_accepts_a_permanently_broken_tile(
    tile_05b: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Override path for files that are broken at the source and will never read."""
    result = _run(
        tile_05b,
        monkeypatch,
        tmp_path,
        n_unreadable=3,
        env={"NILEVIT_MAX_UNREADABLE": "1.0"},
    )

    assert result.exit_code == 0, result.output
    assert "INCOMPLETE" not in result.output
