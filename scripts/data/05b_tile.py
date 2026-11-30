"""Script 05b - tile HLS imagery into 224x224 patches (Zarr + GeoParquet).

The second half of the gridding stage. It takes one HLS granule (6 Prithvi bands
on the native UTM 30 m grid) and cuts it into non-overlapping 224x224 patches,
writing:
  - the imagery cube to a Zarr store: image[sample, band, y, x], uint16
  - one metadata row per patch to a GeoParquet index (sample_id, tile, center
    lon/lat, date, region, cloud_pct, valid_pct, patch row/col)

This is the SPATIAL tiling primitive. The temporal T=3 cube (t-30d, t, t+15d
from PRD 4.3) is assembled later by stacking per-date patches that share a
(tile, row, col) - which needs the surrounding-month data (B1) anyway. Building
the per-date tiler first keeps it testable on the August data we have.

Bands written, in order (PRD 4.3): blue, green, red, nir_narrow, swir1, swir2.
S30 and L30 map these to different band codes; both are handled.

Quality flags
-------------
  cloud_pct : fraction of patch pixels flagged cloud/shadow/adjacent in Fmask
  valid_pct : fraction of patch pixels with valid (non-fill) reflectance
Patches below --min-valid are dropped (too much missing data).

Usage
-----
Preview the patch grid for one date, write nothing:
  uv run python scripts/data/05b_tile.py --tile T36RUU --date 2023-08-01 --dry-run

Tile one date:
  uv run python scripts/data/05b_tile.py --tile T36RUU --date 2023-08-01

Tile every available HLS date for the tile/year:
  uv run python scripts/data/05b_tile.py --tile T36RUU --all-dates

Output
------
  <repo>/data/interim/tiles_<tile>_<year>.zarr      (image cube)
  <repo>/data/interim/tiles_<tile>_<year>.parquet   (metadata index)
"""

# typer's standard pattern uses function calls in argument defaults.
# ruff: noqa: B008

from __future__ import annotations

import contextlib
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

with contextlib.suppress(ImportError):
    import nilevit  # noqa: F401

# Band constants + STAC helpers live in nilevit/ (shared with the streaming path).
from nilevit.hls_bands import (
    BAND_NAMES,
    FMASK_CLOUD_BITS,
    FMASK_FILL,
    HLS_BAND_MAP,
    HLS_FILL,
)
from nilevit.select import DEFAULT_KEEP_PROB, decide_patch

app = typer.Typer(
    add_completion=False,
    help="Tile HLS imagery into 224x224 patches -> Zarr + GeoParquet (Script 05b).",
)
console = Console()


PATCH = 224

# Exit code for "ran, but too many dates were unreadable to call this tile done".
# Any non-zero exit keeps the (tile, year) out of tile_dataset's manifest, so the next
# pass retries it; samples already written are kept and skipped on retry.
EXIT_INCOMPLETE = 3
DEFAULT_MAX_UNREADABLE = 0.25


def is_colab() -> bool:
    """Return True if running inside a Google Colab kernel."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def default_data_root() -> Path:
    """Repo data/ dir locally; /content/data on Colab."""
    if is_colab():
        return Path("/content/data")
    return Path(__file__).resolve().parents[2] / "data"


def doy_to_date(year: int, doy: int) -> date:
    """(year, day-of-year) -> date. DOY is 1-based."""
    return date(year, 1, 1) + timedelta(days=doy - 1)


def hls_sensor_from_name(name: str) -> str | None:
    """'HLS.S30...' -> 'S30'; 'HLS.L30...' -> 'L30'; else None."""
    m = re.search(r"HLS\.(S30|L30)\.", name)
    return m.group(1) if m else None


def hls_date_from_name(name: str) -> date | None:
    """Parse acquisition date from the YYYYDDD token in an HLS filename."""
    m = re.search(r"\.(\d{4})(\d{3})T\d+", name)
    if not m:
        return None
    year, doy = int(m.group(1)), int(m.group(2))
    if not (1 <= doy <= 366):
        return None
    return doy_to_date(year, doy)


def patch_grid(height: int, width: int, patch: int = PATCH) -> list[tuple[int, int, int, int]]:
    """Non-overlapping patch origins as (row, col, y0, x0). Edge remainder dropped."""
    rows, cols = height // patch, width // patch
    return [(r, c, r * patch, c * patch) for r in range(rows) for c in range(cols)]


def make_sample_id(tile: str, d: date, row: int, col: int) -> str:
    """e.g. 'T36RUU_2023-08-01_r05c08'."""
    return f"{tile}_{d.isoformat()}_r{row:02d}c{col:02d}"


def classify_region(lon: float, lat: float) -> str:
    """Map a center coordinate to a PRD 4.1 sub-region label.

    Priority: delta core, then north coast, else Eastern-Med shelf.
    """
    if 29.5 <= lon <= 32.5 and 30.5 <= lat <= 31.5:
        return "delta"
    if 25.0 <= lon <= 35.0 and 31.0 <= lat <= 32.0:
        return "n_coast"
    return "em_shelf"


def cloud_fraction(fmask_patch) -> float:
    """Fraction of observed pixels flagged cloud/shadow/adjacent.

    Pixels equal to FMASK_FILL are treated as unobserved and excluded from the
    denominator. Returns 1.0 if the patch is entirely unobserved.
    """
    import numpy as np

    arr = np.asarray(fmask_patch)
    observed = arr != FMASK_FILL
    n_obs = int(observed.sum())
    if n_obs == 0:
        return 1.0
    cloudy = (arr & FMASK_CLOUD_BITS) != 0
    return float((cloudy & observed).sum()) / n_obs


def valid_fraction(red_patch, fill: int = HLS_FILL) -> float:
    """Fraction of patch pixels with a valid (non-fill, finite) reflectance."""
    import numpy as np

    arr = np.asarray(red_patch)
    finite = np.isfinite(arr)
    valid = finite & (arr != fill)
    return float(valid.sum()) / arr.size


def find_hls_b04(hls_dir: Path, want_date: date | None) -> tuple[Path, date, str] | None:
    """Find an HLS B04 (red) file; the granule prefix yields the other bands."""
    cands: list[tuple[date, str, Path]] = []
    for p in sorted(hls_dir.glob("*.B04.tif")):
        d, s = hls_date_from_name(p.name), hls_sensor_from_name(p.name)
        if d and s:
            cands.append((d, s, p))
    if not cands:
        return None
    if want_date is not None:
        for d, s, p in cands:
            if d == want_date:
                return p, d, s
        return None
    d, s, p = cands[0]
    return p, d, s


def band_path(b04_path: Path, band_code: str) -> Path:
    """Derive a sibling band file path from the B04 path by code substitution."""
    return b04_path.with_name(b04_path.name.replace(".B04.", f".{band_code}."))


# A "scene" normalises either source to: (sensor, {band_name: source_str},
# fmask_source_or_None). A source string is a local path (disk) or a signed COG
# href (stac); rioxarray.open_rasterio reads either identically.
Scene = tuple[str, dict[str, str], "str | None"]


def _disk_scenes(hls_dir: Path) -> dict[date, Scene]:
    """Enumerate on-disk HLS dates -> band file paths (Fmask optional)."""
    scenes: dict[date, Scene] = {}
    for p in sorted(hls_dir.glob("*.B04.tif")):
        d, sensor = hls_date_from_name(p.name), hls_sensor_from_name(p.name)
        if not (d and sensor):
            continue
        codes = HLS_BAND_MAP[sensor]
        srcs = {n: str(band_path(p, codes[n])) for n in BAND_NAMES}
        fmask_p = band_path(p, "Fmask")
        scenes[d] = (sensor, srcs, str(fmask_p) if fmask_p.exists() else None)
    return scenes


def _stac_scenes(
    tile: str,
    year: int,
    want_date: date | None,
    cloud_max: float,
    composite_dates: list[str] | None = None,
    catalog_name: str | None = None,
) -> dict[date, Scene]:
    """Search STAC -> per-date band hrefs (§10.3 streaming; no download).

    The catalog defaults to whichever hosts the year: Planetary Computer for 2020+,
    NASA CMR / LP DAAC for earlier years (PC's HLS collections start 2020). Pass
    ``catalog_name`` to override.

    When ``composite_dates`` is given, applies the D7 temporal rule: one least-cloudy
    scene per MODIS-composite window instead of every acquisition.
    """
    from nilevit.hls_stac import (
        catalog_for_year,
        hrefs_by_date,
        one_scene_per_window,
        open_catalog,
        search_hls_items,
    )
    from nilevit.roi_tiles import tile_bbox

    if want_date is not None:
        date_range = f"{want_date.isoformat()}/{want_date.isoformat()}"
    else:
        date_range = f"{year:04d}-01-01/{year:04d}-12-31"
    name = catalog_name or catalog_for_year(year)
    try:
        # open_catalog is a network call that fails the same ways the search does, so
        # it belongs inside this guard. Left outside it, a CMR connect timeout
        # propagated as exit 1 and killed the tile outright - 46 tiles in one 2018
        # pass - instead of being reported as an empty, skippable result.
        catalog = open_catalog(name)
        items = search_hls_items(
            catalog,
            tile,
            tile_bbox(tile),
            date_range,
            cloud_max=cloud_max,
            catalog_name=name,
        )
    except RuntimeError as exc:
        # Catalog unreachable after retries: report no scenes so the driver logs this
        # tile as failed and moves on, rather than aborting the whole campaign.
        console.print(f"[yellow]{tile}/{year}: STAC unreachable ({exc})[/yellow]")
        return {}
    grouped = (
        one_scene_per_window(items, composite_dates) if composite_dates else hrefs_by_date(items)
    )
    scenes: dict[date, Scene] = {}
    for iso, sc in grouped.items():
        srcs = {n: sc["hrefs"][n] for n in BAND_NAMES}
        scenes[date.fromisoformat(iso)] = (sc["sensor"], srcs, sc["hrefs"]["Fmask"])
    return scenes


def _resolve_scenes(
    source: str,
    hls_dir: Path,
    tile: str,
    year: int,
    want_date: date | None,
    cloud_max: float,
    composite_dates: list[str] | None = None,
    catalog_name: str | None = None,
) -> dict[date, Scene]:
    """Dispatch to the disk or STAC scene resolver."""
    if source == "disk":
        return _disk_scenes(hls_dir)
    return _stac_scenes(tile, year, want_date, cloud_max, composite_dates, catalog_name)


def read_band_with_retry(src: str, *, attempts: int = 5, base_delay: float = 2.0):
    """Open a raster AND pull its pixels, retrying transient streaming failures.

    Retrying the *open* alone is not enough: opening a COG only fetches headers, so
    NASA CMR's truncated-body failures surface later at ``.values`` as
    ``TIFFReadEncodedTile() failed ... got N bytes, expected M``. Both steps run
    inside the retry so a partial read is retried rather than propagating.

    Returns the (H, W) array; raises RuntimeError once attempts are exhausted so the
    caller can skip the date instead of aborting the run (PRD risk I3).
    """
    import numpy as np
    import rioxarray

    def _try_read(path: str):
        try:
            handle = rioxarray.open_rasterio(path)
            return np.asarray(handle.values[0]), None
        except Exception as exc:
            return None, exc

    last: Exception | None = None
    for attempt in range(attempts):
        values, last = _try_read(src)
        if values is not None:
            return values
        if attempt < attempts - 1:
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError(f"failed to read after {attempts} attempts: {src}") from last


def open_raster_with_retry(src: str, *, attempts: int = 5, base_delay: float = 2.0):
    """Open a raster, retrying transient streaming failures (PRD risk I3).

    Streamed COGs -- especially Earthdata-protected LP DAAC assets -- intermittently
    return an auth-redirect or throttle page instead of the file, which GDAL reports
    as "not recognized as being in a supported file format". Retrying with
    exponential backoff clears it; a persistent failure raises so the caller can skip
    the date rather than abort the whole run.
    """
    import rioxarray

    def _try_open(path: str):
        """Single attempt; rasterio raises several exception types on transient fails."""
        try:
            return rioxarray.open_rasterio(path), None
        except Exception as exc:
            return None, exc

    last: Exception | None = None
    for attempt in range(attempts):
        opened, last = _try_open(src)
        if opened is not None:
            return opened
        if attempt < attempts - 1:
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError(f"failed to open after {attempts} attempts: {src}") from last


@app.command()
def main(
    tile: str = typer.Option("T36RUU", "--tile", "-t", help="HLS MGRS tile id."),
    year: int = typer.Option(2023, "--year", "-y", help="Year to tile."),
    target_date: str | None = typer.Option(None, "--date", "-d", help="Single date YYYY-MM-DD."),
    all_dates: bool = typer.Option(
        False, "--all-dates", help="Tile every available HLS date for the tile/year."
    ),
    min_valid: float = typer.Option(
        0.5, "--min-valid", help="Drop patches with valid_pct below this (0..1)."
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Override interim output directory."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview the patch grid; write nothing."),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Recreate the Zarr/Parquet instead of appending."
    ),
    source: str = typer.Option(
        "disk",
        "--source",
        help="Band source: 'disk' (downloaded HLS) or 'stac' (PC streaming, §10.3).",
    ),
    cloud_max: float = typer.Option(
        50.0, "--cloud-max", help="STAC only: max eo:cloud_cover percent [0..100]."
    ),
    catalog: str | None = typer.Option(
        None,
        "--catalog",
        help="STAC catalog: 'pc' (2020+) or 'cmr' (NASA, pre-2020). Default: by year.",
    ),
    labels_dir: Path | None = typer.Option(
        None,
        "--labels-dir",
        help="Enable D7 selection: dir of M3 label_*.tif. One scene per composite "
        "window + per-class patch keep. When omitted, tiles everything (unchanged).",
    ),
    keep_none: float = typer.Option(
        DEFAULT_KEEP_PROB[0], "--keep-none", help="Keep frac for class-0 patches."
    ),
    keep_drought: float = typer.Option(
        DEFAULT_KEEP_PROB[1], "--keep-drought", help="Keep frac for drought patches."
    ),
    keep_heat: float = typer.Option(
        DEFAULT_KEEP_PROB[2], "--keep-heat", help="Keep frac for heat patches."
    ),
    keep_compound: float = typer.Option(
        DEFAULT_KEEP_PROB[3], "--keep-compound", help="Keep frac for compound patches."
    ),
    max_unreadable: float = typer.Option(
        DEFAULT_MAX_UNREADABLE,
        "--max-unreadable",
        envvar="NILEVIT_MAX_UNREADABLE",
        help="Exit 3 (tile NOT done) if more than this fraction of dates was unreadable. "
        "Set 1.0 to accept whatever could be read.",
    ),
) -> None:
    """Tile HLS imagery into 224x224 patches for one date or all dates."""
    if source not in ("disk", "stac"):
        console.print(f"[red]ERROR[/red] --source must be 'disk' or 'stac', got {source!r}.")
        raise typer.Exit(code=2)

    root = default_data_root()
    hls_dir = root / "raw" / "hls" / tile / str(year)
    if source == "disk" and not hls_dir.exists():
        console.print(f"[red]ERROR[/red] HLS dir not found: {hls_dir}")
        raise typer.Exit(code=1)

    # ---- Resolve which dates to process ----
    want_date: date | None = None
    if target_date is not None:
        try:
            want_date = datetime.strptime(target_date, "%Y-%m-%d").date()
        except ValueError as exc:
            console.print(f"[red]ERROR[/red] --date must be YYYY-MM-DD: {exc}")
            raise typer.Exit(code=2) from exc

    # ---- D7 selection setup (opt-in via --labels-dir) ----
    select = labels_dir is not None
    keep_prob = {0: keep_none, 1: keep_drought, 2: keep_heat, 3: keep_compound}
    composite_dates: list[str] | None = None
    label_dates: list[str] = []
    if select:
        if not labels_dir.exists():
            console.print(f"[red]ERROR[/red] labels dir not found: {labels_dir}")
            raise typer.Exit(code=1)
        label_dates = sorted(
            m.group(1)
            for p in labels_dir.glob("label_*.tif")
            if (m := re.search(r"(\d{4}-\d{2}-\d{2})", p.name))
        )
        if not label_dates:
            console.print(f"[red]ERROR[/red] no label_*.tif in {labels_dir}")
            raise typer.Exit(code=1)
        composite_dates = label_dates  # temporal: one scene per composite window

    # scenes: {date: (sensor, {band_name: source_str}, fmask_source_or_None)}.
    # Both sources normalise to this so the patch loop is source-agnostic; a source
    # string is a local path (disk) or a signed COG href (stac) - rioxarray reads
    # either identically.
    scenes = _resolve_scenes(
        source, hls_dir, tile, year, want_date, cloud_max, composite_dates, catalog
    )
    avail = sorted(scenes)
    if all_dates:
        dates = avail
    elif want_date is not None:
        dates = [want_date] if want_date in scenes else []
    elif avail:
        dates = [avail[0]]
    else:
        dates = []
    if not dates:
        where = str(hls_dir) if source == "disk" else f"STAC:{catalog or 'auto'} ({tile})"
        console.print(f"[red]ERROR[/red] no HLS scenes for {tile}/{year} from {where}.")
        raise typer.Exit(code=1)

    if output_dir is None:
        output_dir = root / "interim"
    output_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = output_dir / f"tiles_{tile}_{year}.zarr"
    parquet_path = output_dir / f"tiles_{tile}_{year}.parquet"

    plan = Table(title="05b tiling plan", show_header=False, title_style="bold cyan")
    plan.add_column(style="dim")
    plan.add_column(style="bold")
    plan.add_row("Tile / year", f"{tile} / {year}")
    if source == "stac":
        from nilevit.hls_stac import catalog_for_year

        _cat = catalog or catalog_for_year(year)
        plan.add_row("Source", f"stac:{_cat} (cloud<{cloud_max})")
    else:
        plan.add_row("Source", source)
    plan.add_row("Dates", f"{len(dates)} ({dates[0]} .. {dates[-1]})")
    plan.add_row("Patch size", f"{PATCH}x{PATCH}")
    plan.add_row("Bands", ", ".join(BAND_NAMES))
    plan.add_row("Min valid_pct", f"{min_valid}")
    plan.add_row("Zarr out", str(zarr_path))
    plan.add_row("Parquet out", str(parquet_path))
    plan.add_row("Mode", "dry-run" if dry_run else "write")
    if select:
        plan.add_row(
            "Selection",
            f"D7 on  none/drought/heat/compound="
            f"{keep_none}/{keep_drought}/{keep_heat}/{keep_compound}",
        )
    console.print(plan)
    console.print()

    # ---- Heavy imports ----
    try:
        import geopandas as gpd
        import numpy as np
        import pandas as pd
        import rioxarray
        import xarray as xr
        from pyproj import Transformer
        from shapely.geometry import Point
    except ImportError as exc:
        console.print(f"[red]ERROR[/red] missing deps: {exc}")
        raise typer.Exit(code=1) from None

    if overwrite:
        import shutil

        if zarr_path.exists():
            shutil.rmtree(zarr_path)
        parquet_path.unlink(missing_ok=True)

    # Known sample_ids already in the index -> skip on re-run (idempotent append).
    known_ids: set[str] = set()
    if parquet_path.exists() and not dry_run:
        known_ids = set(gpd.read_parquet(parquet_path)["sample_id"].tolist())
        console.print(f"[dim]{len(known_ids)} sample(s) already indexed; skipping those.[/dim]")

    total_written, total_dropped, total_dup = 0, 0, 0
    total_deselected = 0
    total_failed_dates = 0
    label_cache: dict[str, object] = {}
    label_date_objs = [date.fromisoformat(x) for x in label_dates]

    def _active_label(d: date):
        """Load (cached) the M3 label raster active at date d (latest composite <= d)."""
        from nilevit.tiles import label_date_for

        active = label_date_for(d, label_date_objs).isoformat()
        if active not in label_cache:
            path = labels_dir / f"label_{active}.tif"
            label_cache[active] = rioxarray.open_rasterio(path).squeeze() if path.exists() else None
        return label_cache[active]

    for d in dates:
        scene = scenes.get(d)
        if scene is None:
            console.print(f"[yellow]SKIP {d}: no scene[/yellow]")
            continue
        sensor, band_sources, fmask_source = scene
        label_da = _active_label(d) if select else None

        # Load the 6 bands + Fmask onto the native HLS grid (red = grid reference).
        try:
            red_da = open_raster_with_retry(band_sources["red"])
        except RuntimeError as exc:
            console.print(f"  [yellow]SKIP {d}: {exc}[/yellow]")
            total_failed_dates += 1
            continue
        h, w = red_da.shape[-2:]
        grid = patch_grid(h, w)

        if dry_run:
            console.print(
                f"[bold]{d}[/bold] sensor {sensor}: {h}x{w} -> "
                f"{len(grid)} patches ({h // PATCH}x{w // PATCH})"
            )
            red_da.close()
            continue

        console.print(f"[bold]{d}[/bold] sensor {sensor}: loading 6 bands + Fmask...")
        band_arrs = []
        for name in BAND_NAMES:
            src = band_sources[name]
            if source == "disk" and not Path(src).exists():
                console.print(f"  [red]missing band {name} ({Path(src).name})[/red]")
                band_arrs = []
                break
            try:
                band_arrs.append(read_band_with_retry(src))  # (H, W)
            except RuntimeError as exc:
                console.print(f"  [yellow]{d}: band {name} unreadable ({exc})[/yellow]")
                band_arrs = []
                break
        if not band_arrs:
            red_da.close()
            total_dropped += len(grid)
            total_failed_dates += 1
            continue

        stack = np.stack(band_arrs, axis=0).astype(np.uint16)  # (6, H, W)
        # No Fmask at all (disk scenes without one) is a known, documented case and
        # keeps the legacy "treat as clear" behaviour. An Fmask that EXISTS but cannot
        # be read is different: treating it as clear would write every patch with
        # cloud_pct = 0 regardless of the real sky, silently corrupting a quality
        # flag downstream filters trust. Skip the date instead, like a bad band.
        fmask = np.zeros((h, w), dtype=np.uint8)
        if fmask_source is not None:
            try:
                fmask = read_band_with_retry(fmask_source)
            except RuntimeError as exc:
                console.print(f"  [yellow]SKIP {d}: Fmask unreadable ({exc})[/yellow]")
                red_da.close()
                total_dropped += len(grid)
                total_failed_dates += 1
                continue
        try:
            red = read_band_with_retry(band_sources["red"])
        except RuntimeError as exc:
            console.print(f"  [yellow]SKIP {d}: red band unreadable ({exc})[/yellow]")
            red_da.close()
            total_failed_dates += 1
            continue

        # UTM -> lon/lat transformer for patch centers.
        crs = red_da.rio.crs
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        xs, ys = red_da.x.values, red_da.y.values

        images, rows = [], []
        for r, c, y0, x0 in grid:
            sl = (slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
            vpct = valid_fraction(red[sl])
            if vpct < min_valid:
                total_dropped += 1
                continue
            cpct = cloud_fraction(fmask[sl])
            cy, cx = y0 + PATCH // 2, x0 + PATCH // 2
            lon, lat = transformer.transform(float(xs[cx]), float(ys[cy]))
            sid = make_sample_id(tile, d, r, c)
            if sid in known_ids:
                total_dup += 1
                continue
            # D7 spatial selection: keep by per-class rate against the active label.
            if select and label_da is not None:
                _cls, keep = decide_patch(sid, (lon, lat, lon, lat), label_da, keep_prob=keep_prob)
                if not keep:
                    total_deselected += 1
                    continue
            known_ids.add(sid)
            images.append(stack[:, sl[0], sl[1]])
            rows.append(
                {
                    "sample_id": sid,
                    "mgrs_tile": tile,
                    "date": d.isoformat(),
                    "row": r,
                    "col": c,
                    "center_lon": round(lon, 6),
                    "center_lat": round(lat, 6),
                    "region": classify_region(lon, lat),
                    "cloud_pct": round(cpct, 4),
                    "valid_pct": round(vpct, 4),
                    "sensor": sensor,
                    "geometry": Point(lon, lat),
                }
            )
        red_da.close()

        if not images:
            console.print(f"  [yellow]{d}: all patches dropped (valid<{min_valid})[/yellow]")
            continue

        # ---- Write imagery to Zarr (append along sample) ----
        arr = np.stack(images, axis=0)  # (N, 6, 224, 224)
        ds = xr.Dataset(
            {"image": (("sample", "band", "y", "x"), arr)},
            coords={"sample": [row["sample_id"] for row in rows], "band": BAND_NAMES},
        )
        if zarr_path.exists():
            ds.to_zarr(zarr_path, append_dim="sample", mode="a")
        else:
            ds.to_zarr(
                zarr_path,
                mode="w",
                encoding={"image": {"chunks": (1, 6, PATCH, PATCH)}},
            )

        # ---- Append metadata to GeoParquet ----
        gdf_new = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
        if parquet_path.exists():
            gdf_old = gpd.read_parquet(parquet_path)
            gdf = gpd.GeoDataFrame(
                pd.concat([gdf_old, gdf_new], ignore_index=True),
                geometry="geometry",
                crs="EPSG:4326",
            )
        else:
            gdf = gdf_new
        gdf.to_parquet(parquet_path)

        total_written += len(images)
        console.print(f"  [green]{d}: wrote {len(images)} patches[/green]")

    console.print()
    if dry_run:
        console.print("[yellow]Dry run - nothing written.[/yellow]")
        raise typer.Exit(code=0)

    console.print(
        f"[green]Done: {total_written} written, {total_dropped} dropped "
        f"(low valid), {total_dup} skipped (dup)"
        + (f", {total_deselected} deselected (D7)" if select else "")
        + (f", {total_failed_dates} date(s) unreadable" if total_failed_dates else "")
        + ".[/green]"
    )

    # ---- Verify ----
    if zarr_path.exists():
        zds = xr.open_zarr(zarr_path)
        gdf = gpd.read_parquet(parquet_path)
        console.print(f"\n[cyan]{zarr_path.name}[/cyan]")
        console.print(f"  image dims: {dict(zds.sizes)}")
        console.print(f"  dtype     : {zds['image'].dtype}")
        console.print(f"  index rows: {len(gdf)}")
        console.print(f"  regions   : {gdf['region'].value_counts().to_dict()}")
        console.print(
            f"  cloud_pct : mean {gdf['cloud_pct'].mean():.3f}, "
            f"valid_pct mean {gdf['valid_pct'].mean():.3f}"
        )
        zds.close()

    # ---- Completeness gate ----
    # A provider outage makes most reads fail without crashing anything, so without
    # this a tile that lost 15 of 19 dates exited 0 and was recorded as done - and a
    # resumable driver never looks at a "done" tile again. Fail it instead; whatever
    # was read is already written and is skipped (dup) on the retry.
    unreadable = total_failed_dates / len(dates)
    if unreadable > max_unreadable:
        console.print(
            f"[red]INCOMPLETE[/red] {tile}/{year}: {total_failed_dates}/{len(dates)} dates "
            f"unreadable (> {max_unreadable:.0%}); not marking done - re-run to retry."
        )
        raise typer.Exit(code=EXIT_INCOMPLETE)


if __name__ == "__main__":
    app()
