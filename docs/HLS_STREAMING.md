# HLS via STAC streaming (M4)

Why the dataset streams HLS instead of shipping pixels, how it's wired, the evidence that it
works, and the exact recipe to re-tile from public data. This is the reproducibility contract
for the NeurIPS Datasets & Benchmarks release.

> **Updated 2026-12-05 (M4 closed).** Added the second catalog (NASA CMR for 2017–2019), the
> hardening, and a corrected recipe. The original text said "no credentials required",
> which is only true for 2020 onward.

## Decision (F2): stream, don't bulk-download

PRD §10.3 caps raw HLS at ~80 GB and says, twice, *"do not re-download raw HLS more than
once… cache via stackstac or use Microsoft PC's STAC streaming directly."*

Bulk download does not fit at ROI scale: **the land tiles × 8 years = 0.9–3.7 TB** of raw HLS
(~12 cloud-filtered acquisitions per month, ~50–80 MB per tile-date), **12–45× over budget**.
Streaming is the only approach that gives full coverage, stays inside the budget and allows
the §4.4 gate to be met. It is also what a D&B reviewer wants: "re-tile from public STAC +
manifest" is far more reproducible than a multi-TB personal drive. Raw scenes are **never
stored**.

## Two catalogs

| Years | Catalog | Collections | Auth |
|---|---|---|---|
| **2020 →** | Microsoft Planetary Computer | `hls2-s30` / `hls2-l30` | anonymous (`planetary_computer.sign`; `PC_SDK_SUBSCRIPTION_KEY` optional, only raises rate limits) |
| **2017–2019** | NASA CMR-STAC / LP DAAC | `HLSS30.v2.0` / `HLSL30.v2.0` (NASA now lists `HLSS30_2.0` / `HLSL30_2.0`; switch pending, Y1) | **Earthdata login** (`~/.netrc` or `~/_netrc`; `configure_earthdata_gdal()` sets the GDAL cookie and netrc options) |

PC's HLS collections start on 2020-01-01, so CMR is the only source for the earlier years.
`catalog_for_year()` chooses the catalog automatically; `--catalog` overrides it. **CMR is much
less reliable**, hence the hardening below.

## Wiring

- **`nilevit/hls_bands.py`:** canonical band map (Prithvi 6 bands → HLS asset codes, S30 vs
  L30). The single source of truth.
- **`nilevit/hls_stac.py`:** `open_catalog` (retried 4× with backoff, 30 s timeout), search
  (exact-tile filter on the granule name, retried), `item_band_hrefs`, `hrefs_by_date`,
  `manifest_rows_for_items` (the publishable provenance manifest), `read_band_with_retry`
  (open and read retried together, 5×), and `configure_earthdata_gdal` (also sets GDAL HTTP
  connect/read timeouts and a low-speed abort).
- **`scripts/data/05b_tile.py`:** `--source {disk,stac}`, `--cloud-max`, D7 selection. A
  "scene" is `(sensor, {band: source_str}, fmask_source)`, where the source is a local path or
  a signed COG href. Robustness rules:
  - catalog unreachable → that tile-year is skipped (empty), and the campaign continues;
  - **unreadable Fmask → that date is skipped** (never treated as clear);
  - **completeness gate:** more than 25% unreadable dates → exit code 3 and **not** marked
    done, so the next run retries (`--max-unreadable`, env `NILEVIT_MAX_UNREADABLE`).
- **`scripts/data/tile_dataset.py`:** runs 05b over (tile, year), resumable via
  `data/interim/tiling_manifest.json`.

## Validation evidence

- Original live proof: `05b --tile T36RUU --date 2023-08-01 --source stac` gave 256 patches
  on a grid identical to the disk build, with `valid_pct 1.000`, no raw scene on disk, and an
  idempotent re-run.
- Full campaign: 622 tile-years tiled across 2017–2024 and assembled into the M4 dataset
  (21,587 members, all gates PASS).
- Resilience in practice: CMR HTML error pages, truncated COG reads, catalog-open hangs, and
  a **CMR-STAC outage around 24–26 Nov 2026** were all absorbed by retries and the
  completeness gate. Affected 2017 tiles were re-tiled after the outage. A few single dates
  stay unreadable (`DEVIATIONS_AND_DEFERRED.md` Y6).

## Reproducibility recipe (for the data card)

1. `configs/roi_tiles.json`: 160 ROI tiles (89 land) + 238 OOD, from the MGRS grid.
2. Credentials: **Earthdata login for 2017–2019** (CMR); none needed for 2020+ (PC).
3. For each year: `uv run python scripts/data/tile_dataset.py --years <year>` (runs
   `05b --source stac`; re-run until no tile-year exits as INCOMPLETE).
4. Labels, meteo and assembly then run the same way on the tiled output (M4 packaging).
5. The `(tile, date, sensor, {band: href})` manifest pins exact provenance.

No raw HLS is redistributed. Anyone can regenerate the pixels from public STAC with the code
and configs above.

## Remaining

- Y1: switch the CMR collection IDs to `_2.0`.
- Y3 (optional): a CMR search-API fallback catalog for CMR-STAC outages.
- X2: if T=3 is chosen, a second 05b pass for the t−30d and t+15d frames.
