# M4: per-tile dataset packaging (decisions, gate, layout)

Status: **M4 CLOSED** (`ccfc738`, 2026-12-05). The packaging core was validated on 2023
T36RUU and then run over all 8 years (622 tile-years → 21,587 members; schema, spatial-leak
and temporal-leak checks PASS; §4.4 gate PASS at 0.691% pooled natural compound). This file
records the design decisions and the original validation evidence. Final numbers are in
`PROJECT_STATUS.md`; deviations are consolidated in `DEVIATIONS_AND_DEFERRED.md` (§C, §D).

## What M4 packaging produced

- `nilevit/schemas.py`: the §4.3 `TileSample` pydantic contract + region map
  (`region_for_point`, §4.1 bboxes) + `CLASS_NAMES`, `LABEL_NODATA=255`, `NUM_CLASSES=4`.
- `nilevit/tiles.py`: per-tile **label** packaging (pure stats + lazy geo):
  `label_histogram`, `valid_fraction`, `class_weights_from_counts`
  (`median_freq`/`inverse`), `aggregate_counts`, `label_date_for`,
  `mgrs_to_epsg`, `tile_grid_template`, `resample_label_to_tile`.
- `nilevit/meteo.py`: per-tile **meteo** packaging (pure):
  `METEO_CHANNELS` (7, fixed order), `METEO_WINDOW_DAYS=90`,
  `meteo_window_dates`, `assemble_meteo_series`, `meteo_channel_stats`
  (train-fit), `zscore_meteo`, `ERA5_SOURCE_VAR`, `ERA5_DAILY_AGG`, `aggregate_hourly`.
- `scripts/labels/package_tile_labels.py`: labels CLI (design A).
- `scripts/data/package_tile_meteo.py`: meteo CLI.
- `scripts/data/package_dataset.py`: runs both per tile for a year, then **pooled global
  aggregation** of class weights and meteo norm across all years (`MIN_POOL_TILES=10` guard;
  `--force` to override). Tile-years whose labelled parquet has 0 rows are reported `EMPTY`
  and skipped, not failed. Summary: `Packaging: N ok, M empty (all samples outside ROI), K failed.`
- `nilevit/dataset.py` + `scripts/data/assemble_dataset.py`: assembly, schema check,
  spatial and temporal leak checks, `temporal_split` column; gated by exit code.
- `scripts/data/check_gate.py`: §4.4 on natural label prevalence.

## Decisions

**D1: Labels: resample the ROI raster onto each tile (design A), don't recompute.**
The §4.4 label field is the M3 ROI raster at 0.05° (~5.5 km). `package_tile_labels`
selects the MODIS composite active at the tile's date (`label_date_for` = latest
composite ≤ date) and resamples it onto the tile's UTM grid with nearest-neighbour
(categorical, no interpolation), nodata 255. Recomputing `label_from_rasters` at
30 m per tile gives **no** finer detail, because every indicator is coarse, so A is the
faithful and efficient choice. **Consequence:** patches (6.7 km) are smaller than a
label cell, so per-patch label maps are close to uniform (~1–2 classes per patch). This
comes from the M3/D2 label resolution; the scientific hook is prevalence and lead time, not
fine segmentation IoU. *(Register B1, B4: labels can lag the image by up to 15 days.)*

**D2: Tile grid rebuilt from the centre point.**
The 05b Zarr stores only `image (sample, band, y, x)` + a string `sample` coord, with
no per-tile transform or CRS. Patches are a regular 30 m north-up grid in the MGRS
tile's UTM CRS (`mgrs_to_epsg`: T36RUU → EPSG:32636), and `center_lon/lat` is the
window centroid (verified: adjacent-column spacing 0.0701° = 224×30 m at lat
30.69). So `tile_grid_template` projects the centre to UTM and expands ±112×30 m
to the upper-left. Round-trip error is under a metre, negligible against the 5.5 km label.

**D3: Out-of-ROI patches dropped at packaging (default `--drop-out-of-roi`).**
05b does **not** clip to the ROI. In the proof, 414/1806 T36RUU patches had centres at lat
< 30.0°, so `split_for_sample` returned `"none"`. The dataset is defined over the ROI (§4.1),
so these are not members. At full scale this hits T37 tiles hardest (UTM zone 37 starts at
36°E, the ROI's eastern edge); tile-years where everything is out of ROI come out `EMPTY`.

**D4: Meteo: point series at the patch centre, RAW storage, train-only z-score.**
§4.3 meteo is `(T_m=90, V=7)`, a point series, not a spatial cube. Channels are
sampled at the nearest land cell (sea or missing → NaN). Values are stored RAW; per-channel
z-score statistics are fit on the **TRAIN split only** and written to
`configs/meteo_norm_v1.json` (final: 14,068 train samples).

**D5: ERA5-Land daily aggregation: sum fluxes, mean state variables, max/min for heat.**
`t2m`/`swvl1` are meaned; `e`/`tp` are summed to daily totals (`e` is negative for
evaporative loss); `chirts_tmax`/`chirts_tmin` are the daily **max**/**min** of `t2m`
(ERA5-Land, not CHIRTS; register A4). `chirps_p` is CHIRPS daily `precip`. The window spans
the monthly files it touches; days with no data stay NaN.

**D6: Buffer and out-of-ROI samples are left out of the member index** (§4.5 spacing).
Final: 14,962 buffer samples (41% of in-ROI packaged samples) left out (register D1).

**D7: Sampling:** see `SAMPLING_MODEL.md`.

## Deviations from the PRD (tracked, reversible)

| # | PRD | M4 reality | Why it's safe |
|---|-----|-----------|---------------|
| 1 | §4.3 single Zarr v3 store w/ `image_path`/`meteo_path`/`label_path`; WebDataset for HF | `image` in the 05b store; `label`/`meteo` in **sidecar** Zarrs; parquet keyed by `sample_id`; assembled index `dataset_v1.parquet` | Non-destructive; loader resolves `sample_id` → variable. Final layout is an M5 decision (X3). |
| 2 | §4.3 `chirts_tmax/tmin` from CHIRTS | **ERA5-Land** daily max/min | B2 Decision 4; same product as the heat-z label, so internally consistent. |
| 3 | §4.3 imagery T=3 | **T=1** (single central frame) | Open decision X2 before M5/M6. |
| 4 | §5.2 class weights `[0.1,1,1,3]` | median_freq `[1.2279, 0.8435, 0.806, 1.882]` | PRD says "recompute from data". |

## Validation evidence (original 2023 T36RUU proof)

- **Labels:** 1806 → 414 dropped (south of 30°N) → **1392 kept**; split `{buffer 888,
  train 504}`. A train patch spot-checked clean (uniform class 2, `valid_pct 1.0`, no 255
  leakage). Compound = 0 on this southern footprint is the correct geography.
- **Meteo:** 1392 × 90 × 7, coverage 1.000; train z-score statistics physically sensible
  (`chirts_tmax` 309.3 K > `era5_t2m` 301.5 K > `chirts_tmin` 294.0 K; `era5_e` negative).

## On-disk layout (per MGRS tile-year)

```
data/interim/
  tiles_<T>_<Y>.zarr              image (sample, band, y, x) uint16        [05b]
  tiles_<T>_<Y>.parquet           05b index                                [05b]
  tiles_<T>_<Y>_labels.zarr       label (sample, y, x) uint8 {0..3}/255   [M4]
  tiles_<T>_<Y>_meteo.zarr        meteo (sample, t=90, channel=7) float32 [M4]
  tiles_<T>_<Y>_labeled.parquet   index + label_path, split, label_date,
                                  label_valid_pct, meteo_path, meteo_coverage [M4]
  tiling_manifest.json            {"done": [[tile, year], ...]}  (+ .bak)
data/processed/
  dataset_v1.parquet              members only (train/val/test), + temporal_split
configs/
  splits/v1.json, splits/v1_temporal.json
  class_weights_v1.json, meteo_norm_v1.json, gate_v1.json, roi_tiles.json
```

## After M4

M4 is closed. Remaining dataset work (format, T=3, R6 OOD, backfills, cleanups) is tracked
in `DEVIATIONS_AND_DEFERRED.md` Part 2.
