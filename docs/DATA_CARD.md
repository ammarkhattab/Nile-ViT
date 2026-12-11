# Data card: Nile-Compound 2017–2024 (v1)

> Every deviation from the PRD mentioned here is listed in full in the project's
> `docs/DEVIATIONS_AND_DEFERRED.md`; IDs in brackets (e.g. [B1]) point to that register.

| | |
|---|---|
| Name | Nile-Compound 2017–2024 |
| Location | `huggingface.co/datasets/ammarkhattab/nile-compound-2017-2024` |
| Version | v1 (dataset_v1, M4 commit `ccfc738`) |
| Maintainer | Ammar Khattab (`ammarkhattab`), Nile University |
| Task | 4-class compound drought–heat event segmentation (in practice close to patch-level, see [B1]) |
| Licence | **CC BY 4.0** (see §11 for source attribution) |
| Code | `github.com/ammarkhattab/Nile-ViT` (Apache-2.0) |
| Citation | see §12 |

## 1. Summary

A benchmark for detecting **compound drought–heat–vegetation-stress events** over the Nile
Delta, the Egyptian north coast and the Eastern Mediterranean shelf, 2017–2024. Each sample
pairs a 224×224 HLS patch at 30 m (6 Prithvi bands) with a 90-day meteorological series and a
pixel label map produced by a deterministic index rule. No model is involved in labelling.

## 2. Composition

| | |
|---|---|
| Samples (members) | **21,587** |
| Imagery | `(C=6, 224, 224)` uint16 scaled HLS reflectance: blue, green, red, nir_narrow, swir1, swir2. **Single date (T=1)** [C3]; a three-date cube (t−30d, t, t+15d) is planned for v2 |
| Meteo | `(T_m=90, V=7)` float32, **raw**, 90 days ending at the sample date, taken at the patch centre (nearest land cell) [C5] |
| Labels | `(224, 224)` uint8: 0 none, 1 drought-only, 2 heat-only, 3 compound; 255 nodata |
| Index fields | `sample_id`, `mgrs_tile`, `date`, `center_lon/lat`, `region`, `cloud_pct`, `valid_pct`, `sensor`, `label_date`, `label_valid_pct`, `meteo_coverage`, `split`, `temporal_split` |
| Normalisation | `meteo_norm_v1.json`: per-channel z-score fit on **train only** |
| Class weights | `class_weights_v1.json`: median_freq `[1.2279, 0.8435, 0.806, 1.882]` |
| Format | Parquet shards (zstd), one row per sample with arrays inline; no loading script [C4] |

**Meteo channels (fixed order):** `era5_t2m` (daily mean), `era5_swvl1` (daily mean),
`era5_e` (daily sum, negative = evaporative loss), `era5_tp` (daily sum), `chirps_p` (CHIRPS
daily), `chirts_tmax`, `chirts_tmin`. **The two `chirts_*` channels hold ERA5-Land daily
max/min of 2 m temperature, not CHIRTS** [A4]; the names were kept for schema compatibility.

### Counts

| Split (spatial, §4.5) | n | | Region | n |
|---|---|---|---|---|
| train | 14,068 | | em_shelf | 19,558 |
| val | 3,077 | | delta | 1,252 |
| test | 4,442 | | n_coast | 777 |

| Temporal split (R5) | n |
|---|---|
| train (2017–2022) | 16,091 |
| test (2023) | 2,690 |
| ood_time (2024) | 2,806 |

| Year | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|
| Members | 2,049 | 2,286 | 1,576 | 2,755 | 3,938 | 3,487 | 2,690 | 2,806 |

## 3. Geographic and temporal coverage

- **ROI** (PRD §4.1): bbox `[22.0, 30.0, 36.0, 37.0]`. Sub-regions: Nile Delta core
  `[29.5, 30.5, 32.5, 31.5]`, Egyptian north coast `[25.0, 31.0, 35.0, 32.0]`, E-Med shelf =
  the rest. Valid land is about 27.9% of the bbox.
- **Tiles:** 160 MGRS tiles intersect the ROI; **89 land tiles** remain after land pruning
  and removing phantoms (`configs/roi_tiles.json`) [C7]. 622 of 712 tile-years have data.
- **Dates:** one sample date per 16-day MODIS composite window (least-cloudy HLS scene).
  Most years have 19 label dates (Jan/Feb skipped); 2022 has 23 [B5].
- **Not included:** the NW-Africa OOD region (R6) and the `ood` split [D3, X1].

## 4. Source data

| Source | Product | Use | Access |
|---|---|---|---|
| NASA HLS v2.0 | HLSS30 + HLSL30, 30 m | Imagery, Fmask cloud screening | Planetary Computer STAC (2020+), NASA CMR / LP DAAC STAC (2017–2019; Earthdata login) [A1, A2] |
| Copernicus ERA5-Land | hourly `t2m`, `swvl1`, `e`, `tp` | Meteo channels; label Tmax; Hargreaves PET; heat-z climatology | CDS `reanalysis-era5-land` [A4, A5] |
| UCSB CHC CHIRPS | v3 daily (meteo channel); **v2 monthly** 1991–2020 (SPEI baseline) | Precipitation | HTTPS [A3] |
| NASA MODIS (Terra) | MOD13Q1 NDVI, MOD11A2 LST | VHI (VCI + TCI) | `04_download_modis.py`; 2001–2020 min/max climatology from Planetary Computer [A7] |

Only the 224×224 patches are published, not full HLS scenes. Patches can be regenerated from
public STAC with the code and `configs/roi_tiles.json` (`mgrs_tile`, `date` and `sensor`
identify the source granule).

## 5. Labelling (PRD §4.4)

```
VCI    = 100·(NDVI − ndvi_min)/(ndvi_max − ndvi_min)         2001–2020 per-pixel min/max
TCI    = 100·(lst_max − LST)/(lst_max − lst_min)
VHI    = 0.5·VCI + 0.5·TCI
Tmax_z = (Tmax_d − μ_doy) / σ_doy                             ERA5-Land, 1991–2020
SPEI3  = Gaussian z of Σ_{m−2..m}(P − PET) vs month-m climo  CHIRPS v2 + Hargreaves PET, 1991–2020

3 compound   if SPEI3 < −1.0 AND Tmax_z > 2.0 AND VHI < 35
2 heat-only  elif Tmax_z > 2.0
1 drought    elif SPEI3 < −1.0
0 none       otherwise;   NaN in any input → 255 (nodata)
```

- Computed on a **0.05° grid** at MODIS composite dates, then **nearest-neighbour resampled**
  onto each 30 m patch [B1]. A sample takes the latest composite on or before its image date,
  so **labels can lag the image by up to 15 days** [B4].
- "SPEI-like (Gaussian)", not classical log-logistic SPEI, over 3 calendar months [B2, B3].

### Natural label prevalence over valid land (§4.4 gate)

| | none | drought | heat | compound |
|---|---|---|---|---|
| **Pooled 2017–2024** | 61.253% | 34.545% | 3.511% | **0.691%** (gate [0.5%, 8%]: **PASS**) |

| Year | drought | heat | compound |
|---|---|---|---|
| 2017 | 29.80% | 1.99% | 0.42% |
| 2018 | 18.81% | 5.56% | 0.23% |
| 2019 | 23.68% | 0.70% | 0.35% |
| 2020 | 35.74% | 3.04% | 0.75% |
| 2021 | 56.49% | 4.60% | 1.28% |
| 2022 | 16.65% | 7.64% | 0.44% |
| 2023 | 30.46% | 3.19% | 0.75% |
| 2024 | 62.60% | 1.03% | 1.25% |

## 6. Sampling (D7) and its effect on class balance

Samples are **not** a random draw. Per composite window, every compound patch is kept, while
heat, drought and none are kept with probability 0.4, 0.04 and 0.015 (deterministic hash,
seed 20260519) [C1]. As a result, **14.09% of selected samples are compound, against 0.69%
natural prevalence.** Metrics computed on this dataset do not reflect the natural class
frequencies; report per-class scores and PR-AUC, and use the natural-prevalence table above
for base rates.

## 7. Splits (PRD §4.5)

- **Spatial (`split`, the Hub splits):** 1°×1° cells assigned 70/15/15 to train/val/test (seed 20260519,
  `configs/splits/v1.json`). Samples that `split_for_sample` places in the spacing buffer
  are labelled **buffer** and were **left out** (14,962, 41% of in-ROI samples) so that no test
  sample lies within 25 km of a train sample [D1]. Leak checks pass.
- **Temporal (`temporal_split`, R5):** 2017–2022 train, 2023 test (Mediterranean MHW year),
  2024 `ood_time` (`configs/splits/v1_temporal.json`) [D2].
- The two protocols are independent; pick one per experiment. On the Hub, `val` is named
  `validation`; the `split` column keeps the original value.

## 8. Known limitations and biases

1. **Near-uniform patch labels.** A 6.7 km patch lies inside one or two 5.5 km label cells, so
   fine boundaries inside a patch are not meaningful. Treat IoU and boundary metrics with care [B1].
2. **Label lag.** Labels can be up to 15 days older than the image [B4]. This matters for any
   timing or lead-time claim.
3. **Heat is one day.** No duration rule. One-day khamsin spikes appear as large heat events
   (2018-03-22: 75% of land; 2018-03-06: 20%; 2017-05-09: 21.85%). Late-December heat
   (2017-12-19: 9.63%; 2019-12-19: 7.54%) reflects low winter variance in the climatology [B7].
4. **Uneven years.** Pre-2020 years have fewer samples (S2B launched mid-2017, CMR
   instability); some tiles have no data in early years. Label-date coverage differs by year
   (19 vs 23) [B5, X7].
5. **Spatial imbalance.** 90.6% of samples are em_shelf; the Delta (5.8%) and north coast
   (3.6%) are small.
6. **Residual missing dates.** A few tile-years are missing one or two dates that stayed
   unreadable after retries (e.g. `T36SWG` 2017, `T36SXF` 2018, `T34SEF` 2019) [Y6].
7. **Reanalysis temperature.** Heat labels and the `chirts_*` channels use ERA5-Land, which
   tends to run cool; the z-score cancels most of this but may compress the hot tail [A4].
8. **Single-date imagery** (T=1). The PRD's three-date cube is deferred to v2 [C3, X2].
9. **No out-of-region test set yet** (R6) [X1].

## 9. Intended use / out of scope

- **Intended:** benchmarking multimodal (imagery + meteo) detectors of compound
  drought–heat stress; temporal-generalisation studies (R5).
- **Not intended:** operational early warning, crop-loss estimation, forecasting, or
  conclusions outside the ROI (PRD §1.2).

## 10. Reproduction

```
make_roi_tiles.py → build_labels.py (per year) → tile_dataset.py (05b streaming, D7)
  → package_dataset.py (per year) → assemble_dataset.py → check_gate.py
```
Needs: Earthdata login (`~/.netrc` / `~/_netrc`) for 2017–2019 HLS and MODIS, CDS key for
ERA5-Land. Planetary Computer works anonymously (a key only raises rate limits).
Climatologies: `06a` (VHI min/max), `06b` (CHIRPS v2 monthly), `06c` (ERA5-Land Tmax DOY +
PET), `06d` (SPEI water-balance μ/σ).

## 11. Licence and attribution

The dataset is released under **CC BY 4.0**. It contains material derived from:

- **NASA HLS v2.0** (HLSS30, HLSL30) and **NASA MODIS** (MOD13Q1, MOD11A2), distributed by the
  LP DAAC. NASA Earth science data are open with no restrictions on reuse; please cite the
  products.
- **Copernicus ERA5-Land** (Muñoz-Sabater et al., 2021): "Contains modified Copernicus Climate
  Change Service information 2026. Neither the European Commission nor ECMWF is responsible
  for any use that may be made of the Copernicus information or data it contains." Copernicus
  products are licensed CC BY 4.0 (since 2 July 2025).
- **CHIRPS** (Funk et al., 2015), Climate Hazards Center, UC Santa Barbara; public domain.

## 12. Loading

```python
from datasets import concatenate_datasets, load_dataset

ds = load_dataset("ammarkhattab/nile-compound-2017-2024")   # train / validation / test
row = ds["train"].with_format("numpy")[0]
image = row["image"].astype("uint16").view("int16")   # (6, 224, 224), see below
label = row["label"].astype("uint8")    # (224, 224), 255 = nodata
meteo = row["meteo"]                    # (90, 7) float32, raw; NaN over sea

# Temporal protocol (R5): pool the Hub splits, then filter on the column.
full = concatenate_datasets([ds[s] for s in ds])
test_2023 = full.filter(lambda t: t == "test", input_columns="temporal_split")
```

**Imagery is HLS int16 stored in a uint16 array.** HLS scaled reflectance (x10,000) uses the
fill value -9999 and can be slightly negative; in the uint16 array those values appear
wrapped (-9999 reads as 55537, about 0.7% of pixels). Reinterpret the bits as int16, as
above, and mask pixels equal to -9999 in any band. The project loader
(`nilevit.data.nile_compound`) does this for you. The numpy and torch formatters return
integer arrays as int64; cast back as above to save memory. `streaming=True` avoids downloading every shard. `configs/` holds
`meteo_norm_v1.json` (train-only z-score), `class_weights_v1.json`, the split definitions,
the ROI tile list and the §4.4 gate result; `manifest.json` lists shards and counts.

### Citation

```bibtex
@misc{khattab2026nilecompound,
  title  = {Nile-Compound 2017--2024: a multimodal benchmark for compound drought--heat
            detection over the Nile Delta and Eastern Mediterranean},
  author = {Khattab, Ammar},
  year   = {2026},
  howpublished = {\url{https://huggingface.co/datasets/ammarkhattab/nile-compound-2017-2024}}
}
```

## 13. Not in v1

- Three-date imagery (T=3) [X2]
- Buffer samples (14,962) as a separate split [D1, X6]
- NW-Africa spatial OOD region (R6) [X1]
- Per-band STAC href provenance manifest
