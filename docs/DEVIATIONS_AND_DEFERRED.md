# Nile-ViT: PRD deviations and deferred work (register)

**Status:** as of 2026-12-05, after **M4 closed** (commit `ccfc738`).
**Scope:** every place the build departs from the PRD (`Nile-ViT_PRD_and_Implementation_Plan.md`, v0.1)
and every PRD item that is not implemented, deferred, or left for later.
**Rule:** nothing in the build is a silent change. If something departs from the PRD and is not
listed here, that is a bug in this register.

The earlier per-milestone documents (`B2_CLIMATOLOGY.md`, `M3_LABELS.md`, `M4_PACKAGING.md`,
`HLS_STREAMING.md`, `SAMPLING_MODEL.md`) record decisions as they were made. This register brings
them together and is the one to cite in the paper and the data card.

Columns used below:
- **Reversible:** whether the change can be undone without rebuilding the dataset.
- **Card:** whether the data card and paper must disclose it (✅ = must).

---

## Part 1: Deviations from the PRD

### A. Data sources and access (PRD §4.2, §10.3)

| ID | PRD says | What was built | Why | Reversible | Card |
|---|---|---|---|---|---|
| A1 | HLS through `earthaccess`, cached once (~80 GB raw) | **HLS streamed from STAC** and tiled on the fly; raw scenes are never stored (`nilevit/hls_stac.py`, `05b --source stac`) | Bulk raw HLS for the ROI comes to 0.9–3.7 TB, 12–45× the §10.3 budget. §10.3 itself allows "PC's STAC streaming directly" | Yes (the `disk` source path still exists) | ✅ |
| A2 | One catalog | **Two catalogs.** Planetary Computer (`hls2-s30`/`hls2-l30`, anonymous) for 2020 onward, and NASA CMR / LP DAAC (`HLSS30.v2.0`/`HLSL30.v2.0`, Earthdata login) for 2017–2019 | PC's HLS collections start on 2020-01-01. CMR is the only source for the earlier years | n/a | ✅ (reproducing the pre-2020 years needs an Earthdata account) |
| A3 | CHIRPS **v3** for the SPEI precipitation baseline | **CHIRPS v2 consolidated monthly**, 1991–2020 | One stable, verified file on the same 0.05° grid. SPEI standardisation is insensitive to small v2/v3 differences. `06b --url` can switch to v3 later | Yes (rebuild climatology and labels) | ✅ |
| A4 | CHIRTS-ERA5 Tmax for heat-z, and CHIRTS for the `chirts_tmax`/`chirts_tmin` meteo channels | **ERA5-Land** daily max/min of hourly `t2m` for the heat-z baseline, the label-date Tmax, and both `chirts_*` channels. The channel names were kept for schema compatibility | CHIRTS-ERA5 cannot be subset to the ROI (~200 GB global pull). GEE and IRI host only CHIRTS v1, which ends in 2016. The z-score largely cancels ERA5's cool bias | Yes (06c can plug in CHIRTS) | ✅ (**channel names are misleading**; the card must say they hold ERA5-Land values) |
| A5 | ERA5-Land through CDS | Hourly `reanalysis-era5-land`, reduced to daily values locally. `derived-era5-land-daily-statistics` was avoided | That derived product has a known bug in its daily max/min statistics | n/a | minor |
| A6 | Sentinel-2 L2A (10 m) as a fallback for HLS gaps | **Not used** | HLS coverage was enough once the dual catalog was in place. The pre-2020 gaps come from the satellites themselves (S2B only from mid-2017, fewer overpasses), not from HLS | n/a | ✅ (part of the coverage caveat) |
| A7 | MODIS MOD13Q1 + MOD11A2 | Terra products only, as the PRD specifies. Aqua (MYD) is excluded | Faithful to the PRD; recorded so nobody "adds" Aqua without noticing | n/a | minor |

### B. Labels (PRD §4.4)

| ID | PRD says | What was built | Why / consequence | Reversible | Card |
|---|---|---|---|---|---|
| B1 | Per-pixel labels on the 30 m HLS grid | Labels computed on the **ROI 0.05° grid (~5.5 km)** in M3, then **nearest-neighbour resampled** onto each 224×224 30 m patch in M4 | Every input indicator is coarse (MODIS 250 m–1 km, ERA5-Land ~9 km, CHIRPS 0.05°), so recomputing at 30 m adds no information. **Consequence: a 6.7 km patch falls inside one or two label cells, so per-patch label maps are close to uniform (1–2 classes).** The task is effectively patch-level classification shaped as segmentation | Yes (recompute per tile) | ✅ **key limitation** |
| B2 | "Standardized precip-evap index" (SPEI) | **Gaussian "SPEI-like" index:** a per-pixel, per-calendar-month z-score of the 3-month water balance (P − PET) against 1991–2020 | The PRD does not require the log-logistic fit, and the Gaussian is more robust on short or arid series | Yes | ✅ (call it "SPEI-like (Gaussian)") |
| B3 | SPEI over a rolling `[d−90d, d]` window | Water balance summed over **3 calendar months** (m−2..m), standardised against that calendar month's climatology | Matches the monthly CHIRPS/PET climatology. A label in early month m therefore draws mostly on the two previous months | Yes | ✅ |
| B4 | Labels at date *d* (no cadence given) | Labels at the **MODIS 16-day composite dates** (DOY 1, 17, …, 353). A sample takes the **latest composite on or before its image date** (`label_date_for`) | VHI only refreshes every 16 days. **Consequence: a label can be up to 15 days older than its image.** This matters for the R7 lead-time analysis | Yes | ✅ (and must be accounted for in R7) |
| B5 | All dates | **Jan and Feb dates are skipped** when the previous November and December are not on disk (SPEI-3 window). Most years have **19 label dates**; 2022 has **23** | Data availability at the time each year's labels were built | Yes (see deferred item X4) | ✅ (label-date coverage differs by year) |
| B6 | Prevalence "of pixels" | Prevalence counted **over valid land only**. Sea and no-data cells are set to 255 (nodata) | About 72% of the ROI bbox is sea or Sahara no-data. Counting it as class 0 deflates every event fraction. Land is 27.9% of the bbox | n/a | ✅ |
| B7 | `Tmax_z > 2.0` | **Single-day** `Tmax_z > 2.0` on the label date, with **no duration rule** | As the PRD specifies, but this lets one-day khamsin spikes through (2018-03-22: 75% of land heat; 2018-03-06: 20%; 2017-05-09: 21.85%). Late-December heat (2017-12-19: 9.63%; 2019-12-19: 7.54%) comes from low winter variance in the climatology, not extreme absolute heat | Yes (see deferred item X5) | ✅ |
| B8 | Gate: "class-3 prevalence in [0.5%, 8%] of pixels on the full dataset" | Gate judged on **pooled natural label prevalence over valid land** (`check_gate.py`, per-year `prevalence.csv`), **not** on the packaged samples | The packaged samples are deliberately enriched (D7; 14.09% compound). Judging the gate on them would measure the sampler, not the labels | n/a | ✅ |

### C. Sampling and packaging (PRD §4.3, §6.1, §10.3)

| ID | PRD says | What was built | Why / consequence | Reversible | Card |
|---|---|---|---|---|---|
| C1 | Dataset size fixed (~6,000 samples, §6.1); no selection rule | **D7 sampling rule** (`SAMPLING_MODEL.md`): one least-cloudy scene per 16-day composite window, then per-class keep probabilities `none 0.015 / drought 0.04 / heat 0.4 / compound 1.0`, decided by a deterministic hash with seed 20260519 | Tiling everything is ~1M patches. The "~6,000" figure came from the old 5-tile Delta scope and was out of date | Yes (re-run selection) | ✅ |
| C2 | ~6,000 samples / 4.6 GB of embeddings (§6.1); D7 projected ~86k / 66 GB | **21,587 members** (36,549 packaged in ROI, of which 14,962 are excluded buffer samples) | See `SAMPLING_MODEL.md` §"Realised vs projected". Embeddings: ~16.6 GB at the PRD's 770 KB/sample, or ~8.7 GB at the raw 196×1024 fp16 size | n/a | ✅ |
| C3 | Imagery cube **T=3** (t−30d, t, t+15d); `backbone_num_frames: 3` (§5.2) | **Single-date patches (T=1).** 05b writes one central frame per sample; the ±window frames were never assembled | The selection and streaming design was built around one central scene per window. **This conflicts with §5.1/§5.2 and must be settled before M6/M7** (see X2) | Yes (extra 05b pass for the t−30d and t+15d frames) | ✅ |
| C4 | One **Zarr v3** store (`image_path`/`meteo_path`/`label_path`) + GeoParquet index; HF mirror as **WebDataset** shards | Per tile-year **sidecar Zarr stores** (`tiles_<T>_<Y>.zarr`, `_labels.zarr`, `_meteo.zarr`) + Parquet indexes, joined by `sample_id`. Assembled into `data/processed/dataset_v1.parquet`. Zarr format version and GeoParquet compliance not checked. No WebDataset shards | Non-destructive while validating; the loader resolves `sample_id` to a variable | Yes (M5 conversion) | ✅ (affects M5 layout) |
| C5 | Meteo `(T_m=90, V=7)`, z-scored | **Point series at the patch centre** (nearest land cell; sea → NaN), stored **raw**. Z-score statistics are fit on the **train split only** (`configs/meteo_norm_v1.json`, 14,068 samples) and applied at load time | Extends the §4.5 anti-leakage rule to normalisation | n/a | ✅ |
| C6 | Class weights `[0.1, 1.0, 1.0, 3.0]` (placeholder) | **Recomputed** median-frequency weights `[1.2279, 0.8435, 0.806, 1.882]`, pooled over 568 contributing tile-years (`configs/class_weights_v1.json`) | The PRD says "recompute from data" | n/a | minor |
| C7 | ROI tiles | 160 MGRS tiles enumerated from the grid → **89 land tiles** after land pruning and removing phantoms (`--validate-hls` dropped 11). Bboxes come from **forward-sampled extents + 0.15° pad**, not the inverse MGRS round-trip | The original 5 hand-typed Delta tiles missed the whole E-Med shelf. The inverse round-trip picked the wrong square for ~20% of tiles | n/a | ✅ (tile list is part of reproducibility) |
| C8 | ROI-only dataset | Patches whose centre falls outside the §4.1 ROI are **dropped at packaging** (`--drop-out-of-roi`) | 05b does not clip to the ROI. Heavy on T37 tiles: UTM zone 37 starts at 36°E, the ROI's eastern edge | Yes (`--keep-out-of-roi`) | minor |

### D. Splits (PRD §4.5)

| ID | PRD says | What was built | Why / consequence | Reversible | Card |
|---|---|---|---|---|---|
| D1 | 1° cells → train/val/test 70/15/15, seed 20260519; no test point within 25 km of train | As specified, plus a **buffer zone**: samples in the spacing band are labelled `buffer` and **left out** of the member index. 14,962 samples (41% of in-ROI packaged samples) | The 25 km spacing is enforced by exclusion. Cost: 41% of tiled data unused | Yes (narrower buffer, see X6) | ✅ |
| D2 | A second split file for R5 (2017–2022 train / 2023 test / 2024 OOD-time) | Stored as a **separate `temporal_split` column** (`train`/`test`/`ood_time`), independent of the spatial `split` | They are two independent protocols; merging them would lose one | n/a | ✅ |
| D3 | `split` ∈ {train, val, test, **ood**}; `region` includes `ood_nw_africa` | **`ood` and `ood_nw_africa` are never populated.** Intermediate parquets also carry `buffer` and `none` (out of ROI), which never reach the member index | R6 spatial OOD was never built (see X1) | — | ✅ |

### E. Engineering decisions not in the PRD (recorded for reproducibility)

| ID | Decision | Where |
|---|---|---|
| E1 | **Completeness gate:** a tile-year is marked done only if at most 25% of its dates are unreadable (`--max-unreadable`, env `NILEVIT_MAX_UNREADABLE`). Otherwise it exits with code 3 and is retried on the next run | `scripts/data/05b_tile.py` (`9310385`) |
| E2 | **Unreadable Fmask → skip that date** (counted as failed), never treated as clear sky | `05b_tile.py` |
| E3 | **STAC hardening:** catalog open retried (4 attempts, backoff) with a 30 s timeout; searches retried; pixel reads retry open and read together (5 attempts); GDAL HTTP timeouts and low-speed abort set | `nilevit/hls_stac.py` (`9af2f37`, `eccfc17`) |
| E4 | **Global statistics pooled across all years** with a `MIN_POOL_TILES=10` guard. Empty tile-years are skipped (`EMPTY` status), not counted as failures | `scripts/data/package_dataset.py` |
| E5 | **MODIS downloads are atomic** (`.tif.part` → rename) and existing files are fully read before being skipped. Corrupt files are re-downloaded (`REDO`) | `scripts/data/04_download_modis.py` |
| E6 | **Resumable tiling manifest** `data/interim/tiling_manifest.json` (`{"done": [[tile, year], …]}`); keep the `.bak` | `scripts/data/tile_dataset.py` |

### F. Baselines (PRD 13, M6)

| ID | PRD | What we did | Why / consequence | Reversible | Disclosed |
|---|---|---|---|---|---|
| F1 | Random Forest baseline (inputs not specified) | **Per-patch tabular features**: 90-day meteo summaries (mean 7/30/90 d, min/max/std, finite fraction) + per-band HLS statistics, NDVI/NDWI; target = the patch's majority label; probabilities broadcast to pixels (`nilevit/models/rf_features.py`). Decided by Ammar 2026-12-11 | Labels are near patch-level (B1), so a per-pixel RF would only repeat each patch's value. Random splits inside one shard score ~0.84 but leak scenes; the spatial test gives 0.437 | Yes | ✅ |
| F2 | Inputs independent of the label | The `chirts_*` meteo channels hold **the same ERA5-Land Tmax** the heat label is computed from (A4) | **Input-label overlap**: meteo-only models (LSTM 0.556, RF) partly read the label's own source. The paper must say so and report imagery-only and fused results beside them | Partly (drop or lag the overlapping channels in an ablation) | ⚠️ must be in the paper |
| F3 | Image baselines expected to be competitive | Single-date (T=1, C3) imagery models score **near chance** on the spatial test (macro-F1 0.30–0.32, κ < 0.07), Prithvi linear probe included | Not a pipeline bug: ResNet-50 memorises a 96-patch subset. The labels are 5.5 km climate anomalies that one HLS snapshot barely shows. Bears on X2 (T=3) and on what M7 must beat | n/a | ✅ |


### G. Fused model v0 (PRD 5, M7)

| ID | PRD | What we did | Why / consequence | Reversible | Disclosed |
|---|---|---|---|---|---|
| G1 | 5.1 step 6 output = head(fused tokens) | **Meteo logit skip**: the meteo-only aux head's patch logits are added to every pixel of the fused output (`meteo_skip: true`) | F3: single-date imagery is near chance, so the model starts from the meteo prediction and the image path learns a spatial correction. Ablate with `meteo_skip: false` in M8 | Yes (config) | ⚠️ paper must describe it |
| G2 | 5.3 aux CE on the meteo branch | Aux target is the **patch-majority label** (the meteo branch has no spatial extent) | Same form as the LSTM baseline, which predicts one class per patch | Yes | ✅ |
| G3 | 5.1 step 2 meteo input = values + Time2Vec | Values + **validity flags** + Time2Vec (22 inputs) | About 1 in 10 meteo values is missing; the LSTM baseline also gets the flags | Yes | ✅ |
| G4 | 6.2 LR 1e-3; 5.1 cross-attn block | LR **5e-4**; the fusion block has a 1x-width feed-forward after the cross-attention | Stability of the 4-layer meteo Transformer; keeps trainable params at 11.5 M inside the 5.4 budget [9 M, 12 M] | Yes | ✅ |
| G5 | 6.1 two-stage training with cached embeddings | **End-to-end** LoRA training on Colab (no embedding cache) | Colab L4/A100 fits Prithvi-300M + LoRA directly; caching would freeze LoRA and drop augmentation | Yes | ✅ |
| G6 | 5.1 fusion options include `early_concat` | Not implemented in v0; **added in M8** (see H1) | Needed the backbone's input changed | Yes | ✅ |
| G7 | 5.1 step 2 meteo encoder = 4-layer Transformer + Time2Vec | Option `meteo_encoder: lstm` (the M6 baseline's 2-layer LSTM), optionally **warm-started from the LSTM baseline checkpoint** (`--meteo-init`), image head zero-initialised so training starts from the LSTM's predictions (`configs/model/nile_vit_v0_lstm.yaml`) | M7 runs 1-2: the Transformer branch alone scores 0.506 test macro-F1 vs the LSTM's 0.556, while imagery adds ~+0.015. If warm-started, the paper must say the fused model is staged on top of the baseline | Yes (config) | ⚠️ paper must say so if used |
| G8 | Fused model expected to gain from imagery (PRD 2.1) | **Imagery adds ≈ 0** in v0: run 3a fused 0.582 vs its meteo head alone 0.584 (test macro-F1); runs 1-2 the same pattern | The M7 gain over the LSTM is the training recipe (focal + Dice + aux, warm start), not fusion. Closed M7 with disclosure (Ammar, 2026-12-20); M8 must measure the imagery contribution with seeds and a meteo-only control | n/a | ⚠️ must be in the paper |

### H. Ablations (PRD 13, M8)

| ID | PRD | What we did | Why / consequence | Reversible | Disclosed |
|---|---|---|---|---|---|
| H1 | 5.1 `early_concat`: concat at the input, "requires retraining backbone" | The raw 90-day series (values + flags) enters as spatially constant extra input channels, which equals a **linear map added to every patch embedding**. Zero-initialised; the backbone adapts through **LoRA only**, it is not retrained. No fusion after the backbone | Keeps the arm comparable with the others. The paper must not call it a fully retrained early-fusion model | Yes | ⚠️ paper must describe it |
| H2 | Secondary backbone Clay v1, usage unspecified | TerraTorch `clay_v1_base` + LoRA r=16 on its attention and MLP layers. HLS bands normalised with **Clay's Sentinel-2 L2A statistics** (v1 has none for HLS), GSD 30 m, date and location left at zero (Prithvi gets neither). Its 28×28 tokens are mean-pooled to 14×14 | Same modules after the backbone in both cases. Clay is ViT-Base (768) and Prithvi ViT-Large (1024), so backbone and size are confounded | Yes | ⚠️ paper must say so |
| H3 | 5.3 "disable [the aux head] in ablation runs" | Aux loss and meteo skip **stay on**; every arm uses the run 3a recipe (warm start, focal + Dice + aux). Two controls added: **meteo-only** under the same loss, and **no skip** (Ammar, 2026-12-21) | The ablations then describe the model that passed M7. All seeds share one LSTM checkpoint, so the seed SD leaves out the LSTM's own variation | Yes (flags) | ⚠️ paper must say so |
| H4 | 7.3 "per-tile" paired bootstrap | Resampling unit = **MGRS tile**, scores averaged over seeds | Patches in a tile share scenes, weather and label cells; resampling patches would make the intervals too narrow | Yes | ✅ |
| H5 | Seed logged on every run | Runs before M8 seeded training but **not the initial weights** of the new layers (the model was built before the seed was set). Fixed for M8; run 3a is reused as the first cross-attention seed | Runs before M8 are not bit-reproducible from their seed; their scores stand | n/a | ✅ |
---

## Part 2: Not implemented, deferred, or left for later

Priority: **P1** blocks a coming milestone · **P2** should be done before the paper · **P3** nice to have.

### X. Dataset scope and science

| ID | Item | State | Blocks | Priority |
|---|---|---|---|---|
| X1 | **R6 spatial OOD (NW Africa, `OOD_BBOX` lon −10..12).** 238 MGRS tiles enumerated; **no** ERA5/CHIRPS/MODIS pulls, climatology, labels, tiling or packaging. PRD Q5 (Tunisia+Morocco vs the Levant) is **still open** | Not started | **M9** | P1 for M9 |
| X2 | **T=3 temporal cube** (C3). Two options: (a) set `backbone_num_frames: 1` and record the deviation, or (b) add a 05b pass for the t−30d and t+15d frames per sample (pre-2020 frames will be missing more often) | Decision needed | **M6/M7** (and M5 schema) | **P1** |
| X3 | **Publishable format** (C4): one Zarr v3 store and/or WebDataset or Parquet shards for HF; write `08_publish_hf_dataset.py` | Not started | **M5** | **P1** |
| X4 | **Jan/Feb label-date backfill.** Years built before the previous year's Nov/Dec data existed have 19 dates, not 23. Every year from 2018 can now be rebuilt (2018's predecessor months are on disk). 2017 would need Nov/Dec 2016. Changes labels, so packaging and assembly must be re-run. **First confirm the counts per year:** `(Get-ChildItem data\interim\labels_<year>\label_*.tif).Count` | Optional | — | P3 |
| X5 | **Heat duration criterion** (e.g. Tmax_z > 2 on ≥ 3 consecutive days) to suppress one-day khamsin spikes (B7) | Open paper decision | Paper | P2 |
| X6 | **Buffer-width review** (D1): 41% of in-ROI samples are excluded. Check whether a narrower buffer still passes the 25 km leak test | Not started | — | P2 |
| X7 | **Thin pre-2020 coverage.** Some tiles have no store in early years; yields are lower (2019: 1,576 members vs 2,690–3,938 for 2020–2024). Inherent to S2B timing and CMR; disclose rather than fix | Documented | — | Card |

### Y. Pipeline robustness and cleanup

| ID | Item | State | Priority |
|---|---|---|---|
| Y1 | Switch `CMR_COLLECTIONS` to the IDs NASA now lists (`HLSS30_2.0` / `HLSL30_2.0`); the `.v2.0` IDs still work today | Not done | P2 (do before republishing the recipe) |
| Y2 | Give the CHIRPS downloader (`03_download_chirps.py`) the same integrity check and atomic write as the MODIS fix (E5) | Not done | P2 |
| Y3 | A CMR **search-API fallback catalog** for when CMR-STAC is down (the 24–26 Nov 2026 outage) | Proposed, not built | P3 |
| Y4 | `.gitattributes` with `* text=auto eol=lf` to stop CRLF churn on regenerated JSON configs | Not done | P3 |
| Y5 | Count one-pixel MODIS `v06` clips as **outside the ROI** instead of failures (they graze the southern edge; `v05` covers everything) | Not done (harmless noise) | P3 |
| Y6 | **Residual unreadable dates** under the 25% gate: e.g. `T36SWG` 2017 (2 dates), `T34SFG` 2017, `T36SXF` 2018 (1), `T34SEF` 2019 (1). Re-running `tile_dataset` once CMR is healthy may recover them | Accepted | P3 |
| Y7 | **MODIS LST duplicate granule versions** in `data/raw` (233 vs 234 files). The coverage check found no gaps; confirm which version `build_labels` reads and make that deterministic | Verify | P2 |
| Y8 | `configs/keeplist_v1.json` was built from 2023 only. Confirm whether anything still reads it now that selection runs inside 05b; if not, remove it or label it legacy | Verify | P3 |
| Y9 | `scripts/data/01_download_hls.py` (bulk path with a hard-coded `KNOWN_TILES` list) is superseded by `05b --source stac`. Remove it or label it legacy | Verify | P3 |
| Y10 | Confirm the climatology choices the PRD names that were never checked: Tmax climatology **30-day rolling DOY window** (§4.4) and **mask pixels with < 80% baseline coverage** (risk I8) | Verify | P2 |
| Y11 | Commit `ccfc738`'s message has a mangled `┬º` (PowerShell encoding). Cosmetic and already pushed; write `S4.4` or set `[Console]::OutputEncoding` to UTF-8 in future commits | Accepted | — |

### Z. PRD scope not yet started (later milestones, by design)

No forward motion past a gate, so these are pending, not late:

- **M5:** HF dataset publish (`08_publish_hf_dataset.py`), the complete data card (`docs/DATA_CARD.md`, draft now exists), and licences for each source.
- **M6:** the 5 baselines, the dataset loader / DataModule, W&B logging.
- **M7:** fusion module (`nilevit/models/fusion.py`), meteo encoder, `test_param_count`, `test_fusion_shapes`.
- **M8:** code built (section H); the runs are pending.
- **M9:** R5 (data ready through `temporal_split`) and R6 (blocked by X1).
- **M10:** R7 lead time, which needs the **curated event list** (`data/events/curated_events_v1.json`, PRD Q6 still open) and must allow for the up-to-15-day label lag (B4).
- **M11–M13:** demo, paper, release. CI (`ci.yml`), `Makefile` repro targets and `MODEL_CARD.md` are also outstanding.

---

## Part 3: Previously deferred, now resolved

| Item | Resolution |
|---|---|
| ROI coverage was Delta-only (F1) | 160 tiles enumerated → 89 land tiles (C7) |
| MGRS band-edge bbox bug | Forward-sampled bboxes; `test_tile_bbox_covers_the_100km_square` |
| Global-statistics overwrite footgun | Pooled across years + `MIN_POOL_TILES` guard (E4) |
| `temporal_split` never applied | Added at assembly (D2) |
| Zero-sample tiles reported as failures (e.g. `T37SBU`) | `EMPTY` status in `package_dataset` (E4) |
| Corrupt MODIS files (9 in 2017) | Integrity check + atomic writes (E5); re-downloaded |
| CMR flakiness (HTML errors, truncated reads, hangs) | E3 retries and timeouts + E1 completeness gate |
| Nov/Dec 2022 backfill (M3 D5) | Done, according to the previous handoff, which records 2022 with 23 label dates. Confirm per-year counts under X4 |
| 2017 data pulls incomplete (CHIRPS 4/12, LST 58) | Pulled, labelled, tiled, packaged |
| Coastline pre-filter for ocean tiles | Covered by land pruning (C7) |

## PRD open questions (§15): current state

| Q | Question | State |
|---|---|---|
| Q1 | HLS vs S2 L2A | **Resolved: HLS** (30 m, matches Prithvi) |
| Q2 | Meteo window 60/90/120 days | **As built: 90** (`METEO_WINDOW_DAYS`) |
| Q3 | Drop heat-only? | **Kept:** 3.5% natural prevalence, a distinct class |
| Q4 | Clay as primary? | Not yet relevant (M7) |
| Q5 | OOD region: Tunisia+Morocco vs the Levant | **Open:** blocks X1 / M9 |
| Q6 | Source of the curated events | **Open:** blocks M10 |
| new | T=1 vs T=3 imagery (X2) | **Open:** decide before M5 schema freeze |
| new | Heat duration rule (X5) | **Open:** paper decision |
