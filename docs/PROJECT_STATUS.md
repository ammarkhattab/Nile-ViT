# Nile-ViT: project status and gap audit

Snapshot of every milestone (PRD §13): what is **done / open / not started**, and what each
open item depends on. The PRD rule still holds: every milestone has one **binary**
acceptance, and there is **no concurrent forward motion** past an unmet gate.

**As of 2026-12-22.** M7 is **closed** (gate passed by run 3a; see "M7 closure evidence"). **M8** code is built; its 30 Colab runs are pending.
Deviations and deferred items are listed in full in **`DEVIATIONS_AND_DEFERRED.md`**; this
file only summarises them.

## Milestone status

| # | Milestone | Acceptance (PRD §13) | Status | Blocking dependency |
|---|---|---|---|---|
| M0 | Repo bootstrapped | `uv sync && pytest` on a fresh box | ✅ done | — |
| M1 | Prithvi smoke test | TerraTorch burn-scars demo, F1 within 5 pp | ✅ done | — |
| M2 | ROI data pulled | 4 sources present for 2023 | ✅ done | — |
| M3 | 2023 labels | class-3 prevalence in [0.5%, 8%] + Aug sanity check | ✅ done (`96e2dd5`) | — |
| M4 | **Full dataset built** | 8 yr × full ROI tiled, labels, splits, leak-check passes | ✅ **done (`ccfc738`)** | — |
| M5 | **HF dataset published** | `load_dataset(...)` works | ✅ **done (`4aaf98d`)** | — |
| M6 | **Baselines table** | 5 baselines + W&B + README | ✅ **done** (best: LSTM 0.556 macro-F1) | — |
| M7 | Nile-ViT v0 | **beats the best M6 baseline** on the spatial test: macro-F1 > 0.556 **and** compound F1 > 0.504 (LSTM). Was ≥ 0.55; raised 2026-12-13 (Ammar) | ✅ **done**: 0.582 / 0.527 (run 3a, LSTM encoder warm-started, G7). Imagery adds ≈ 0 (meteo head alone 0.584) | — |
| M8 | Ablations | 4 fusion × 2 backbones × 3 seeds + CIs | 🟡 code built (`05_ablations.ipynb`), runs pending | Colab GPU time |
| M9 | OOD + temporal | R5 + R6 thresholds OR documented | ⛔ not started | M7/M8; **R6 data does not exist (X1)**; Q5 open |
| M10 | Lead time | R7 threshold OR pivot narrative | ⛔ not started | M9; curated events (Q6); label lag (B4) |
| M11 | Demo live | Gradio Space, (date, lat, lon) → map ≤ 15 s | ⛔ not started | M7+ |
| M12 | Paper draft v1 | 4-page LaTeX, figures, review | ⛔ not started | M9/M10 |
| M13 | Submission ready | camera-ready + public code/data/space | ⛔ not started | M12 |

## M4 closure evidence

**Acceptance (assembly report): schema = PASS · spatial_leak = PASS · temporal_leak = PASS.**
**§4.4 gate (`check_gate.py`): pooled compound = 0.691% → PASS** ([0.5%, 8%]).

| | |
|---|---|
| Members | **21,587** from 622 tile-year sidecars (`data/processed/dataset_v1.parquet`) |
| Buffer excluded | 14,962 (41% of in-ROI packaged samples) |
| Spatial split | train 14,068 / val 3,077 / test 4,442 |
| Temporal split (R5) | train 16,091 (2017–22) / test 2,690 (2023) / ood_time 2,806 (2024) |
| Regions | em_shelf 19,558 / delta 1,252 / n_coast 777 |
| Per year | 2017 2,049 · 2018 2,286 · 2019 1,576 · 2020 2,755 · 2021 3,938 · 2022 3,487 · 2023 2,690 · 2024 2,806 |
| Natural labels (pooled) | none 61.253% · drought 34.545% · heat 3.511% · compound 0.691% |
| Compound per year | 0.417 · 0.227 · 0.352 · 0.747 · 1.282 · 0.441 · 0.746 · 1.251 (%) for 2017→2024 |
| Class weights | median_freq `[1.2279, 0.8435, 0.806, 1.882]`, pooled over 568 contributing tile-years |
| Meteo norm | fit on the 14,068 train samples |
| Selected-sample compound share | 14.09% (D7 enrichment; **not** the gate) |
| Tiles | 160 enumerated → 89 land tiles; 622 of 712 possible tile-years have a store |

## What M4 delivered (code, all committed)

- `nilevit/roi_tiles.py` + `make_roi_tiles.py`: MGRS enumeration, land pruning, phantom
  validation, forward-sampled bboxes.
- `nilevit/hls_stac.py` + `hls_bands.py`: dual-catalog STAC (PC ≥ 2020, CMR < 2020) with
  retries and timeouts on open, search and read.
- `scripts/data/05b_tile.py`: streaming tiler, D7 selection, Fmask-unreadable skip,
  completeness gate (exit 3).
- `tile_dataset.py` (resumable manifest), `package_dataset.py` (labels + meteo + pooled
  global statistics, `EMPTY` status), `assemble_dataset.py` (schema and leak gates,
  `temporal_split`), `check_gate.py` (§4.4 on natural labels).
- `04_download_modis.py`: integrity check + atomic writes.
- Full test suite green at closure (last count reported: 368 passed).

## Found issues and incidents during M4 (all resolved)

- **F1, Delta-only tile list.** Five hand-typed tiles missed the E-Med shelf → programmatic
  enumeration (160 → 89 land tiles).
- **MGRS band-edge bbox bug.** ~20% of tiles searched the wrong area and silently yielded
  nothing → forward-sampled bboxes (+0.15° pad).
- **Phantom tiles** (e.g. `T34REA`) → `--validate-hls` dropped 11.
- **Global-statistics overwrite footgun** (clobbered class weights twice) → pooled
  aggregation + `MIN_POOL_TILES` guard.
- **`temporal_split` never applied** → added at assembly.
- **CMR fragility.** HTML error pages, truncated COG reads, catalog-open hangs, and a
  **CMR-STAC outage around 24–26 Nov 2026** → retries, timeouts, completeness gate; affected
  2017 tiles were re-tiled.
- **Disk full mid-2019 tiling** (Errno 28) → space freed.
- **2019 data loss** (sidecars vanished; cause unknown) → re-tiled from CMR.
- **9 corrupt 2017 MODIS files** → integrity check, re-downloaded.
- **Tiling manifest wiped** by a bad filter → restored from `tiling_manifest.json.bak`.
- **Repo moved F: → D:** → uv trampoline broke; venv rebuilt (`uv sync --extra dev`,
  `UV_LINK_MODE=copy`), `pre-commit install` re-run.

## Known deviations (summary; full register in `DEVIATIONS_AND_DEFERRED.md`)

STAC streaming with two catalogs (A1–A2) · CHIRPS v2 monthly baseline (A3) · ERA5-Land
instead of CHIRTS, with the `chirts_*` channel names kept (A4) · 0.05° labels → uniform
patches (B1) · Gaussian SPEI-like over 3 calendar months (B2–B3) · 16-day label cadence and
up to 15 days of label lag (B4) · Jan/Feb gaps (B5) · single-day heat, no duration rule (B7) ·
gate on natural labels (B8) · D7 sampling (C1) · **T=1, not T=3 (C3)** · sidecar Zarr +
Parquet, no WebDataset (C4) · meteo point series (C5) · 41% buffer exclusion (D1) ·
**no `ood` split / NW-Africa region (D3)**.

## M5 closure evidence

- `ammarkhattab/nile-compound-2017-2024` on the Hub, **private**: 45 Parquet shards (zstd),
  10.59 GB; train 14,068 (29 shards) / validation 3,077 (7) / test 4,442 (9).
- `08_publish_hf_dataset.py verify`: every shard complete, random samples byte-equal to the
  Zarr stores, local `load_dataset` OK. `check`: **M5 gate PASS** from the Hub for all splits.
- Decisions taken: **T=1** (T=3 deferred to v2, X2) · **Parquet shards, no loading script**
  (`datasets` >= 4 dropped scripts; X3 resolved) · **buffer samples not published** ·
  **CC BY 4.0** (Copernicus CC BY since 2025-07-02; NASA HLS/MODIS open; CHIRPS public domain).
- Found and fixed while publishing: 449 members in eight 2022 tile-years had `meteo_path`
  NaN (their labelled parquet was rewritten after meteo ran). `str(NaN)` passed the M4 schema
  check; `validate_tilesamples` now rejects missing store refs. Re-packaged and re-assembled;
  counts and global stats unchanged.
- Hub split `val` is named `validation`; the `split` column keeps `val`.

## M7 closure evidence

Spatial test (4,442 patches), seed 20260519, Colab L4, batch 16, ~6 min/epoch. All runs in W&B `nile-vit`.

| Run | Meteo encoder | Loss | Test macro-F1 | Compound F1 | PR-AUC | Meteo head alone (macro / compound) | Gate |
|---|---|---|---|---|---|---|---|
| 1 `cross_attn-r16` | Transformer (PRD) | focal + Dice + aux | 0.520 | 0.517 | 0.568 | 0.506 / 0.487 | FAIL |
| 2 `cross_attn-r16-ce` | Transformer | weighted CE only | 0.440 | 0.263 | 0.467 | 0.430 / 0.244 | FAIL |
| 3a `cross_attn-r16-lstm-warm` | LSTM, warm-started from the M6 LSTM (G7) | focal + Dice + aux | **0.582** | **0.527** | 0.598 | 0.584 / 0.543 | **PASS** |

Run 3a: drought F1 0.577, heat 0.641; best epoch 2 of 9 (val 0.529).

**Finding (decided by Ammar 2026-12-20: close M7 and disclose).** In every run the fused output
scores about the same as its own meteo head, so single-date imagery adds ≈ 0. The gain over the
LSTM baseline comes from fine-tuning the LSTM with the PRD loss (focal + Dice + aux), not from
fusion. Combined with F2 (input-label overlap) and F3 (imagery near chance), the paper must not
claim a multimodal gain from v0. M8 tests whether any fusion, the frozen backbone, or T=3 imagery
(X2) changes this; a meteo-only fine-tuned LSTM belongs in the M8 table as a control.

## Kill-criteria reminders (PRD §13.1)

- M3 passed → no pivot to subsidence.
- Fused model does not beat the best baseline at M7 (LSTM: 0.556 macro-F1, 0.504 compound F1) → "dataset + baselines" paper (NeurIPS D&B).
- Cross-attention < late fusion + 3 pp compound-F1 → fall back to FiLM and reframe.
- M9 OOD fails → in-distribution only, documented honestly.
- R7 lead time (events flagged 5–14 days before the indices cross) is the scientific hook.

## Immediate next actions (in order)

1. Run `notebooks/05_ablations.ipynb` on Colab until the report prints `M8 gate: PASS` (30 runs: the
   24-run grid plus the meteo-only and no-skip controls), then copy the report to `docs/ablations/`.
2. P2 cleanups that touch reproducibility (Y1, Y2, Y7, Y10) before the recipe goes public.
3. Visibility of the HF dataset (private until the paper).
