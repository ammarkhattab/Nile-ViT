# Nile-ViT: session handoff (M4 closed → M5)

Everything a new session needs to continue. Read this first, then `PROJECT_STATUS.md`,
`DEVIATIONS_AND_DEFERRED.md`, `DATA_CARD.md`, `SAMPLING_MODEL.md` and the PRD. The older
`M3_LABELS.md`, `B2_CLIMATOLOGY.md`, `M4_PACKAGING.md` and `HLS_STREAMING.md` are design
records from the time each decision was made.

*Updated 2026-12-05.*

---

## 1. Project

**Nile-ViT:** a multimodal ViT that detects **compound drought–heat events** over the Nile
Delta and the Eastern Mediterranean. Frozen Prithvi-EO-2.0-300M + LoRA (r=16), cross-attention
fusion with a meteo Transformer, UPerNet head, 4 classes (0 none / 1 drought / 2 heat /
3 compound). Target venue: **NeurIPS Datasets & Benchmarks**.

- Owner: Ammar (GitHub `ammarkhattab`).
- Environment: Windows / PowerShell, Python 3.11.15 via `uv`, repo at **`D:\Nile-ViT`**
  (moved from F:).
- **Milestones have BINARY gates. Ammar drives progress ("continue on my command").**

### Workflow
Claude builds in the sandbox → `ruff check --line-length 100 --select E,F,I,B,SIM,UP,C4,RET,PERF,N,RUF`
+ `ruff format` → tests → stage to `/mnt/user-data/outputs` → `SendUserFile` → Ammar runs
`Move-Item -Force "$HOME\Downloads\<f>" "D:\Nile-ViT\<path>"` → `uv run pytest` → runs it →
shares the output → iterate → commit. Real-data validation only happens on Ammar's machine.

**Gotchas**
- If `uv run` fails with "failed to canonicalize script path" (after a drive move), use
  `uv run python -m pytest`, or rebuild with `uv sync --extra dev` (`UV_LINK_MODE=copy`) and
  then `uv run pre-commit install`.
- Pre-commit's ruff-format **fixes** files, so the first `git commit` often "fails" and the
  second succeeds. Run `uv run pre-commit run --all-files` first.
- Multi-line PowerShell: write the script to a `.py` file in the repo root, run it, then
  delete it. Don't paste here-strings (a double paste broke one), and don't use `$env:TEMP`
  (files there were wiped).
- Avoid `§` in commit messages (encoding mangled it in `ccfc738`); write `S4.4`.
- Keep `data/interim/tiling_manifest.json.bak`. A bad filter once wiped the manifest.
- Earthdata auth: `~/_netrc` (from `earthaccess.login(persist=True)`). Never print it.

---

## 2. Current state: M4 CLOSED (`ccfc738`, pushed)

- **21,587 members**, 622 tile-year sidecars → `data/processed/dataset_v1.parquet`.
- Spatial split: train 14,068 / val 3,077 / test 4,442 (14,962 buffer samples, 41%, left out).
- Temporal split: train 16,091 / test 2,690 (2023) / ood_time 2,806 (2024).
- Regions: em_shelf 19,558 / delta 1,252 / n_coast 777.
- Per year: 2017 2,049 · 2018 2,286 · 2019 1,576 · 2020 2,755 · 2021 3,938 · 2022 3,487 ·
  2023 2,690 · 2024 2,806.
- Acceptance: **schema / spatial_leak / temporal_leak = PASS.**
- **§4.4 gate: pooled natural compound 0.691% → PASS** (none 61.253 / drought 34.545 /
  heat 3.511).
- Global configs: `class_weights_v1.json` (median_freq `[1.2279, 0.8435, 0.806, 1.882]`, 568
  tile-years); `meteo_norm_v1.json` (14,068 train samples); `gate_v1.json`.

### Pipeline (as built)
```
make_roi_tiles.py   -> configs/roi_tiles.json (160 enumerated, 89 land, phantoms dropped)
build_labels.py     -> data/interim/labels_<year>/label_<date>.tif + prevalence.csv
tile_dataset.py     -> runs 05b_tile.py per (tile, year); resumable manifest
  05b_tile.py       -> streams HLS (PC >= 2020, CMR < 2020), D7 selection, zarr/parquet;
                       exits 3 if > 25% of dates are unreadable (not marked done)
package_dataset.py  -> labels + meteo per tile, then pooled global statistics; EMPTY status
assemble_dataset.py -> dataset_v1.parquet + schema/leak gates + temporal_split
check_gate.py       -> §4.4 on natural labels
```

---

## 3. What M5 needs, and the decisions to settle first

**M5 acceptance:** `datasets.load_dataset("ammarkhattab/nile-compound-2017-2024")` works.

Decisions (Ammar's call; see `PROJECT_STATUS.md` "Open decisions"):
1. **T=1 vs T=3 imagery** [X2]. The data is T=1; PRD §4.3/§5.2 assume T=3. This freezes the
   schema.
2. **Format** [X3]: Parquet shards (HF-native) vs WebDataset (PRD) vs Zarr + loading script.
   Raw T=1 sizes: images ~13 GB, labels ~1.1 GB, meteo ~54 MB, before compression.
3. **Buffer samples:** leave them out (default) or publish them as a separate split.
4. **Licences** for HLS / ERA5-Land / CHIRPS / MODIS, and the citation.

Then: finish `DATA_CARD.md` → build `scripts/data/08_publish_hf_dataset.py` (sandbox +
tests) → Ammar uploads → test `load_dataset` from a clean environment.

---

## 4. Deferred work (full list in `DEVIATIONS_AND_DEFERRED.md`)

- **P1:** X1 R6 NW-Africa OOD (nothing built; M9 blocker; PRD Q5 open) · X2 T=3 · X3 format.
- **P2:** X5 heat duration rule · X6 buffer-width review · Y1 CMR IDs → `HLSS30_2.0`/`HLSL30_2.0`
  · Y2 CHIRPS downloader integrity · Y7 LST duplicate versions · Y10 check the climatology
  30-day window and 80% coverage mask.
- **P3:** X4 Jan/Feb label-date backfill (2018+ possible now) · Y3 CMR search-API fallback ·
  Y4 `.gitattributes` · Y5 MODIS v06 clips · Y6 residual unreadable dates · Y8 keeplist ·
  Y9 legacy `01_download_hls.py`.

---

## 5. Commits from the M4 closing stretch

`eccfc17` CMR hardening · `9af2f37` catalog-open retries + timeout · `7556206` 2019 configs ·
`e034483` · `9310385` 05b completeness gate · `ccfc738` **M4 closed**. The 2018 config and
ROI-test commits are in between (the ROI test was replaced by
`test_tile_bbox_covers_the_100km_square`).

## 6. Disk

`data/raw/<year>` can be pruned once `labels_<year>/` exists, **but** keep the raw data
needed for X4 (Nov/Dec of the previous year) and anything R6 might reuse. Check free space
before any re-tile; the 2019 run once filled the disk.
