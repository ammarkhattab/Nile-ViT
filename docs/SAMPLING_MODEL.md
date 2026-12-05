# Dataset sampling model (M4 decision D7)

How samples are selected from the tile × date × patch space, why, how the final dataset
turned out, and how to reproduce it. This fills a gap in the PRD: it fixes the dataset *size*
(§6.1), how samples are *split* (§4.5) and how they are *labelled* (§4.4), but never gives a
*selection rule*. D7 is that rule, chosen from the data and recorded here for the paper.

> **Updated 2026-12-05 (M4 closed, `ccfc738`).** The design below is unchanged. The ~86k
> projection has been replaced by the real numbers; see "Realised vs projected".

## The problem the numbers exposed

Tiling everything over the land tiles × 8 warm seasons is both infeasible and the wrong goal:
- One peak date alone (2023-08-13) across all land tiles gave ~7,100 kept patches, already
  more than the old "~6,000" target. That target was a single cloud-filtered ROI snapshot
  under the old 5-tile Delta scope and was never meant to be multiplied across tiles, dates
  and years.
- All of 2023 (19 composite dates), keeping **every** event patch → **92,444/yr** → ~740k
  over 8 years → ~570 GB of embeddings, about 7× the §10.3 80 GB envelope.
- The blow-up comes from **drought (class 1): 66,359/yr**. Drought covers broad areas of the
  Nile/Sahel margin, so most land patches are in drought on most dates. **Compound (class 3),
  the real §4.4/R7 target, is rare: 3,045/yr.** "Keep all events" over-keeps the wrong class.

## The rule (D7)

**Temporal: one central date per (tile, MODIS composite window).** Each M3 `label_*.tif` is
one 16-day composite. 05b takes the least-cloudy HLS acquisition in that window as the
sample's central date. Without this, HLS's ~2–3 day revisit would multiply each window about
6×. That gives about 19 composite dates per year.

**Spatial / class: per-class keep probability.** A patch's class is
compound > heat > drought > none over its label window. The patch is kept with probability
`keep_prob[class]`:

| class | keep_prob | rationale |
|-------|-----------|-----------|
| 3 compound | **1.00** | rare target (§4.4, R7 lead time): keep every one |
| 2 heat | 0.40 | moderately common single-hazard negative |
| 1 drought | 0.04 | covers broad areas and dominates raw counts, so subsample hard |
| 0 none | 0.015 | background |

The keep decision is a deterministic hash of `(sample_id, seed=20260519)`, so it is
reproducible and does not depend on processing order.

## Realised vs projected

| | Projected (2023 labels × 8) | **Realised (M4 final)** |
|---|---|---|
| Members (train+val+test) | ~86,160 | **21,587** |
| Per year | 10,770 | 1,576 – 3,938 (mean ~2,700) |
| Compound share of selected samples | 28.3% | **14.09%** |
| Embeddings @ 770 KB/sample (§6.1 figure) | 66.3 GB | **~16.6 GB** (~8.7 GB at raw 196×1024 fp16) |

**Members by year:** 2017 2,049 · 2018 2,286 · 2019 1,576 · 2020 2,755 · 2021 3,938 ·
2022 3,487 · 2023 2,690 · 2024 2,806.

**Why the real dataset is about 4× smaller than projected.** Only the first factor below was
measured directly; the others contribute but were not quantified one by one:
1. **Buffer exclusion (§4.5 spacing): 14,962 samples (41%) of the 36,549 in-ROI packaged
   samples** are `buffer` and are not members. The projection ignored splits entirely.
2. **Out-of-ROI drop:** 05b does not clip to the ROI. Patches with out-of-ROI centres are
   dropped at packaging, which hits T37 tiles hardest.
3. **Real imagery availability:** the projection counted label cells. In practice a window
   with no usable clear scene gives nothing, and 05b's cloud and valid-pixel filters drop
   more patches.
4. **Thin pre-2020 coverage:** fewer Sentinel-2 overpasses (S2B only from mid-2017), CMR
   instability, and some tiles with no store at all in early years.
5. **2023 was a strong year for compound events** (Mediterranean MHW). Projecting it × 8
   overstated compound, so the realised compound share is 14% rather than 28%.

The dataset fits comfortably inside the budget, and the rare class is still heavily enriched
relative to its 0.69% natural prevalence.

## Natural label prevalence (the §4.4 gate; not the sample mix)

The gate is judged on **natural label prevalence over valid land**, pooled over all years,
from each `data/interim/labels_<year>/prevalence.csv`. The enriched sample mix above is a
property of the sampler and **must not** be read as the gate.

| year | drought | heat | compound |
|---|---|---|---|
| 2017 | 29.80% | 1.99% | 0.42% |
| 2018 | 18.81% | 5.56% | 0.23% |
| 2019 | 23.68% | 0.70% | 0.35% |
| 2020 | 35.74% | 3.04% | 0.75% |
| 2021 | 56.49% | 4.60% | 1.28% |
| 2022 | 16.65% | 7.64% | 0.44% |
| 2023 | 30.46% | 3.19% | 0.75% |
| 2024 | 62.60% | 1.03% | 1.25% |
| **pooled** | **34.545%** | **3.511%** | **0.691% → PASS** ([0.5%, 8%]) |

Pooled "none" is 61.253%. Several single years fall below 0.5%; that is expected, because
§4.4 is defined on the full dataset. The year-to-year spread follows the climate signal in the
labels (2021 and 2024 have the most drought; 2023 had the Mediterranean MHW; 2018 and 2022
have the least compound).

## Why this is PRD-faithful and defensible in the paper

- **Budget:** the only selection that fits §6.1 / §10.3 at full-ROI scope.
- **Science:** keeping every compound patch preserves the rare target for the §4.4 gate and
  the R7 lead-time analysis. Balanced negatives (drought-only, heat-only, none) are the hard
  contrasts the model must learn to tell apart from compound.
- **Reproducibility:** the keep decision is a deterministic function of the public M3 labels,
  the seed and these rates.
- **Honesty:** enriching a rare class is standard practice in rare-event segmentation.
  Pixel-level imbalance is handled separately by the class weights
  (`configs/class_weights_v1.json`, median-freq `[1.2279, 0.8435, 0.806, 1.882]`).

## Reproduce

Selection runs inside `05b_tile.py` for each (tile, year), driven by `tile_dataset.py`:

```
uv run python scripts/data/tile_dataset.py --years <year>        # per year, resumable
uv run python scripts/data/package_dataset.py --year <year>
uv run python scripts/data/assemble_dataset.py
uv run python scripts/data/check_gate.py --json-out configs/gate_v1.json
```

`scripts/data/select_samples.py` still previews size, class mix and embedding GB from labels
alone (`--keep-*` are the tuning knobs). The `configs/keeplist_v1.json` it wrote earlier was
built from 2023 only and may now be unused (to be checked; see `DEVIATIONS_AND_DEFERRED.md` Y8).

## Caveats

- Single-date imagery (T=1), not the PRD's T=3 cube: see `DEVIATIONS_AND_DEFERRED.md` C3 / X2.
- Patch labels are close to uniform because labels are on a 0.05° grid (B1).
- Label-date coverage differs by year (19 dates for most years, 23 for 2022) (B5).
