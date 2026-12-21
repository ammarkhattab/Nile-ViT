# Nile-ViT

> A parameter-efficient multimodal Vision Transformer for detecting **compound** heat–drought–vegetation-stress events over the Nile Delta and Eastern Mediterranean.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**Status:** 🚧 Pre-Phase-1 — repository bootstrapped, implementation in progress.

---

## What this is

Nile-ViT fuses (a) Sentinel-2 / HLS satellite imagery encoded by a LoRA-fine-tuned [Prithvi-EO-2.0](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M) geospatial foundation model with (b) co-located ERA5 + CHIRPS meteorological time series, via cross-attention, to detect *compound* climate-extreme events (drought ∧ heatwave ∧ vegetation stress) at the pixel level.

The contribution is twofold:

1. **A new public benchmark** — `nile-compound-2017-2024`, the first labeled compound-extreme dataset for the Nile Delta / Eastern Mediterranean.
2. **A parameter-efficient multimodal architecture** trained on consumer hardware (a single GTX 1650 plus free Colab T4) using LoRA on Prithvi-EO-2.0.

See [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) for the strategic plan and [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md) for the build spec.

---

## Quickstart

Requires **Python 3.11** and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ammarkhattab/Nile-ViT.git
cd Nile-ViT
uv sync --extra dev
uv run pytest -q
```

A successful smoke test confirms the toolchain is wired up. Heavier capabilities (data download, model training, demo) require credentials for NASA Earthdata, Copernicus CDS, Hugging Face, and W&B — see [`docs/INSTALL.md`](docs/INSTALL.md) (TODO).

---

## Project layout

```
Nile-ViT/
├── nilevit/         # importable Python package
├── configs/         # TerraTorch / experiment YAMLs
├── scripts/         # data download, training, evaluation entry points
├── notebooks/       # exploratory + paper figures
├── tests/           # unit + smoke tests
├── docs/            # project plan, design doc, data card, model card
├── demo/            # Gradio app (HF Space)
└── paper/           # LaTeX source
```

---

## Baselines (M6)

Spatial split (PRD 4.5), test set: 4,442 patches from held-out 1-degree blocks. Pixel-level scores;
macro-F1 is over drought, heat and compound (class 0 excluded, PRD 7.1). Seed 20260519; all runs in
W&B project `nile-vit`.

| Model | Input | Macro-F1 | F1 drought | F1 heat | F1 compound | PR-AUC compound | mIoU | κ |
|---|---|---|---|---|---|---|---|---|
| LSTM (2-layer) | meteo, 90 days | **0.556** | 0.565 | 0.600 | 0.504 | 0.573 | 0.386 | 0.371 |
| Random Forest | per-patch meteo + band stats | 0.437 | 0.518 | 0.579 | 0.215 | 0.552 | 0.292 | 0.298 |
| ResNet-50 (scratch) | HLS, single date | 0.316 | 0.257 | 0.352 | 0.340 | 0.272 | 0.189 | 0.045 |
| Prithvi-EO-2.0-300M linear probe | HLS, single date | 0.308 | 0.362 | 0.235 | 0.327 | 0.297 | 0.183 | 0.067 |
| ViT-S/16 (scratch) | HLS, single date | 0.301 | 0.266 | 0.382 | 0.255 | 0.247 | 0.179 | 0.040 |

Notes:

- Single-date imagery alone barely beats chance (κ < 0.07), while meteorology carries most of the
  signal. The image pipeline itself is sound (ResNet-50 memorises a 96-patch subset); the labels are
  climate anomalies that one HLS snapshot does not reveal, which is the gap the fused model targets.
- The labels are built from the same ERA5-Land Tmax that feeds the `chirts_*` meteo channels, so the
  meteo-only rows partly benefit from input-label overlap (see `docs/DEVIATIONS_AND_DEFERRED.md`).
- A second LSTM run (batch 256 on Colab instead of 64) scored 0.520 macro-F1, a guide to run-to-run
  spread. Regenerate the table from run folders with `scripts/eval/baselines_table.py`.

**Nile-ViT v0 (M7).** Prithvi-EO-2.0 + LoRA fused with the LSTM meteo encoder (warm-started from the
LSTM baseline): test macro-F1 **0.582**, compound F1 **0.527**, compound PR-AUC 0.598. Its meteo head
alone scores 0.584, so with single-date imagery the gain comes from the training recipe, not from
the images. Details in `docs/PROJECT_STATUS.md` (M7 closure evidence).

---

## Roadmap

| Milestone | What | Status |
|---|---|---|
| M0 | Repo bootstrapped, CI green | ✅ done |
| M1 | TerraTorch + Prithvi-EO-2.0 smoke test on Colab | ✅ done |
| M2–M5 | Data pipeline + HF dataset release | ✅ done |
| M6 | Baselines table | ✅ done ([table](#baselines-m6)) |
| M7 | Nile-ViT v0 trained | ✅ done (0.582 macro-F1; imagery adds ≈ 0, see below) |
| M11 | Public Gradio demo | ⏳ pending |
| M13 | CCAI workshop submission | ⏳ pending |

Full milestone list with acceptance criteria: [`docs/TECHNICAL_DESIGN.md §13`](docs/TECHNICAL_DESIGN.md).

---

## Citation

If you use Nile-ViT or its dataset in your work, please cite:

```bibtex
@misc{khattab2026nilevit,
  title  = {Nile-ViT: A Parameter-Efficient Multimodal Vision Transformer for
            Detecting Compound Heat-Drought-Vegetation-Stress Events over the
            Nile Delta and Eastern Mediterranean},
  author = {Khattab, Ammar},
  year   = {2026},
  url    = {https://github.com/ammarkhattab/Nile-ViT}
}
```

---

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
