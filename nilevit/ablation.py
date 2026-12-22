"""The M8 ablation grid (PRD 13): which runs exist, what they are called, how they are launched.

Shared by ``scripts/train/run_ablations.py`` (trains them) and
``scripts/eval/ablation_table.py`` (reports them), so the two cannot disagree.

Every run uses the M7 run 3a recipe (``configs/model/nile_vit_v0_lstm.yaml``: LSTM meteo encoder
warm-started from the M6 LSTM, meteo logit skip, focal + Dice + aux loss):

- **grid**: 4 fusions x 2 backbones x 3 seeds = 24 runs, the PRD's M8 gate;
- **controls** (decided by Ammar 2026-12-21): ``meteo_only`` (no image path, same loss) and
  ``noskip`` (cross-attention on Prithvi without the skip), 3 seeds each.

The Prithvi cross-attention run at the first seed *is* M7 run 3a and keeps its name, so it is
re-scored rather than retrained.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_CONFIG = "configs/model/nile_vit_v0_lstm.yaml"
SEEDS = (20260519, 20260520, 20260521)
GRID_FUSIONS = ("cross_attn", "late_concat", "film", "early_concat")
GRID_BACKBONES = ("prithvi", "clay")
SAMPLES_FILE = "test_samples.npz"
BASELINE_NAME = "lstm_meteo-m6-baseline-spatial-20260519"


@dataclass(frozen=True)
class Arm:
    """One configuration; three runs of it (one per seed) make a table row."""

    key: str
    label: str
    args: tuple[str, ...]
    stem: str  # run name without the seed
    grid: bool = True

    def run_name(self, seed: int) -> str:
        return f"{self.stem}-spatial-{seed}-colab"


def _grid_arm(fusion: str, backbone: str) -> Arm:
    tag = "" if backbone == "prithvi" else f"-{backbone}"
    return Arm(
        key=f"{backbone}/{fusion}",
        label=f"{fusion} ({backbone})",
        args=("--fusion", fusion, "--backbone", backbone),
        stem=f"nile_vit-{fusion}{tag}-r16-lstm-warm",
    )


ARMS: tuple[Arm, ...] = (
    *(_grid_arm(f, b) for b in GRID_BACKBONES for f in GRID_FUSIONS),
    Arm("meteo_only", "meteo only (control)", ("--meteo-only",),
        "nile_vit-meteo_only-lstm-warm", grid=False),
    Arm("noskip", "cross_attn (prithvi), no meteo skip (control)",
        ("--fusion", "cross_attn", "--backbone", "prithvi", "--no-meteo-skip"),
        "nile_vit-cross_attn-r16-lstm-warm-noskip", grid=False),
)  # fmt: skip


@dataclass(frozen=True)
class Run:
    arm: Arm
    seed: int

    @property
    def name(self) -> str:
        return self.arm.run_name(self.seed)

    def finished(self, runs_dir: Path) -> bool:
        """Trained, scored on the whole test split, and with its per-patch file written."""
        import json

        folder = runs_dir / self.name
        results = folder / "results.json"
        if not results.exists() or not (folder / SAMPLES_FILE).exists():
            return False
        return bool(json.loads(results.read_text(encoding="utf-8")).get("complete"))


def queue() -> list[Run]:
    """All 30 runs, one full pass over the arms per seed (controls first), so that stopping
    early still leaves a complete comparison at fewer seeds."""
    order = sorted(ARMS, key=lambda a: a.grid)
    return [Run(arm, seed) for seed in SEEDS for arm in order]


__all__ = ["ARMS", "BASELINE_NAME", "BASE_CONFIG", "SAMPLES_FILE", "SEEDS", "Arm", "Run", "queue"]
