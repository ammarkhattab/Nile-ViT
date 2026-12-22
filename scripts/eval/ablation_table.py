# ruff: noqa: B008
"""The M8 report: ablation table with 95% CIs, paired comparisons, R3/R4 verdicts, bar chart.

Reads the runs listed in ``nilevit.ablation`` and writes ``ABLATIONS.md``,
``ablations.json`` and ``ablations.png``. Works on a partly finished queue (it says what is
missing), but only a complete 24-run grid passes the M8 gate.

Usage:
    uv run python scripts/eval/ablation_table.py --runs runs --out docs/ablations
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from nilevit.ablation import (
    ARMS,
    BASELINE_NAME,
    GRID_BACKBONES,
    GRID_FUSIONS,
    SAMPLES_FILE,
    SEEDS,
    Run,
)
from nilevit.eval.bootstrap import METRICS, Interval, PairedBootstrap

app = typer.Typer(add_completion=False, help=__doc__)

BASELINE = "lstm_m6"
R3_PP, R4_PP = 0.05, 0.03  # PRD 2.1
# Fixed before any M8 result: the PRD's default model, not the best arm on the test set.
HEADLINE_ARM = "prithvi/cross_attn"
SERIES = {"prithvi": "#257de0", "clay": "#f47230"}
INK, INK_2, GRID_LINE = "#191919", "#666666", "#e7e7e7"
FUSION_LABELS = {
    "cross_attn": "Cross-attention",
    "late_concat": "Late concat",
    "film": "FiLM",
    "early_concat": "Early concat",
}


def load_samples(folder: Path, key: str = "confusion") -> tuple[np.ndarray, np.ndarray]:
    with np.load(folder / SAMPLES_FILE) as z:
        return z["sample_id"], z[key]


def collect(runs: Path) -> tuple[dict[str, list], dict[str, list[int]]]:
    """(arm -> per-seed samples, arm -> finished seeds). ``<arm>#meteo_head`` holds the same
    runs scored on their meteo head alone."""
    data: dict[str, list] = {}
    seeds: dict[str, list[int]] = {}
    for arm in ARMS:
        have = [s for s in SEEDS if Run(arm, s).finished(runs)]
        seeds[arm.key] = have
        if have:
            folders = [runs / arm.run_name(s) for s in have]
            data[arm.key] = [load_samples(f) for f in folders]
            if arm.key != "meteo_only":
                data[f"{arm.key}#meteo_head"] = [
                    load_samples(f, "confusion_meteo_head") for f in folders
                ]
    if (runs / BASELINE_NAME / SAMPLES_FILE).exists():
        data[BASELINE] = [load_samples(runs / BASELINE_NAME)]
    return data, seeds


def fmt(i: Interval, *, signed: bool = False) -> str:
    s = "+" if signed else ""
    return f"{i.estimate:{s}.3f} [{i.low:{s}.3f}, {i.high:{s}.3f}]"


def comparisons(boot: PairedBootstrap) -> list[tuple[str, str, str]]:
    """(description, a, b) for every pair whose two arms are both present."""
    p, c = "prithvi/", "clay/"
    pairs = [
        ("**R3** fused (default) vs meteo-only control", HEADLINE_ARM, "meteo_only"),
        ("**R3** fused (default) vs M6 LSTM baseline", HEADLINE_ARM, BASELINE),
        ("**R4** cross-attention vs late concat, Prithvi", p + "cross_attn", p + "late_concat"),
        ("**R4** cross-attention vs late concat, Clay", c + "cross_attn", c + "late_concat"),
        ("Meteo-only control vs M6 LSTM baseline (recipe alone)", "meteo_only", BASELINE),
        ("Meteo skip vs no skip", HEADLINE_ARM, "noskip"),
        ("No skip vs meteo-only control", "noskip", "meteo_only"),
    ]
    pairs += [
        (f"{FUSION_LABELS[f]}, {b.capitalize()} vs meteo-only control", f"{b}/{f}", "meteo_only")
        for b in GRID_BACKBONES
        for f in GRID_FUSIONS
        if f"{b}/{f}" != HEADLINE_ARM
    ]
    pairs += [(f"Clay vs Prithvi, {FUSION_LABELS[f]}", c + f, p + f) for f in GRID_FUSIONS]
    pairs.append(
        ("Fused output vs its own meteo head (default)", HEADLINE_ARM, HEADLINE_ARM + "#meteo_head")
    )
    return [x for x in pairs if x[1] in boot.draws and x[2] in boot.draws]


def verdict(diff: Interval, threshold: float) -> str:
    """PRD 7.3: a claim also needs the CI on the difference to exclude zero."""
    size = f"needs ≥ +{100 * threshold:.0f} pp, got {100 * diff.estimate:+.1f} pp"
    if diff.estimate >= threshold and diff.low > 0:
        return f"met ({size}, CI excludes 0)"
    why = "" if diff.low > 0 else ", CI includes 0" if diff.high >= 0 else ", CI below 0"
    return f"not met ({size}{why})"


def report(boot: PairedBootstrap, seeds: dict[str, list[int]]) -> str:
    grid = [a for a in ARMS if a.grid]
    n_done = sum(len(seeds[a.key]) for a in grid)
    n_need = len(grid) * len(SEEDS)
    gate = "PASS" if n_done == n_need else f"INCOMPLETE ({n_done} of {n_need} grid runs)"
    lines = [
        "# M8 ablations",
        "",
        f"**M8 gate: {gate}**",
        "",
        f"Spatial test split, {boot.n_samples:,} patches in {boot.n_tiles} MGRS tiles. Scores are "
        "means over seeds. Brackets are 95% intervals from a paired bootstrap over tiles "
        "(10,000 resamples); they cover which tiles were tested, not training randomness, which "
        "is the ± column (SD over seeds). All seeds of a row warm-start from the same M6 LSTM "
        "checkpoint, so ± leaves out the LSTM's own training variation.",
        "",
        "| Arm | Seeds | Macro-F1 [95% CI] | ± | Compound F1 [95% CI] | ± |",
        "|---|---|---|---|---|---|",
    ]
    rows = [(a.key, a.label, len(seeds[a.key])) for a in ARMS]
    if BASELINE in boot.draws:
        rows.append((BASELINE, "M6 LSTM baseline (single run)", 1))
    for key, label, n in rows:
        if key not in boot.draws:
            lines.append(f"| {label} | 0 | - | - | - | - |")
            continue
        score, sd = boot.score(key), boot.seed_sd(key)
        cells = []
        for m in METRICS:
            cells += [fmt(score[m]), "-" if sd[m] is None else f"{sd[m]:.3f}"]
        lines.append(f"| {label} | {n} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Paired differences",
        "",
        "First minus second. **Bold** = the interval excludes 0. There are many comparisons and "
        "no multiplicity correction, so an isolated bold row outside R3 and R4 is weak evidence.",
        "",
        "| Comparison | Δ macro-F1 [95% CI] | Δ compound F1 [95% CI] |",
        "|---|---|---|",
    ]
    for text, a, b in comparisons(boot):
        d = boot.difference(a, b)
        cells = [
            f"**{fmt(d[m], signed=True)}**" if d[m].excludes_zero else fmt(d[m], signed=True)
            for m in METRICS
        ]
        lines.append(f"| {text} | " + " | ".join(cells) + " |")
    lines += ["", "## PRD requirements (findings, not gates)", ""]
    checks = [
        ("R3, fusion vs meteo-only control (macro-F1)", HEADLINE_ARM, "meteo_only", 0, R3_PP),
        ("R3, fusion vs M6 LSTM baseline (macro-F1)", HEADLINE_ARM, BASELINE, 0, R3_PP),
        ("R4, cross-attention vs late concat (compound F1, Prithvi)",
         HEADLINE_ARM, "prithvi/late_concat", 1, R4_PP),
    ]  # fmt: skip
    for text, a, b, m, threshold in checks:
        if a in boot.draws and b in boot.draws:
            result = verdict(boot.difference(a, b)[METRICS[m]], threshold)
        else:
            result = "runs missing"
        lines.append(f"- **{text}:** {result}")
    return "\n".join(lines) + "\n"


def bar_chart(boot: PairedBootstrap, path: Path) -> None:
    """PRD 7.4 figure 3: fusion x {macro-F1, compound F1}, one bar per backbone."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    width = 0.32
    for ax, metric, title in zip(axes, METRICS, ("Macro-F1", "Compound F1"), strict=True):
        for k, backbone in enumerate(GRID_BACKBONES):
            for x, fusion in enumerate(GRID_FUSIONS):
                key = f"{backbone}/{fusion}"
                if key not in boot.draws:
                    continue
                s = boot.score(key)[metric]
                pos = x + (k - 0.5) * (width + 0.03)
                ax.bar(pos, s.estimate, width, color=SERIES[backbone], zorder=2,
                       label=backbone.capitalize() if x == 0 else None)  # fmt: skip
                ax.vlines(pos, s.low, s.high, color=INK, lw=1.2, zorder=3)
                ax.text(pos, s.high + 0.012, f"{s.estimate:.2f}", ha="center", va="bottom",
                        fontsize=8, color=INK)  # fmt: skip
        if "meteo_only" in boot.draws:
            ref = boot.score("meteo_only")[metric].estimate
            ax.axhline(ref, color=INK_2, lw=1.5, ls=(0, (6, 4)), zorder=4)
            ax.annotate(f"Meteo only\n{ref:.2f}", (1.01, ref), xycoords=("axes fraction", "data"),
                        va="center", fontsize=8, color=INK_2)  # fmt: skip
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(range(len(GRID_FUSIONS)), [FUSION_LABELS[f] for f in GRID_FUSIONS])
        ax.tick_params(colors=INK_2, labelsize=9, length=0)
        ax.grid(axis="y", color=GRID_LINE, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(INK_2)
    shown = [boot.score(f"{b}/{f}")[m].high for b in GRID_BACKBONES for f in GRID_FUSIONS
             for m in METRICS if f"{b}/{f}" in boot.draws]  # fmt: skip
    axes[0].set_ylim(0, max(shown, default=0.9) + 0.08)  # room for the value labels
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper right", ncols=2, frameon=False, fontsize=9)
    fig.supxlabel(
        "Spatial test, mean over seeds. Vertical lines: 95% CI, bootstrap over MGRS tiles.",
        fontsize=8, color=INK_2,
    )  # fmt: skip
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def as_json(boot: PairedBootstrap, seeds: dict[str, list[int]]) -> dict:
    return {
        "n_samples": boot.n_samples,
        "n_tiles": boot.n_tiles,
        "seeds": seeds,
        "arms": {
            k: {
                "seed_scores": boot.seed_scores[k].tolist(),
                **{m: vars(i) for m, i in boot.score(k).items()},
            }
            for k in boot.draws
        },
        "differences": [
            {"a": a, "b": b, **{m: vars(i) for m, i in boot.difference(a, b).items()}}
            for _, a, b in comparisons(boot)
        ],
    }


@app.command()
def main(
    runs: Path = typer.Option(Path("runs"), help="Folder of run directories."),
    out: Path = typer.Option(Path("docs/ablations"), help="Output folder."),
    resamples: int = typer.Option(10_000, help="PRD 7.3: 10,000."),
) -> None:
    data, seeds = collect(runs)
    if not any(seeds.values()):
        raise typer.BadParameter(f"no finished M8 run under {runs}")
    boot = PairedBootstrap(data, resamples=resamples)
    text = report(boot, seeds)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ABLATIONS.md").write_text(text, encoding="utf-8")
    (out / "ablations.json").write_text(json.dumps(as_json(boot, seeds), indent=2) + "\n", "utf-8")
    bar_chart(boot, out / "ablations.png")
    typer.echo(text)
    typer.echo(f"wrote {out / 'ABLATIONS.md'}, ablations.json, ablations.png")


if __name__ == "__main__":
    app()
