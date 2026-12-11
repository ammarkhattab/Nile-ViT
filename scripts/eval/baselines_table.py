# ruff: noqa: B008
"""Collect ``runs/*/results.json`` into the M6 baselines table (markdown).

One row per (model, protocol), taking the newest run of each. Columns follow PRD 7.1:
macro-F1 over drought/heat/compound (the headline), per-class F1, compound PR-AUC,
mIoU and kappa, for the protocol's held-out split(s).

Usage:
    uv run python scripts/eval/baselines_table.py --runs runs
    uv run python scripts/eval/baselines_table.py --runs runs --out docs/BASELINES.md
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)

ORDER = ["random_forest", "lstm_meteo", "resnet50", "vit_s16", "prithvi_probe"]
LABELS = {
    "random_forest": "Random Forest (patch features)",
    "lstm_meteo": "LSTM (meteo only)",
    "resnet50": "ResNet-50 (imagery, scratch)",
    "vit_s16": "ViT-S/16 (imagery, scratch)",
    "prithvi_probe": "Prithvi-EO-2.0 linear probe (imagery)",
}
SPLITS = {"spatial": ["test"], "temporal": ["test", "ood_time"]}


def latest_runs(runs: Path) -> dict[tuple[str, str], dict]:
    """Newest results.json per (model, protocol), by the run name's date then mtime."""
    found: dict[tuple[str, str], tuple[tuple, dict]] = {}
    for path in runs.glob("*/results.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        key = (r["model"], r["protocol"])
        rank = (r["run_name"].rsplit("-", 1)[-1], path.stat().st_mtime)
        if key not in found or rank > found[key][0]:
            found[key] = (rank, r)
    return {k: v for k, (_, v) in found.items()}


def fmt(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def table(results: dict[tuple[str, str], dict], protocol: str) -> str:
    header = (
        "| Model | Split | n | Macro-F1 | F1 drought | F1 heat | F1 compound "
        "| PR-AUC compound | mIoU | κ |"
    )
    lines = [header, "|" + "---|" * 10]
    models = sorted(
        {m for m, p in results if p == protocol},
        key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m),
    )
    for model in models:
        r = results[(model, protocol)]
        for split in SPLITS[protocol]:
            s = r["splits"].get(split)
            if s is None:
                continue
            f1 = s["f1"]
            lines.append(
                f"| {LABELS.get(model, model)} | {split} | {s['n']:,} | **{fmt(s['macro_f1'])}** "
                f"| {fmt(f1[1])} | {fmt(f1[2])} | {fmt(f1[3])} | {fmt(s.get('compound_pr_auc'))} "
                f"| {fmt(s['miou'])} | {fmt(s['kappa'])} |"
            )
    return "\n".join(lines)


@app.command()
def main(
    runs: Path = typer.Option(Path("runs"), help="Folder of run directories."),
    out: Path | None = typer.Option(None, help="Write the markdown here too."),
) -> None:
    results = latest_runs(runs)
    if not results:
        raise typer.BadParameter(f"no results.json under {runs}")
    parts = []
    for protocol, title in (
        ("spatial", "Spatial split (PRD 4.5)"),
        ("temporal", "Temporal split (R5)"),
    ):
        if any(p == protocol for _, p in results):
            parts.append(f"### {title}\n\n{table(results, protocol)}\n")
    text = (
        "Macro-F1 is over drought, heat and compound (class 0 excluded, PRD 7.1). "
        "Pixel-level scores; nodata pixels ignored.\n\n" + "\n".join(parts)
    )
    typer.echo(text)
    if out:
        out.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {out}")


if __name__ == "__main__":
    app()
