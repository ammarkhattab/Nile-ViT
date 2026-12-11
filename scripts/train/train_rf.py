# ruff: noqa: B008
"""Random Forest baseline on per-patch features (M6).

Fits scikit-learn's RandomForestClassifier on the patch features of
``nilevit.models.rf_features`` (meteo summaries + HLS band statistics, the same inputs
the deep baselines see) against each patch's majority label, then broadcasts class
probabilities to every pixel and scores them with the shared PRD 7.1 metrics.

Usage:
    uv run python scripts/train/train_rf.py
    uv run python scripts/train/train_rf.py --protocol temporal --wandb
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)
EVAL_SPLITS = {"spatial": ("validation", "test"), "temporal": ("validation", "test", "ood_time")}


@app.command()
def main(
    protocol: str = typer.Option("spatial", help="spatial | temporal (R5)."),
    source: str = typer.Option("ammarkhattab/nile-compound-2017-2024"),
    n_estimators: int = typer.Option(500),
    min_samples_leaf: int = typer.Option(2),
    seed: int = typer.Option(20260519),
    n_jobs: int = typer.Option(-1),
    out_dir: Path = typer.Option(Path("runs")),
    cache_dir: str | None = typer.Option(None, help="HF datasets cache (put it on D:)."),
    wandb: bool = typer.Option(False, "--wandb/--no-wandb"),
    wandb_entity: str | None = typer.Option(None),
) -> None:
    """Fit the RF on the train split and score validation and held-out splits."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    from nilevit.data import nile_compound as nc
    from nilevit.eval.metrics import SegmentationMetrics, flat_metrics
    from nilevit.models.rf_features import dataset_features, feature_names
    from nilevit.train.loop import git_sha

    run_name = f"random_forest-{protocol}-{seed}-{dt.date.today():%Y%m%d}"
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train = nc.NileCompound(source, "train", protocol=protocol, cache_dir=cache_dir)
    x, y = dataset_features(train)
    keep = y >= 0
    typer.echo(f"{run_name}: {int(keep.sum())} train patches, {x.shape[1]} features")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
        ),
    )
    model.fit(x[keep], y[keep])
    classes = list(model.classes_)

    results = {
        "run_name": run_name,
        "model": "random_forest",
        "protocol": protocol,
        "git_sha": git_sha(),
        "n_features": int(x.shape[1]),
        "splits": {},
    }
    for split in EVAL_SPLITS[protocol]:
        ds = nc.NileCompound(source, split, protocol=protocol, cache_dir=cache_dir)
        xs, _, labels = dataset_features(ds, keep_labels=True)
        proba = np.zeros((len(xs), 4))
        proba[:, classes] = model.predict_proba(xs)
        metrics = SegmentationMetrics()
        for start in range(0, len(xs), 64):
            p = proba[start : start + 64]
            lab = labels[start : start + 64]
            pixel = np.broadcast_to(p[:, :, None, None], (*p.shape, *lab.shape[1:]))
            metrics.update(pixel, lab, probabilities=True)
        r = metrics.compute()
        results["splits"][split] = {"n": len(ds), **r}
        typer.echo(
            f"{split}: macro-F1 {r['macro_f1']:.4f}  compound F1 {r['f1'][3]:.4f}  "
            f"compound PR-AUC {r['compound_pr_auc']:.4f}  mIoU {r['miou']:.4f}"
        )

    importances = model[-1].feature_importances_
    top = sorted(zip(feature_names(), importances, strict=True), key=lambda t: -t[1])[:15]
    results["top_features"] = [[n, round(float(v), 4)] for n, v in top]
    results["best_val_macro_f1"] = results["splits"]["validation"]["macro_f1"]
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    typer.echo("top features: " + ", ".join(n for n, _ in top[:8]))
    if wandb:
        import wandb as wb

        run = wb.init(
            project="nile-vit",
            entity=wandb_entity,
            name=run_name,
            config={
                "model": "random_forest",
                "protocol": protocol,
                "seed": seed,
                "n_estimators": n_estimators,
                "git_sha": git_sha(),
            },
        )
        for split, r in results["splits"].items():
            run.summary.update(flat_metrics(r, prefix=f"{split}/"))
        run.finish()
    typer.echo(f"wrote {run_dir / 'results.json'}")


if __name__ == "__main__":
    app()
