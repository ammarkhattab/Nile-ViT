# ruff: noqa: B008
"""Train and evaluate one M6 baseline (PRD 13, M6).

Reads defaults from ``configs/model/baselines/<model>.yaml``; any option given on the
command line overrides them. Trains with early stopping on validation macro-F1, then
scores the best checkpoint on the protocol's held-out splits and writes
``runs/<run>/results.json`` (and the W&B summary, with ``--wandb``).

Usage:
    uv run python scripts/train/train_baseline.py lstm_meteo
    uv run python scripts/train/train_baseline.py resnet50 --protocol temporal --wandb
    uv run python scripts/train/train_baseline.py prithvi_probe \
        --source data/hf/nile-compound-2017-2024
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)

CONFIG_DIR = Path("configs/model/baselines")
EVAL_SPLITS = {"spatial": ("test",), "temporal": ("test", "ood_time")}


def load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_image_norm(kind: str, source: str, cache: Path, protocol: str):
    """``prithvi`` | ``dataset`` (train-split stats, cached as JSON) | a JSON path."""
    from nilevit.data import nile_compound as nc

    if kind != "dataset":
        return nc.load_image_norm(kind)
    if not cache.exists():
        train = nc.NileCompound(source, "train", protocol="spatial")
        norm = nc.image_band_stats(train, max_samples=2000)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps({"mean": norm.mean, "std": norm.std, "fit": "spatial train, 2000 samples"})
            + "\n",
            encoding="utf-8",
        )
        typer.echo(f"wrote {cache} (band stats from 2,000 spatial-train samples)")
    return nc.load_image_norm(cache)


@app.command()
def main(
    model: str = typer.Argument(..., help="resnet50 | vit_s16 | prithvi_probe | lstm_meteo"),
    protocol: str = typer.Option("spatial", help="spatial | temporal (R5)."),
    source: str = typer.Option(
        "ammarkhattab/nile-compound-2017-2024", help="Hub repo id or local release folder."
    ),
    config: Path | None = typer.Option(
        None, help="YAML; default configs/model/baselines/<model>.yaml"
    ),
    epochs: int | None = typer.Option(None),
    batch_size: int | None = typer.Option(None),
    lr: float | None = typer.Option(None),
    grad_accum: int = typer.Option(1, help="Gradient accumulation (2 on a GTX 1650)."),
    num_workers: int = typer.Option(2),
    seed: int = typer.Option(20260519),
    max_steps_per_epoch: int | None = typer.Option(None, help="Cap steps (smoke runs)."),
    wandb: bool = typer.Option(False, "--wandb/--no-wandb", help="Log to W&B project nile-vit."),
    wandb_entity: str | None = typer.Option(None),
    out_dir: Path = typer.Option(Path("runs")),
    image_norm_cache: Path = typer.Option(Path("configs/image_norm_v1.json")),
    meteo_norm: Path = typer.Option(Path("configs/meteo_norm_v1.json")),
    class_weights: Path | None = typer.Option(
        Path("configs/class_weights_v1.json"), help="Median-frequency weights; omit for none."
    ),
    cache_dir: str | None = typer.Option(None, help="HF datasets cache (put it on D:)."),
    pretrained: bool = typer.Option(True, "--pretrained/--random-init", help="Prithvi only."),
    run_name: str | None = typer.Option(None, help="Default <model>-<protocol>-<seed>-<date>."),
    resume: bool = typer.Option(False, help="Continue <out-dir>/<run-name>/last.pt."),
    amp_dtype: str = typer.Option("auto", help="auto (bf16 on L4/A100) | bf16 | fp16."),
) -> None:
    """Train one baseline, then evaluate it on the held-out split(s)."""
    from nilevit.data import nile_compound as nc
    from nilevit.models.baselines import build_model, count_parameters
    from nilevit.train.loop import TrainConfig, evaluate, fit, load_best
    from nilevit.train.losses import load_class_weights

    cfg_path = config or CONFIG_DIR / f"{model}.yaml"
    spec = load_yaml(cfg_path) if cfg_path.exists() else {"model": model}
    if spec.get("model", model) != model:
        raise typer.BadParameter(f"{cfg_path} is for {spec['model']!r}, not {model!r}")
    model_args = dict(spec.get("model_args") or {})
    if model == "prithvi_probe":
        model_args["pretrained"] = pretrained

    image_norm = resolve_image_norm(
        spec.get("image_norm", "prithvi"), source, image_norm_cache, protocol
    )
    m_norm = nc.load_meteo_norm(meteo_norm)
    common = {
        "protocol": protocol,
        "image_norm": image_norm,
        "meteo_norm": m_norm,
        "cache_dir": cache_dir,
        "with_image": bool(spec.get("use_image", True)),
    }
    train_ds = nc.NileCompound(
        source, "train", train_augment=bool(spec.get("augment", False)), seed=seed, **common
    )
    val_ds = nc.NileCompound(source, "validation", **common)

    run_name = run_name or f"{model}-{protocol}-{seed}-{dt.date.today():%Y%m%d}"
    cfg = TrainConfig(
        run_name=run_name,
        epochs=epochs or int(spec.get("epochs", 60)),
        batch_size=batch_size or int(spec.get("batch_size", 16)),
        grad_accum=grad_accum,
        lr=lr or float(spec.get("lr", 1e-3)),
        weight_decay=float(spec.get("weight_decay", 0.05)),
        warmup_steps=int(spec.get("warmup_steps", 500)),
        patience=int(spec.get("patience", 10)),
        focal_gamma=float(spec.get("focal_gamma", 0.0)),
        class_weights=load_class_weights(class_weights) if class_weights else None,
        num_workers=num_workers,
        seed=seed,
        max_steps_per_epoch=max_steps_per_epoch,
        out_dir=str(out_dir),
        wandb=wandb,
        wandb_entity=wandb_entity,
        amp_dtype=amp_dtype,
        resume=resume,
        extra={
            "model": model,
            "protocol": protocol,
            "source": source,
            "model_args": model_args,
            "image_norm": spec.get("image_norm", "prithvi"),
            "n_train": len(train_ds),
            "n_val": len(val_ds),
        },
    )
    net = build_model(model, **model_args)
    trainable, frozen = count_parameters(net)
    typer.echo(
        f"{run_name}: {trainable / 1e6:.2f} M trainable, {frozen / 1e6:.1f} M frozen; "
        f"train {len(train_ds)}, val {len(val_ds)}"
    )

    summary = fit(net, train_ds, val_ds, cfg, log=typer.echo)
    run_dir = out_dir / run_name
    load_best(net, run_dir)

    results = {
        "run_name": run_name,
        "model": model,
        "protocol": protocol,
        "best_val_macro_f1": summary["best_val_macro_f1"],
        "best_epoch": summary["best_epoch"],
        "trainable_params": trainable,
        "splits": {},
    }
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for split in EVAL_SPLITS[protocol]:
        ds = nc.NileCompound(source, split, **common)
        r = evaluate(net, ds, cfg, device, max_steps=max_steps_per_epoch)
        results["splits"][split] = {"n": len(ds), **r}
        typer.echo(
            f"{split}: macro-F1 {r['macro_f1']:.4f}  compound F1 {r['f1'][3]:.4f}  "
            f"compound PR-AUC {r['compound_pr_auc']:.4f}  mIoU {r['miou']:.4f}"
        )
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    wb = summary.get("wandb_run")
    if wb is not None:
        from nilevit.eval.metrics import flat_metrics

        for split, r in results["splits"].items():
            wb.summary.update(flat_metrics(r, prefix=f"{split}/"))
        wb.finish()
    typer.echo(f"wrote {run_dir / 'results.json'}")


if __name__ == "__main__":
    app()
