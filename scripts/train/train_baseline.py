# ruff: noqa: B008
"""Train and evaluate one M6 baseline or the M7 Nile-ViT model (PRD 13, M6/M7).

Reads defaults from ``configs/model/baselines/<model>.yaml`` (``nile_vit``:
``configs/model/nile_vit_v0.yaml``); any option given on the
command line overrides them. Trains with early stopping on validation macro-F1, then
scores the best checkpoint on the protocol's held-out splits and writes
``runs/<run>/results.json`` (and the W&B summary, with ``--wandb``).

Usage:
    uv run python scripts/train/train_baseline.py lstm_meteo
    uv run python scripts/train/train_baseline.py resnet50 --protocol temporal --wandb
    uv run python scripts/train/train_baseline.py prithvi_probe \
        --source data/hf/nile-compound-2017-2024
    uv run python scripts/train/train_baseline.py nile_vit --fusion film
    uv run python scripts/train/train_baseline.py nile_vit --backbone clay
    uv run python scripts/train/train_baseline.py lstm_meteo --eval-checkpoint best.pt

Besides ``results.json`` every run writes ``<split>_samples.npz`` (one confusion matrix per
test patch), which ``scripts/eval/ablation_table.py`` bootstraps for the M8 intervals.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)

CONFIG_DIR = Path("configs/model/baselines")
DEFAULT_CONFIGS = {"nile_vit": Path("configs/model/nile_vit_v0.yaml")}
EVAL_SPLITS = {"spatial": ("test",), "temporal": ("test", "ood_time")}
# M7 gate (decided 2026-12-13): beat the best M6 baseline (LSTM) on the spatial test.
M7_GATE = {"macro_f1": 0.556, "compound_f1": 0.504}
PRETRAINED_MODELS = ("prithvi_probe", "nile_vit")
# --backbone: (TerraTorch registry name, image normalisation)
BACKBONES = {
    "prithvi": ("terratorch_prithvi_eo_v2_300", "prithvi"),
    "clay": ("timm_clay_v1_base", "clay"),
}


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


def build(model: str, model_args: dict):
    if model == "nile_vit":
        from nilevit.models.fusion import build_nile_vit

        return build_nile_vit(**model_args)
    from nilevit.models.baselines import build_model

    return build_model(model, **model_args)


def m7_gate(test: dict) -> dict:
    """Strictly greater than the LSTM on both numbers."""
    macro, compound = float(test["macro_f1"]), float(test["f1"][3])
    return {
        "macro_f1": macro,
        "compound_f1": compound,
        "pass": macro > M7_GATE["macro_f1"] and compound > M7_GATE["compound_f1"],
        "thresholds": M7_GATE,
    }


@app.command()
def main(
    model: str = typer.Argument(
        ..., help="resnet50 | vit_s16 | prithvi_probe | lstm_meteo | nile_vit"
    ),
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
    pretrained: bool = typer.Option(
        True, "--pretrained/--random-init", help="Prithvi probe and Nile-ViT only."
    ),
    fusion: str | None = typer.Option(
        None, help="Nile-ViT only: cross_attn | late_concat | film | early_concat."
    ),
    backbone: str | None = typer.Option(None, help="Nile-ViT only: prithvi | clay (v1)."),
    meteo_only: bool = typer.Option(
        False, "--meteo-only", help="Nile-ViT only: no image path (M8 control)."
    ),
    no_meteo_skip: bool = typer.Option(
        False, "--no-meteo-skip", help="Nile-ViT only: drop the meteo logit skip (M8 control)."
    ),
    lora_r: int | None = typer.Option(None, help="Nile-ViT only: LoRA rank; 0 = frozen."),
    focal_gamma: float | None = typer.Option(None, help="Override the YAML (0 = plain CE)."),
    dice_weight: float | None = typer.Option(None, help="Nile-ViT only: PRD 5.3 lambda_dice."),
    meteo_init: Path | None = typer.Option(
        None, help="Nile-ViT (meteo_encoder: lstm) only: warm-start from an lstm_meteo best.pt."
    ),
    eval_checkpoint: Path | None = typer.Option(
        None, help="Skip training: score this best.pt on the held-out split(s)."
    ),
    run_name: str | None = typer.Option(None, help="Default <model>-<protocol>-<seed>-<date>."),
    resume: bool = typer.Option(False, help="Continue <out-dir>/<run-name>/last.pt."),
    amp_dtype: str = typer.Option("auto", help="auto (bf16 on L4/A100) | bf16 | fp16."),
) -> None:
    """Train one baseline, then evaluate it on the held-out split(s)."""
    from nilevit.data import nile_compound as nc
    from nilevit.models.baselines import count_parameters
    from nilevit.train.loop import TrainConfig, evaluate, fit, load_best, seed_everything
    from nilevit.train.losses import load_class_weights

    cfg_path = config or DEFAULT_CONFIGS.get(model, CONFIG_DIR / f"{model}.yaml")
    spec = load_yaml(cfg_path) if cfg_path.exists() else {"model": model}
    if spec.get("model", model) != model:
        raise typer.BadParameter(f"{cfg_path} is for {spec['model']!r}, not {model!r}")
    model_args = dict(spec.get("model_args") or {})
    if model in PRETRAINED_MODELS:
        model_args["pretrained"] = pretrained
    if model == "nile_vit":
        if fusion is not None:
            model_args["fusion"] = fusion
        if lora_r is not None:
            model_args["lora_r"] = lora_r
        if backbone is not None:
            if backbone not in BACKBONES:
                raise typer.BadParameter(f"--backbone {backbone}: choose from {list(BACKBONES)}")
            model_args["backbone"], spec["image_norm"] = BACKBONES[backbone]
        if meteo_only:
            if fusion is not None or backbone is not None or no_meteo_skip:
                raise typer.BadParameter("--meteo-only has no fusion, backbone or skip to set")
            model_args["use_image"] = spec["use_image"] = spec["augment"] = False
        if no_meteo_skip:
            model_args["meteo_skip"] = False
        if dice_weight is not None:
            model_args["dice_weight"] = dice_weight
        if meteo_init is not None:
            if not meteo_init.exists():
                raise typer.BadParameter(f"--meteo-init {meteo_init} does not exist")
            model_args["meteo_init"] = str(meteo_init)
    elif any(
        (fusion, backbone, meteo_only, no_meteo_skip, meteo_init, lora_r is not None,
         dice_weight is not None)
    ):  # fmt: skip
        raise typer.BadParameter("the Nile-ViT options apply to nile_vit only")
    if focal_gamma is not None:
        spec["focal_gamma"] = focal_gamma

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

    if run_name is None:
        tag = f"-{model_args.get('fusion', 'cross_attn')}" if model == "nile_vit" else ""
        run_name = f"{model}{tag}-{protocol}-{seed}-{dt.date.today():%Y%m%d}"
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
    seed_everything(seed)  # before build: the new layers' initial weights depend on it too
    net = build(model, model_args)
    trainable, frozen = count_parameters(net)
    typer.echo(
        f"{run_name}: {trainable / 1e6:.2f} M trainable, {frozen / 1e6:.1f} M frozen; "
        f"train {len(train_ds)}, val {len(val_ds)}"
    )

    run_dir = out_dir / run_name
    if eval_checkpoint is None:
        summary = fit(net, train_ds, val_ds, cfg, log=typer.echo)
        load_best(net, run_dir)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        load_best(net, eval_checkpoint.parent, eval_checkpoint.name)
        summary = {"best_val_macro_f1": None, "best_epoch": None}

    results = {
        "run_name": run_name,
        "model": model,
        "protocol": protocol,
        "best_val_macro_f1": summary["best_val_macro_f1"],
        "best_epoch": summary["best_epoch"],
        "trainable_params": trainable,
        "seed": seed,
        "model_args": model_args,
        "complete": max_steps_per_epoch is None,
        "splits": {},
    }
    import numpy as np
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device)
    for split in EVAL_SPLITS[protocol]:
        ds = nc.NileCompound(source, split, **common)
        samples: dict = {}
        r = evaluate(net, ds, cfg, device, max_steps=max_steps_per_epoch, per_sample=samples)
        np.savez_compressed(run_dir / f"{split}_samples.npz", **samples)
        results["splits"][split] = {"n": len(ds), **r}
        typer.echo(
            f"{split}: macro-F1 {r['macro_f1']:.4f}  compound F1 {r['f1'][3]:.4f}  "
            f"compound PR-AUC {r['compound_pr_auc']:.4f}  mIoU {r['miou']:.4f}"
        )
        if "meteo_head" in r:
            m = r["meteo_head"]
            typer.echo(
                f"{split} (meteo head alone): macro-F1 {m['macro_f1']:.4f}  "
                f"compound F1 {m['f1'][3]:.4f}"
            )
    if model == "nile_vit" and protocol == "spatial":
        results["m7_gate"] = m7_gate(results["splits"]["test"])
        g = results["m7_gate"]
        typer.echo(
            f"M7 gate: {'PASS' if g['pass'] else 'FAIL'} (needs macro-F1 > "
            f"{M7_GATE['macro_f1']} and compound F1 > {M7_GATE['compound_f1']})"
        )
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    wb = summary.get("wandb_run")
    if wb is not None:
        from nilevit.eval.metrics import flat_metrics

        for split, r in results["splits"].items():
            wb.summary.update(flat_metrics(r, prefix=f"{split}/"))
            if "meteo_head" in r:
                wb.summary.update(flat_metrics(r["meteo_head"], prefix=f"{split}_meteo_head/"))
        wb.finish()
    typer.echo(f"wrote {run_dir / 'results.json'}")


if __name__ == "__main__":
    app()
