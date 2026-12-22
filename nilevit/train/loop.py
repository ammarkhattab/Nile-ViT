"""A small, dependency-light training loop shared by the M6 baselines (PRD 6.2, 6.3).

AdamW, linear warmup then cosine decay to ``min_lr``, mixed precision on CUDA, gradient
accumulation, early stopping on validation macro-F1, best-checkpoint saving, and optional
Weights & Biases logging (config, git SHA, seed, per-epoch metrics). The same
``evaluate`` produces every number in the baselines table.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nilevit.eval.metrics import SegmentationMetrics, flat_metrics, sample_confusions
from nilevit.train.losses import segmentation_loss

TENSOR_KEYS = ("image", "image_valid", "label", "meteo", "meteo_valid")


@dataclass
class TrainConfig:
    run_name: str = "baseline"
    epochs: int = 60
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    warmup_steps: int = 500
    patience: int = 10
    focal_gamma: float = 0.0
    class_weights: list[float] | None = None
    num_workers: int = 2
    amp: bool = True
    amp_dtype: str = "auto"  # auto (bf16 where supported, e.g. L4/A100) | bf16 | fp16
    resume: bool = False  # continue from <out_dir>/<run_name>/last.pt
    seed: int = 20260519
    max_steps_per_epoch: int | None = None  # smoke tests / quick looks
    out_dir: str = "runs"
    wandb: bool = False
    wandb_project: str = "nile-vit"
    wandb_entity: str | None = None
    extra: dict = field(default_factory=dict)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def lr_factor(step: int, total: int, warmup: int, min_ratio: float) -> float:
    """Linear warmup to 1, then cosine to ``min_ratio`` at ``total`` steps."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def autocast_dtype(cfg: TrainConfig, device: torch.device) -> torch.dtype:
    if device.type != "cuda" or cfg.amp_dtype == "fp16":
        return torch.float16
    if cfg.amp_dtype == "bf16" or torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def collate(items: list[dict]) -> dict:
    batch = {k: torch.as_tensor(np.stack([it[k] for it in items])) for k in TENSOR_KEYS}
    batch["sample_id"] = [it["sample_id"] for it in items]
    batch["year"] = torch.as_tensor([it["year"] for it in items])
    return batch


def to_device(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()
    }


LOADER_TIMEOUT_S = 600  # a stuck worker raises instead of hanging the run forever


def make_loader(dataset, cfg: TrainConfig, *, shuffle: bool) -> DataLoader:
    """A fresh loader per pass. Workers are not persistent: a new loader every epoch with
    persistent workers left the old pools alive (16 extra processes per epoch), and
    forking again next to them hung a Colab run after epoch 0. Fresh workers also pick
    up ``set_epoch``, which persistent ones would not see."""
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        collate_fn=collate,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        timeout=LOADER_TIMEOUT_S if cfg.num_workers > 0 else 0,
        drop_last=shuffle,
    )


@torch.no_grad()
def evaluate(
    model,
    dataset,
    cfg: TrainConfig,
    device: torch.device,
    max_steps=None,
    *,
    per_sample: dict | None = None,
) -> dict:
    """Scores on ``dataset``. For Nile-ViT the result also carries ``meteo_head``: the same
    metrics for its meteo-only patch logits alone, which shows what the imagery adds.

    Pass an empty dict as ``per_sample`` to also collect ``sample_id``, ``confusion`` (N, 4, 4)
    and, for Nile-ViT, ``confusion_meteo_head``: the input of the paired bootstrap."""
    model.eval()
    rows: dict[str, list] = {"sample_id": [], "confusion": [], "confusion_meteo_head": []}
    metrics = SegmentationMetrics()
    meteo = SegmentationMetrics() if hasattr(model, "aux_logits") else None
    use_amp = cfg.amp and device.type == "cuda"
    dtype = autocast_dtype(cfg, device)
    for step, batch in enumerate(make_loader(dataset, cfg, shuffle=False)):
        if max_steps is not None and step >= max_steps:
            break
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            logits = model(batch)
        metrics.update(logits.float(), batch["label"])
        if per_sample is not None:
            rows["sample_id"] += batch["sample_id"]
            rows["confusion"].append(sample_confusions(logits.float(), batch["label"]))
        if meteo is not None and model.aux_logits is not None:
            aux = model.aux_logits.float()[:, :, None, None].expand_as(logits)
            meteo.update(aux, batch["label"])
            if per_sample is not None:
                rows["confusion_meteo_head"].append(sample_confusions(aux, batch["label"]))
    result = metrics.compute()
    if meteo is not None:
        result["meteo_head"] = meteo.compute()
    if per_sample is not None:
        per_sample["sample_id"] = np.asarray(rows["sample_id"])
        for key in ("confusion", "confusion_meteo_head"):
            if rows[key]:
                per_sample[key] = np.concatenate(rows[key]).astype(np.int32)
    return result


def fit(
    model: torch.nn.Module,
    train_ds,
    val_ds,
    cfg: TrainConfig,
    *,
    device: torch.device | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Train with early stopping on val macro-F1; returns a summary dict.

    The best checkpoint is ``<out_dir>/<run_name>/best.pt``; the summary and per-epoch
    history go to ``summary.json`` next to it.
    """
    seed_everything(cfg.seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    run_dir = Path(cfg.out_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_ds) // cfg.batch_size
    if cfg.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
    total_updates = max(1, cfg.epochs * steps_per_epoch // cfg.grad_accum)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: lr_factor(s, total_updates, cfg.warmup_steps, cfg.min_lr / cfg.lr),
    )
    use_amp = cfg.amp and device.type == "cuda"
    dtype = autocast_dtype(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)
    weight = (
        torch.tensor(cfg.class_weights, dtype=torch.float32, device=device)
        if cfg.class_weights
        else None
    )

    wb = _wandb_init(cfg, model) if cfg.wandb else None
    best, best_epoch, history, start = -1.0, -1, [], 0
    last_path = run_dir / "last.pt"
    if cfg.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best, best_epoch, history = state["best"], state["best_epoch"], state["history"]
        start = state["epoch"] + 1
        log(f"resumed {cfg.run_name} after epoch {state['epoch']} (best {best:.4f})")
    for epoch in range(start, cfg.epochs):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        model.train()
        t0, running, seen, data_wait = time.time(), 0.0, 0, 0.0
        optimizer.zero_grad(set_to_none=True)
        loader = make_loader(train_ds, cfg, shuffle=True)
        batches = iter(loader)
        for step in range(steps_per_epoch):
            tw = time.time()
            try:
                batch = next(batches)
            except StopIteration:
                break
            data_wait += time.time() - tw
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                logits = model(batch)
            if hasattr(model, "loss"):  # Nile-ViT: focal + Dice + aux meteo head (PRD 5.3)
                loss = model.loss(logits, batch, weight=weight, gamma=cfg.focal_gamma)
            else:
                loss = segmentation_loss(
                    logits, batch["label"], weight=weight, gamma=cfg.focal_gamma
                )
            scaler.scale(loss / cfg.grad_accum).backward()
            if (step + 1) % cfg.grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running += float(loss.detach()) * len(batch["sample_id"])
            seen += len(batch["sample_id"])
        del batches, loader  # shut this epoch's workers down before the next fork
        train_seconds = time.time() - t0

        val = evaluate(model, val_ds, cfg, device, max_steps=cfg.max_steps_per_epoch)
        row = {
            "epoch": epoch,
            "train_loss": running / max(1, seen),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 1),
            "train_seconds": round(train_seconds, 1),
            "data_wait_seconds": round(data_wait, 1),
            **flat_metrics(val, prefix="val/"),
        }
        if "meteo_head" in val:
            row.update(flat_metrics(val["meteo_head"], prefix="val_meteo_head/"))
        history.append(row)
        log(
            f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val macro-F1 "
            f"{val['macro_f1']:.4f}  compound F1 {val['f1'][3]:.4f}{_meteo_note(val)}  "
            f"({row['seconds']}s; "
            f"train {row['train_seconds']}s, waiting on data {row['data_wait_seconds']}s)"
        )
        if wb is not None:
            wb.log(row, step=epoch)
        trainable = checkpoint_state(model)
        stop = False
        if val["macro_f1"] > best:
            best, best_epoch = val["macro_f1"], epoch
            torch.save(
                {"model": trainable, "epoch": epoch, "config": asdict(cfg)}, run_dir / "best.pt"
            )
        elif epoch - best_epoch >= cfg.patience:
            stop = True
        # Everything needed to continue after a dropped session (``resume=True``).
        torch.save(
            {
                "model": trainable,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch if not stop else cfg.epochs - 1,
                "best": best,
                "best_epoch": best_epoch,
                "history": history,
            },
            last_path.with_suffix(".pt.part"),
        )
        last_path.with_suffix(".pt.part").replace(last_path)
        if stop:
            log(f"early stop: no val macro-F1 gain for {cfg.patience} epochs")
            break

    summary = {
        "run_name": cfg.run_name,
        "best_val_macro_f1": best,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "git_sha": git_sha(),
        "config": asdict(cfg),
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if wb is not None:
        wb.summary.update({"best_val_macro_f1": best, "best_epoch": best_epoch})
    summary["wandb_run"] = wb
    return summary


def _meteo_note(result: dict) -> str:
    m = result.get("meteo_head")
    return "" if m is None else f"  [meteo head alone {m['macro_f1']:.4f}]"


def checkpoint_state(model: torch.nn.Module) -> dict:
    """Everything except the frozen backbone weights: those reload from the pretrained
    checkpoint. LoRA adapters live inside ``backbone.`` but are kept."""
    return {
        k: v for k, v in model.state_dict().items() if not k.startswith("backbone.") or "lora_" in k
    }


def load_best(
    model: torch.nn.Module, run_dir: str | Path, name: str = "best.pt"
) -> torch.nn.Module:
    """Restore the weights saved by ``fit`` (frozen backbone weights are not stored; LoRA
    adapters are)."""
    state = torch.load(Path(run_dir) / name, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    bad = [k for k in missing if not k.startswith("backbone.") or "lora_" in k]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {bad[:3]}, unexpected {unexpected[:3]}")
    return model


def _wandb_init(cfg: TrainConfig, model: torch.nn.Module):
    import wandb

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=cfg.run_name,
        config={**asdict(cfg), "git_sha": git_sha(), "trainable_params": trainable},
        reinit="finish_previous",
    )
