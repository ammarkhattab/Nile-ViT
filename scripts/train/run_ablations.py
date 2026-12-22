# ruff: noqa: B008
"""Work through the M8 ablation queue (``nilevit.ablation``), one training run at a time.

Finished runs are skipped and an interrupted one resumes from its last epoch, so after a Colab
disconnect the same command just carries on. A failing run stops the queue.

Usage:
    python scripts/train/run_ablations.py --runs runs --meteo-init lstm_best.pt --status
    python scripts/train/run_ablations.py --runs runs --meteo-init lstm_best.pt --max-hours 10
    python scripts/train/run_ablations.py --runs runs --meteo-init lstm_best.pt --only clay
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import typer

from nilevit.ablation import BASE_CONFIG, BASELINE_NAME, SAMPLES_FILE, queue

app = typer.Typer(add_completion=False, help=__doc__)
TRAIN = Path(__file__).with_name("train_baseline.py")
MIN_FREE_GB = 1.0  # a run writes about 0.2 GB of checkpoints


@app.command()
def main(
    runs: Path = typer.Option(..., help="Folder holding the run directories (Drive on Colab)."),
    meteo_init: Path = typer.Option(..., help="The M6 lstm_meteo best.pt (warm start)."),
    only: str = typer.Option("", help="Only runs whose name contains this text."),
    max_hours: float | None = typer.Option(None, help="Start no new run after this long."),
    status: bool = typer.Option(False, "--status", help="Show the queue and exit."),
    batch_size: int = typer.Option(16),
    grad_accum: int = typer.Option(1),
    num_workers: int = typer.Option(2),
    source: str | None = typer.Option(None, help="Dataset repo id or folder."),
    wandb: bool = typer.Option(True, "--wandb/--no-wandb"),
) -> None:
    todo = [r for r in queue() if only in r.name]
    if not todo:
        raise typer.BadParameter(f"no run name contains {only!r}")
    done = {r.name for r in todo if r.finished(runs)}
    baseline_done = (runs / BASELINE_NAME / SAMPLES_FILE).exists()
    typer.echo(f"{len(done)} of {len(todo)} runs finished")
    if status:
        for r in todo:
            started = (runs / r.name / "last.pt").exists()
            mark = "done   " if r.name in done else "started" if started else "       "
            typer.echo(f"  {mark} {r.name}")
        return
    if not meteo_init.exists():
        raise typer.BadParameter(f"--meteo-init {meteo_init} does not exist")

    common = ["--out-dir", str(runs), "--num-workers", str(num_workers)]
    if source:
        common += ["--source", source]
    if not baseline_done:
        typer.echo("scoring the M6 LSTM baseline per patch (no training)")
        _call(["lstm_meteo", "--run-name", BASELINE_NAME, "--eval-checkpoint", str(meteo_init),
               *common])  # fmt: skip

    start = time.time()
    for i, r in enumerate(todo, 1):
        if r.name in done:
            continue
        hours = (time.time() - start) / 3600
        if max_hours is not None and hours >= max_hours:
            typer.echo(f"stopping after {hours:.1f} h (--max-hours); run this again to go on")
            return
        free = shutil.disk_usage(runs).free / 1e9
        if free < MIN_FREE_GB:
            typer.echo(f"only {free:.1f} GB free at {runs}: free some space (on Drive, empty "
                       "the bin too), then run this again")  # fmt: skip
            raise typer.Exit(1)
        typer.echo(f"\n=== {i}/{len(todo)}  {r.name}  ({hours:.1f} h so far)")
        _call(["nile_vit", "--config", BASE_CONFIG, "--meteo-init", str(meteo_init),
               "--seed", str(r.seed), "--run-name", r.name, "--resume",
               "--batch-size", str(batch_size), "--grad-accum", str(grad_accum),
               "--wandb" if wandb else "--no-wandb", *r.arm.args, *common])  # fmt: skip
    typer.echo("queue finished")


def _call(args: list[str]) -> None:
    code = subprocess.run([sys.executable, str(TRAIN), *args], check=False).returncode
    if code != 0:
        typer.echo(f"train_baseline.py failed (exit {code}); the queue stops here")
        raise typer.Exit(code)


if __name__ == "__main__":
    app()
