# ruff: noqa: B008
"""Publish the M4 dataset to the Hugging Face Hub as Parquet shards (M5).

    build   index + sidecar Zarr stores -> data/hf/<name>/data/*.parquet, README.md,
            manifest.json, configs/   (resumable: complete shards are skipped)
    verify  every shard present and complete, row counts match the index, random
            samples byte-equal to the source stores, local ``load_dataset`` works
    upload  create the dataset repo (private by default) and upload the folder with
            ``upload_large_folder`` (resumable; re-run after any interruption)
    check   the M5 gate: ``load_dataset(<repo>)`` from the Hub returns well-formed rows

Usage:
    uv run python scripts/data/08_publish_hf_dataset.py build
    uv run python scripts/data/08_publish_hf_dataset.py verify
    uv run python scripts/data/08_publish_hf_dataset.py upload
    uv run python scripts/data/08_publish_hf_dataset.py check
"""

from __future__ import annotations

import random
import re
import shutil
from pathlib import Path

import typer

from nilevit.hf_publish import (
    ARRAY_SPECS,
    DEFAULT_ROW_GROUP_SIZE,
    DEFAULT_ROWS_PER_SHARD,
    HF_SPLITS,
    REPO_ID,
    StoreReader,
    manifest,
    plan_shards,
    readme_yaml,
    shard_is_complete,
    split_counts,
    spot_check,
    write_json,
    write_shard,
)

app = typer.Typer(add_completion=False, help=__doc__)

DEFAULT_INDEX = Path("data/processed/dataset_v1.parquet")
DEFAULT_INTERIM = Path("data/interim")
DEFAULT_OUT = Path("data/hf/nile-compound-2017-2024")
DEFAULT_CARD = Path("docs/DATA_CARD.md")
RELEASE_FILES = (
    "configs/class_weights_v1.json",
    "configs/meteo_norm_v1.json",
    "configs/gate_v1.json",
    "configs/roi_tiles.json",
    "configs/splits/v1.json",
    "configs/splits/v1_temporal.json",
    "data/processed/dataset_v1_report.json",
)


def _load_index(index: Path):
    import pandas as pd

    if not index.exists():
        raise typer.BadParameter(f"index not found: {index}")
    return pd.read_parquet(index)


def _strip_front_matter(text: str) -> str:
    return re.sub(r"\A---\n.*?\n---\n", "", text, count=1, flags=re.DOTALL)


def _stale_shards(out: Path, shards) -> list[Path]:
    planned = {(out / s.relpath).resolve() for s in shards}
    data = out / "data"
    found = list(data.glob("*.parquet")) + list(data.glob("*.part")) if data.exists() else []
    return sorted(p for p in found if p.resolve() not in planned)


@app.command()
def build(
    index: Path = typer.Option(DEFAULT_INDEX, help="M4 dataset index (members only)."),
    interim: Path = typer.Option(DEFAULT_INTERIM, help="Folder holding the sidecar Zarr stores."),
    out: Path = typer.Option(DEFAULT_OUT, help="Release folder to build."),
    card: Path = typer.Option(DEFAULT_CARD, help="Dataset card body (becomes README.md)."),
    rows_per_shard: int = typer.Option(DEFAULT_ROWS_PER_SHARD, help="Rows per Parquet file."),
    row_group_size: int = typer.Option(DEFAULT_ROW_GROUP_SIZE, help="Rows per row group."),
    force: bool = typer.Option(False, help="Rebuild shards even if already complete."),
) -> None:
    """Write the Parquet shards, README, manifest and release configs."""
    df = _load_index(index)
    shards = plan_shards(df, rows_per_shard)
    stale = _stale_shards(out, shards)
    if stale:
        typer.echo(f"{len(stale)} file(s) in {out / 'data'} are not in the current plan, e.g.")
        for p in stale[:5]:
            typer.echo(f"  {p.name}")
        typer.echo(
            "Delete them (or the whole release folder) and re-run, so they are not uploaded."
        )
        raise typer.Exit(code=2)

    reader = StoreReader(interim)
    written = skipped = 0
    for i, shard in enumerate(shards, 1):
        path = out / shard.relpath
        if not force and shard_is_complete(path, shard):
            skipped += 1
            continue
        write_shard(df, shard, reader, out, row_group_size=row_group_size)
        written += 1
        mb = path.stat().st_size / 1e6
        typer.echo(
            f"[{i}/{len(shards)}] {shard.relpath}  {len(shard.sample_ids)} rows  {mb:.0f} MB"
        )

    body = _strip_front_matter(card.read_text(encoding="utf-8")) if card.exists() else ""
    if not body:
        typer.echo(f"warning: no card at {card}; README.md has front matter only")
    (out / "README.md").write_text(
        readme_yaml(shards) + "\n" + body, encoding="utf-8", newline="\n"
    )
    write_json(out / "manifest.json", manifest(shards, df))
    for rel in RELEASE_FILES:
        src = Path(rel)
        if src.exists():
            dest = out / "configs" / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        else:
            typer.echo(f"warning: {rel} not found; not included in the release")

    total = sum((out / s.relpath).stat().st_size for s in shards) / 1e9
    typer.echo(
        f"Build: {len(shards)} shards ({written} written, {skipped} already complete), "
        f"{sum(len(s.sample_ids) for s in shards)} rows, {total:.2f} GB -> {out}"
    )


@app.command()
def verify(
    index: Path = typer.Option(DEFAULT_INDEX),
    interim: Path = typer.Option(DEFAULT_INTERIM),
    out: Path = typer.Option(DEFAULT_OUT),
    rows_per_shard: int = typer.Option(DEFAULT_ROWS_PER_SHARD),
    samples_per_shard: int = typer.Option(3, help="Random rows per shard compared byte-for-byte."),
    seed: int = typer.Option(20260519),
) -> None:
    """Check the release folder against the index and the source stores."""
    df = _load_index(index)
    shards = plan_shards(df, rows_per_shard)
    problems: list[str] = []

    incomplete = [s.relpath for s in shards if not shard_is_complete(out / s.relpath, s)]
    if incomplete:
        problems.append(f"{len(incomplete)} shard(s) missing or incomplete, e.g. {incomplete[0]}")
    stale = _stale_shards(out, shards)
    if stale:
        problems.append(f"{len(stale)} stray file(s) in data/, e.g. {stale[0].name}")
    problems += [f"{n} missing" for n in ("README.md", "manifest.json") if not (out / n).exists()]
    n_rows = sum(len(s.sample_ids) for s in shards)
    if n_rows != len(df):
        problems.append(f"plan has {n_rows} rows but the index has {len(df)}")

    rng = random.Random(seed)
    reader = StoreReader(interim)
    checked = 0
    mismatched: list[str] = []
    for shard in shards:
        if shard.relpath in incomplete:
            continue
        pick = rng.sample(list(shard.sample_ids), min(samples_per_shard, len(shard.sample_ids)))
        mismatched += spot_check(out / shard.relpath, reader, df, pick)
        checked += len(pick)
    if mismatched:
        problems.append(f"{len(mismatched)} sample(s) differ from the stores, e.g. {mismatched[0]}")
    typer.echo(f"spot-check: {checked - len(mismatched)}/{checked} samples byte-equal to source")

    if not incomplete:
        problems += _check_load(str(out), local=True)

    if problems:
        for p in problems:
            typer.echo(f"FAIL  {p}")
        raise typer.Exit(code=1)
    counts = split_counts(shards)
    typer.echo(f"verify: PASS  ({len(shards)} shards, {n_rows} rows, {counts})")


def _check_load(source: str, *, local: bool, n: int = 2) -> list[str]:
    """Stream ``n`` rows of every split through ``load_dataset``; return problems."""
    import datasets
    import numpy as np

    problems: list[str] = []
    for hf_split in HF_SPLITS.values():
        try:
            ds = datasets.load_dataset(source, split=hf_split, streaming=True)
            rows = list(ds.take(n))
        except Exception as exc:
            problems.append(f"load_dataset({source!r}, split={hf_split!r}): {exc}")
            continue
        if len(rows) != n:
            problems.append(f"{hf_split}: got {len(rows)} rows, wanted {n}")
        for row in rows:
            for name, (shape, _dtype) in ARRAY_SPECS.items():
                got = np.asarray(row[name]).shape
                if got != tuple(shape):
                    problems.append(f"{hf_split} {row['sample_id']}: {name} shape {got} != {shape}")
        where = "local folder" if local else "Hub"
        typer.echo(
            f"load_dataset ({where}) {hf_split}: {len(rows)} rows OK, e.g. {rows[0]['sample_id']}"
        )
    return problems


@app.command()
def upload(
    out: Path = typer.Option(DEFAULT_OUT),
    repo_id: str = typer.Option(REPO_ID),
    public: bool = typer.Option(False, "--public/--private", help="Repo visibility on creation."),
    workers: int = typer.Option(4, help="Parallel upload workers."),
) -> None:
    """Create the dataset repo if needed and upload the release folder (resumable)."""
    from huggingface_hub import HfApi

    if not (out / "manifest.json").exists():
        raise typer.BadParameter(f"{out} has no manifest.json; run build and verify first")
    api = HfApi()
    user = api.whoami()["name"]
    typer.echo(f"logged in as {user}")
    url = api.create_repo(repo_id, repo_type="dataset", private=not public, exist_ok=True)
    typer.echo(f"repo: {url}")
    api.upload_large_folder(
        repo_id=repo_id,
        folder_path=str(out),
        repo_type="dataset",
        num_workers=workers,
        ignore_patterns=["*.part", ".cache/**"],
    )
    typer.echo(f"upload: done -> https://huggingface.co/datasets/{repo_id}")


@app.command()
def check(
    repo_id: str = typer.Option(REPO_ID),
    rows: int = typer.Option(2, help="Rows streamed per split."),
) -> None:
    """M5 gate: load the dataset from the Hub with ``datasets.load_dataset``."""
    problems = _check_load(repo_id, local=False, n=rows)
    if problems:
        for p in problems:
            typer.echo(f"FAIL  {p}")
        raise typer.Exit(code=1)
    typer.echo(f"M5 gate: PASS  load_dataset({repo_id!r}) works for {list(HF_SPLITS.values())}")


if __name__ == "__main__":
    app()
