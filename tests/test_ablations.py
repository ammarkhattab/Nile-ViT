"""M8: the ablation grid, the paired bootstrap, the run queue and the report."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from nilevit.ablation import ARMS, BASELINE_NAME, SAMPLES_FILE, SEEDS, queue
from nilevit.eval.bootstrap import PairedBootstrap, f1_scores
from nilevit.eval.metrics import SegmentationMetrics, sample_confusions

REPO_ROOT = Path(__file__).resolve().parents[1]


def _script(rel: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def _ids(n: int, tiles: int = 8) -> np.ndarray:
    return np.asarray([f"T36R{chr(65 + i % tiles)}A_2023-08-15_R{i:03d}" for i in range(n)])


def _runs(n: int, accuracy: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch confusions for a classifier that is right with probability ``accuracy``."""
    rng = np.random.default_rng(seed)
    cm = np.zeros((n, 4, 4), dtype=np.int32)
    target = np.arange(n) % 4
    pred = np.where(rng.random(n) < accuracy, target, rng.integers(0, 4, n))
    cm[np.arange(n), target, pred] = 100
    return _ids(n), cm


def test_grid_is_the_prd_gate() -> None:
    grid = [a for a in ARMS if a.grid]
    assert len(grid) == 8 and len(SEEDS) == 3
    names = [r.name for r in queue()]
    assert len(names) == len(set(names)) == 30
    # M7 run 3a is the first-seed Prithvi cross-attention run and is reused
    assert "nile_vit-cross_attn-r16-lstm-warm-spatial-20260519-colab" in names
    assert {r.seed for r in queue()[: len(ARMS)]} == {SEEDS[0]}


def test_sample_confusions_sum_to_the_metric() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 4, 16, 16))
    target = rng.integers(0, 4, (5, 16, 16))
    target[2] = 255  # a patch with no valid pixel
    target[0, :3] = 255
    per_sample = sample_confusions(logits, target)
    metrics = SegmentationMetrics()
    metrics.update(logits, target)
    assert np.array_equal(per_sample.sum(axis=0), metrics.confusion)
    assert per_sample[2].sum() == 0
    macro, compound = f1_scores(per_sample.sum(axis=0))
    result = metrics.compute()
    assert macro == pytest.approx(result["macro_f1"])
    assert compound == pytest.approx(result["f1"][3])


def test_bootstrap_pairs_and_orders() -> None:
    good = [_runs(400, 0.8, s) for s in range(3)]
    bad = [_runs(400, 0.5, s + 10) for s in range(3)]
    shuffle = np.random.default_rng(0).permutation(400)
    same = [(ids[shuffle], cm[shuffle]) for ids, cm in good]
    boot = PairedBootstrap({"good": good, "bad": bad, "same": same}, resamples=500)
    assert boot.n_tiles == 8
    score = boot.score("good")["macro_f1"]
    assert score.low < score.estimate < score.high
    diff = boot.difference("good", "bad")["macro_f1"]
    assert diff.low > 0 and diff.excludes_zero
    zero = boot.difference("good", "same")["macro_f1"]  # identical runs: exactly paired
    assert max(abs(zero.estimate), abs(zero.low), abs(zero.high)) < 1e-12
    assert boot.seed_sd("good")["macro_f1"] > 0


def test_bootstrap_rejects_different_samples() -> None:
    a, b = _runs(40, 0.8, 0), _runs(39, 0.8, 0)
    with pytest.raises(ValueError, match="differ"):
        PairedBootstrap({"a": [a], "b": [b]}, resamples=10)


def _write_run(folder: Path, accuracy: float, seed: int) -> None:
    folder.mkdir(parents=True)
    ids, cm = _runs(400, accuracy, seed)
    np.savez_compressed(folder / SAMPLES_FILE, sample_id=ids, confusion=cm, confusion_meteo_head=cm)
    (folder / "results.json").write_text(json.dumps({"complete": True}), encoding="utf-8")


def test_report_complete_and_partial(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    module = _script("scripts/eval/ablation_table.py")
    runs, out = tmp_path / "runs", tmp_path / "out"
    _write_run(runs / BASELINE_NAME, 0.5, 99)
    for i, r in enumerate(queue()):
        if i < 29:
            _write_run(runs / r.name, 0.5 if r.arm.key == "meteo_only" else 0.8, i)
    args = ["--runs", str(runs), "--out", str(out), "--resamples", "200"]
    result = CliRunner().invoke(module.app, args)
    assert result.exit_code == 0, result.output
    assert "INCOMPLETE (23 of 24 grid runs)" in result.output
    _write_run(runs / queue()[29].name, 0.8, 29)
    result = CliRunner().invoke(module.app, args)
    text = (out / "ABLATIONS.md").read_text(encoding="utf-8")
    assert "M8 gate: PASS" in text
    assert "R3, fusion vs meteo-only control (macro-F1):** met" in text
    assert "R4, cross-attention vs late concat (compound F1, Prithvi):** not met" in text
    assert (out / "ablations.png").stat().st_size > 10_000


def test_queue_skips_finished_and_stops_on_failure(tmp_path: Path, monkeypatch) -> None:
    from typer.testing import CliRunner

    module = _script("scripts/train/run_ablations.py")
    calls: list[list[str]] = []

    class Result:
        returncode = 0

    def fake(cmd, check):
        calls.append(cmd)
        return Result()

    monkeypatch.setattr(module.subprocess, "run", fake)
    runs, ckpt = tmp_path / "runs", tmp_path / "lstm.pt"
    ckpt.touch()
    first = queue()[0]
    _write_run(runs / first.name, 0.8, 0)
    args = ["--runs", str(runs), "--meteo-init", str(ckpt), "--no-wandb"]
    assert CliRunner().invoke(module.app, args).exit_code == 0
    assert len(calls) == 1 + 29  # the baseline scoring, then every unfinished run
    assert not any(first.name in c for c in calls)
    calls.clear()
    Result.returncode = 1
    assert CliRunner().invoke(module.app, [*args, "--only", "clay"]).exit_code == 1
    assert len(calls) == 1
