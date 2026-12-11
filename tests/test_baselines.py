"""M6 baselines: output shapes, frozen backbone, loss, LR schedule, and an end-to-end
smoke run of the training script on the tiny synthetic release."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nilevit.models.baselines import build_model, count_parameters  # noqa: E402
from nilevit.train.loop import lr_factor  # noqa: E402
from nilevit.train.losses import segmentation_loss  # noqa: E402
from tests.test_nile_compound import release  # noqa: E402, F401  (fixture)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "train" / "train_baseline.py"


def _batch(b: int = 2) -> dict:
    return {
        "image": torch.randn(b, 6, 224, 224),
        "image_valid": torch.ones(b, 224, 224, dtype=torch.bool),
        "label": torch.randint(0, 4, (b, 224, 224)),
        "meteo": torch.randn(b, 90, 7),
        "meteo_valid": torch.ones(b, 90, 7, dtype=torch.bool),
    }


@pytest.mark.parametrize("name", ["resnet50", "vit_s16", "lstm_meteo"])
def test_output_shape_and_gradients(name: str) -> None:
    model = build_model(name)
    batch = _batch()
    logits = model(batch)
    assert logits.shape == (2, 4, 224, 224)
    segmentation_loss(logits, batch["label"]).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_lstm_ignores_imagery() -> None:
    model = build_model("lstm_meteo").eval()
    a, b = _batch(), _batch()
    b["meteo"], b["meteo_valid"] = a["meteo"], a["meteo_valid"]
    assert torch.allclose(model(a), model(b))


def test_prithvi_probe_is_frozen() -> None:
    model = build_model(
        "prithvi_probe", pretrained=False, backbone="terratorch_prithvi_eo_v2_tiny_tl"
    )
    trainable, frozen = count_parameters(model)
    assert frozen > 1_000_000 and trainable < 10_000
    model.train()
    assert not model.backbone.training  # stays in eval mode
    logits = model(_batch(1))
    assert logits.shape == (1, 4, 224, 224)
    segmentation_loss(logits, torch.zeros(1, 224, 224, dtype=torch.long)).backward()
    assert all(p.grad is None for p in model.backbone.parameters())


def test_loss_ignores_nodata_and_weights() -> None:
    logits = torch.zeros(1, 4, 2, 2, requires_grad=True)
    target = torch.tensor([[[0, 3], [255, 255]]])
    plain = segmentation_loss(logits, target)
    assert plain.item() == pytest.approx(torch.log(torch.tensor(4.0)).item())
    weighted = segmentation_loss(logits, target, weight=torch.tensor([1.0, 1, 1, 3]))
    assert weighted.item() == pytest.approx(plain.item())  # uniform logits: weighted mean
    focal = segmentation_loss(logits, target, gamma=2.0)
    assert focal.item() < plain.item()
    assert segmentation_loss(logits, torch.full((1, 2, 2), 255)).item() == 0.0


def test_lr_schedule() -> None:
    assert lr_factor(0, 1000, 100, 0.01) == pytest.approx(0.01)
    assert lr_factor(99, 1000, 100, 0.01) == pytest.approx(1.0)
    assert lr_factor(1000, 1000, 100, 0.01) == pytest.approx(0.01)
    assert 0.01 < lr_factor(550, 1000, 100, 0.01) < 1.0


def _load_script():
    spec = importlib.util.spec_from_file_location("train_baseline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_baseline"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("model", "protocol"), [("lstm_meteo", "temporal"), ("resnet50", "spatial")]
)
def test_train_script_end_to_end(release, tmp_path: Path, monkeypatch, model, protocol) -> None:  # noqa: F811
    from typer.testing import CliRunner

    from nilevit.hf_publish import METEO_CHANNELS

    monkeypatch.chdir(REPO_ROOT)  # configs/model/baselines/*.yaml
    meteo = tmp_path / "meteo.json"
    stats = {c: {"mean": 300.0, "std": 10.0} for c in METEO_CHANNELS}
    meteo.write_text(json.dumps({"channels": list(METEO_CHANNELS), "stats": stats}))
    weights = tmp_path / "w.json"
    weights.write_text(json.dumps({"class_weights_median_freq": [1.0, 1.0, 1.0, 2.0]}))
    out = tmp_path / "runs"
    args = [
        model,
        "--protocol",
        protocol,
        "--source",
        str(release),
        "--epochs",
        "2",
        "--batch-size",
        "2",
        "--max-steps-per-epoch",
        "1",
        "--num-workers",
        "0",
        "--out-dir",
        str(out),
        "--meteo-norm",
        str(meteo),
        "--class-weights",
        str(weights),
        "--image-norm-cache",
        str(tmp_path / "image_norm.json"),
    ]
    res = CliRunner().invoke(_load_script().app, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    (run_dir,) = out.iterdir()
    results = json.loads((run_dir / "results.json").read_text())
    expected = {"spatial": {"test"}, "temporal": {"test", "ood_time"}}[protocol]
    assert set(results["splits"]) == expected
    assert 0.0 <= results["splits"]["test"]["macro_f1"] <= 1.0
    assert (run_dir / "best.pt").exists() and (run_dir / "summary.json").exists()
    if model == "resnet50":
        assert (tmp_path / "image_norm.json").exists()


def test_rf_features_shapes_and_majority() -> None:
    import numpy as np

    from nilevit.models import rf_features as rf

    meteo = np.random.default_rng(0).normal(size=(3, 90, 7)).astype(np.float32)
    meteo[0, :, 0] = np.nan  # a fully missing channel stays NaN (imputed later)
    refl = np.full((3, 6, 8, 8), 1000.0, dtype=np.float32)
    refl[:, 3] = 3000.0  # NIR > red -> NDVI 0.5
    valid = np.ones((3, 8, 8), dtype=bool)
    valid[2] = False
    x = np.concatenate([rf.meteo_features(meteo), rf.image_features(refl, valid)], axis=1)
    assert x.shape == (3, len(rf.feature_names()))
    names = rf.feature_names()
    assert x[0, names.index("era5_t2m_finite")] == 0.0
    assert x[1, names.index("ndvi_mean")] == pytest.approx(0.5)
    assert np.isnan(x[2, names.index("ndvi_mean")])
    labels = np.full((3, 4, 4), 255, dtype=np.uint8)
    labels[0, :3] = 2
    labels[1] = 3
    labels[1, 0, 0] = 1
    assert rf.majority_label(labels).tolist() == [2, 3, -1]


def test_rf_script_end_to_end(release, tmp_path: Path) -> None:  # noqa: F811
    from typer.testing import CliRunner

    spec = importlib.util.spec_from_file_location(
        "train_rf", REPO_ROOT / "scripts/train/train_rf.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "runs"
    args = [
        "--source",
        str(release),
        "--n-estimators",
        "10",
        "--out-dir",
        str(out),
        "--n-jobs",
        "1",
        "--protocol",
        "temporal",
    ]
    res = CliRunner().invoke(module.app, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    (run_dir,) = out.iterdir()
    results = json.loads((run_dir / "results.json").read_text())
    assert set(results["splits"]) == {"validation", "test", "ood_time"}
    assert results["splits"]["test"]["compound_pr_auc"] is not None


def test_baselines_table(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    spec = importlib.util.spec_from_file_location(
        "baselines_table", REPO_ROOT / "scripts/eval/baselines_table.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def split(macro: float) -> dict:
        return {
            "n": 10,
            "macro_f1": macro,
            "f1": [0.5, 0.6, 0.7, 0.8],
            "compound_pr_auc": 0.9,
            "miou": 0.4,
            "kappa": 0.3,
        }

    runs = [
        ("lstm_meteo-spatial-1-20261201", "lstm_meteo", "spatial", {"test": split(0.1)}),
        ("lstm_meteo-spatial-1-20261210", "lstm_meteo", "spatial", {"test": split(0.6)}),
        (
            "resnet50-temporal-1-20261210",
            "resnet50",
            "temporal",
            {"test": split(0.5), "ood_time": split(0.4)},
        ),
    ]
    for name, model, protocol, splits in runs:
        d = tmp_path / name
        d.mkdir()
        (d / "results.json").write_text(
            json.dumps({"run_name": name, "model": model, "protocol": protocol, "splits": splits})
        )
    res = CliRunner().invoke(module.app, ["--runs", str(tmp_path), "--out", str(tmp_path / "t.md")])
    assert res.exit_code == 0, res.output
    text = (tmp_path / "t.md").read_text()
    assert "**0.600**" in text and "**0.100**" not in text  # newest run wins
    assert "| ResNet-50 (imagery, scratch) | ood_time |" in text


def test_resume_continues_after_last_epoch(release, tmp_path: Path) -> None:  # noqa: F811
    from nilevit.data import nile_compound as nc
    from nilevit.models.baselines import build_model
    from nilevit.train.loop import TrainConfig, fit

    train = nc.NileCompound(release, "train")
    val = nc.NileCompound(release, "validation")
    common = {
        "run_name": "r",
        "batch_size": 2,
        "num_workers": 0,
        "out_dir": str(tmp_path),
        "warmup_steps": 1,
        "patience": 100,
    }
    first = fit(
        build_model("lstm_meteo"), train, val, TrainConfig(epochs=2, **common), log=lambda _: None
    )
    assert first["epochs_run"] == 2
    logs: list[str] = []
    second = fit(
        build_model("lstm_meteo"),
        train,
        val,
        TrainConfig(epochs=4, resume=True, **common),
        log=logs.append,
    )
    assert second["epochs_run"] == 4 and logs[0].startswith("resumed r after epoch 1")
    assert [h["epoch"] for h in second["history"]] == [0, 1, 2, 3]
