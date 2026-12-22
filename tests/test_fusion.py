"""M7 Nile-ViT v0: shapes, LoRA wiring, fusion variants, PRD 5.3 loss, checkpointing,
and an end-to-end smoke run of the training script on the tiny synthetic release.

Uses the tiny Prithvi config with random weights so it runs offline on CPU.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

import nilevit  # noqa: F401  (first: points PROJ at the venv before terratorch loads)

torch = pytest.importorskip("torch")
pytest.importorskip("terratorch")

from nilevit.models.fusion import FUSIONS, LoRALinear, NileViT, param_budget  # noqa: E402
from nilevit.train.loop import checkpoint_state, load_best  # noqa: E402
from nilevit.train.losses import dice_loss, patch_majority  # noqa: E402
from tests.test_nile_compound import release  # noqa: E402, F401  (fixture)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "train" / "train_baseline.py"
TINY = "terratorch_prithvi_eo_v2_tiny_tl"


def _batch(b: int = 2) -> dict:
    return {
        "image": torch.randn(b, 6, 224, 224),
        "image_valid": torch.ones(b, 224, 224, dtype=torch.bool),
        "label": torch.randint(0, 4, (b, 224, 224)),
        "meteo": torch.randn(b, 90, 7),
        "meteo_valid": torch.ones(b, 90, 7, dtype=torch.bool),
    }


def _model(**kw) -> NileViT:
    args = {"pretrained": False, "backbone": TINY, "dim": 64, "meteo_dim": 32,
            "meteo_layers": 1, "meteo_ffn": 64}  # fmt: skip
    return NileViT(**{**args, **kw})


@pytest.mark.parametrize("fusion", FUSIONS)
def test_shapes_and_gradients(fusion: str) -> None:
    torch.manual_seed(0)
    model = _model(fusion=fusion).train()
    batch = _batch()
    logits = model(batch)
    assert logits.shape == (2, 4, 224, 224)
    assert model.aux_logits.shape == (2, 4)
    model.loss(logits, batch).backward()
    lora = [n for n, p in model.named_parameters() if "lora_" in n]
    assert lora, "LoRA adapters missing"
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
        else:
            assert name.startswith("backbone.") and "lora_" not in name, name


def test_lora_only_trains_adapters() -> None:
    model = _model()
    budget = param_budget(model)
    assert budget["lora"] > 0 and budget["frozen"] > 1_000_000
    trainable_backbone = [
        n for n, p in model.backbone.named_parameters() if p.requires_grad and "lora_" not in n
    ]
    assert trainable_backbone == []


def test_lora_linear_starts_as_identity() -> None:
    base = torch.nn.Linear(8, 24)
    layer = LoRALinear(base, r=4, alpha=4, dropout=0.0)
    x = torch.randn(3, 8)
    assert torch.allclose(layer(x), base(x))
    assert layer.weight is base.weight and not base.weight.requires_grad
    assert layer.lora_A.weight.requires_grad and layer.lora_B.weight.requires_grad


def test_frozen_backbone_option() -> None:
    model = _model(lora_r=0).train()
    assert "lora" not in param_budget(model)
    assert not model.backbone.training
    batch = _batch(1)
    model.loss(model(batch), batch).backward()
    assert all(p.grad is None for p in model.backbone.parameters())


def test_meteo_skip_reaches_every_pixel() -> None:
    """With the image head zeroed, the output is exactly the meteo patch logits."""
    model = _model().eval()
    for p in model.head.out.parameters():
        torch.nn.init.zeros_(p)
    with torch.no_grad():
        logits = model(_batch(1))
    expected = model.aux_logits[:, :, None, None].expand_as(logits)
    assert torch.allclose(logits, expected, atol=1e-6)


def test_unknown_fusion_rejected() -> None:
    with pytest.raises(ValueError, match="choose from"):
        _model(fusion="mid_concat")


def test_prd_parameter_budget() -> None:
    """PRD 5.4 acceptance: trainable parameters in [9 M, 12 M] for the full v0 config."""
    model = NileViT(pretrained=False)  # Prithvi-EO-2.0-300M shapes, random weights
    budget = param_budget(model)
    assert 9_000_000 <= budget["total"] <= 12_000_000, budget
    assert budget["frozen"] > 300_000_000


def test_dice_and_patch_majority() -> None:
    target = torch.tensor([[[3, 3], [0, 255]], [[255, 255], [255, 255]], [[1, 2], [2, 2]]])
    assert patch_majority(target).tolist() == [3, 255, 2]
    perfect = torch.nn.functional.one_hot(torch.tensor([[[1, 2], [3, 3]]]), 4)
    perfect = perfect.permute(0, 3, 1, 2).float() * 50
    assert dice_loss(perfect, torch.tensor([[[1, 2], [3, 3]]])).item() < 1e-3
    wrong = dice_loss(perfect, torch.tensor([[[2, 3], [1, 1]]])).item()
    assert wrong > 0.7  # eps=1 smoothing on a 4-pixel toy
    # nodata pixels contribute nothing
    masked = dice_loss(perfect, torch.tensor([[[1, 2], [255, 255]]]))
    assert masked.item() < 0.5


def test_checkpoint_keeps_lora_drops_frozen(tmp_path: Path) -> None:
    model = _model()
    state = checkpoint_state(model)
    assert any("lora_" in k for k in state)
    assert not any(k.startswith("backbone.") and "lora_" not in k for k in state)
    torch.save({"model": state}, tmp_path / "best.pt")
    fresh = _model()
    load_best(fresh, tmp_path)
    key = next(k for k in state if "lora_B" in k)
    assert torch.equal(fresh.state_dict()[key], state[key])


def _load_script():
    spec = importlib.util.spec_from_file_location("train_baseline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_baseline"] = module
    spec.loader.exec_module(module)
    return module


def test_m7_gate_is_strict() -> None:
    gate = _load_script().m7_gate
    assert gate({"macro_f1": 0.60, "f1": [0, 0, 0, 0.51]})["pass"]
    assert not gate({"macro_f1": 0.556, "f1": [0, 0, 0, 0.6]})["pass"]
    assert not gate({"macro_f1": 0.70, "f1": [0, 0, 0, 0.504]})["pass"]


def test_training_script_smoke(release: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    from typer.testing import CliRunner

    module = _load_script()
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        "model: nile_vit\n"
        "model_args: {backbone: " + TINY + ", dim: 64, meteo_dim: 32, meteo_layers: 1,"
        " meteo_ffn: 64}\n"
        "image_norm: prithvi\nfocal_gamma: 2.0\nepochs: 2\nbatch_size: 2\nwarmup_steps: 1\n",
        encoding="utf-8",
    )
    args = (
        f"nile_vit --source {release} --config {cfg} --random-init --fusion film "
        f"--num-workers 0 --max-steps-per-epoch 2 --focal-gamma 0 --dice-weight 0 --out-dir {tmp_path / 'runs'} "
        f"--run-name smoke --class-weights {REPO_ROOT / 'configs' / 'class_weights_v1.json'}"
    )
    result = CliRunner().invoke(module.app, args.split())
    assert result.exit_code == 0, result.output
    assert "M7 gate:" in result.output
    assert "meteo head alone" in result.output
    out = json.loads((tmp_path / "runs" / "smoke" / "results.json").read_text())
    assert out["model"] == "nile_vit" and "m7_gate" in out
    assert "meteo_head" in out["splits"]["test"]
    best = torch.load(tmp_path / "runs" / "smoke" / "best.pt", weights_only=False)
    assert any("lora_" in k for k in best["model"])


def test_lstm_warm_start_reproduces_baseline(tmp_path: Path) -> None:
    """Warm-started from an lstm_meteo checkpoint, the fused model's output is exactly the
    LSTM baseline's patch logits on every pixel (the image head starts at zero)."""
    from nilevit.models.baselines import LSTMMeteo

    torch.manual_seed(0)
    lstm = LSTMMeteo().eval()
    torch.save({"model": lstm.state_dict()}, tmp_path / "best.pt")
    model = _model(
        meteo_encoder="lstm", meteo_dim=128, meteo_layers=2, meteo_init=str(tmp_path / "best.pt")
    ).eval()
    batch = _batch(2)
    with torch.no_grad():
        fused, base = model(batch), lstm(batch)
    assert torch.allclose(fused, base, atol=1e-5)


def test_meteo_init_needs_lstm_encoder(tmp_path: Path) -> None:
    from nilevit.models.baselines import LSTMMeteo

    torch.save({"model": LSTMMeteo().state_dict()}, tmp_path / "best.pt")
    with pytest.raises(ValueError, match="meteo_encoder: lstm"):
        _model(meteo_init=str(tmp_path / "best.pt"))


@pytest.mark.parametrize("fusion", ["cross_attn", "early_concat"])
def test_clay_backbone(fusion: str) -> None:
    """Clay v1 (random weights): same output shape, LoRA on its 12 blocks, only adapters train."""
    torch.manual_seed(0)
    model = _model(backbone="timm_clay_v1_base", fusion=fusion).train()
    adapted = {n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A" in n}
    assert len(adapted) == 36  # to_qkv + two MLP layers, 12 blocks
    batch = _batch(1)
    assert model.image_tokens(batch["image"]).shape == (1, 196, 768)
    logits = model(batch)
    assert logits.shape == (1, 4, 224, 224)
    model.loss(logits, batch).backward()
    for name, p in model.named_parameters():
        assert (p.grad is not None) == p.requires_grad, name
        if name.startswith("backbone.") and "lora_" not in name:
            assert not p.requires_grad, name


def test_early_concat_enters_at_the_patch_embedding() -> None:
    """Zero-initialised it changes nothing; with weights, meteo changes the image tokens."""
    model = _model(fusion="early_concat", meteo_skip=False).eval()
    batch = _batch(1)
    other = {**batch, "meteo": batch["meteo"] + 1}
    with torch.no_grad():
        assert torch.equal(model(batch), model(other))
        torch.nn.init.normal_(model.fusion.to_embed.weight, std=0.02)
        assert not torch.allclose(model(batch), model(other))
    assert model._offset is None  # never leaks into a later call


def test_meteo_only_control(tmp_path: Path) -> None:
    """No image path at all; warm-started it is exactly the LSTM baseline."""
    from nilevit.models.baselines import LSTMMeteo

    lstm = LSTMMeteo().eval()
    torch.save({"model": lstm.state_dict()}, tmp_path / "best.pt")
    model = _model(use_image=False, meteo_encoder="lstm", meteo_dim=128, meteo_layers=2,
                   meteo_init=str(tmp_path / "best.pt"))  # fmt: skip
    assert set(param_budget(model)) == {"meteo", "aux_head", "total", "frozen"}
    batch = _batch(2)
    del batch["image"]
    with torch.no_grad():
        assert torch.allclose(model.eval()(batch), lstm(batch), atol=1e-6)
    logits = model.train()(batch)
    model.loss(logits, batch).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_script_controls_write_samples(release: Path, tmp_path: Path) -> None:  # noqa: F811
    """The meteo-only run trains, saves per-patch confusions that add up to its scores, and
    its checkpoint scores the same through --eval-checkpoint."""
    import numpy as np
    from typer.testing import CliRunner

    from nilevit.eval.bootstrap import f1_scores
    from nilevit.models.baselines import LSTMMeteo

    module = _load_script()
    torch.save({"model": LSTMMeteo().state_dict()}, tmp_path / "lstm.pt")
    base = (
        f"--source {release} --num-workers 0 --batch-size 2 --out-dir {tmp_path / 'runs'} "
        f"--class-weights {REPO_ROOT / 'configs' / 'class_weights_v1.json'} "
        f"--meteo-norm {REPO_ROOT / 'configs' / 'meteo_norm_v1.json'} "
    )
    nile = (
        f"nile_vit --config {REPO_ROOT / 'configs/model/nile_vit_v0_lstm.yaml'} --meteo-only "
        f"--epochs 1 --meteo-init {tmp_path / 'lstm.pt'} "
    )
    runs = [
        nile + "--run-name mo",
        nile + f"--run-name again --eval-checkpoint {tmp_path / 'runs/mo/best.pt'}",
        f"lstm_meteo --run-name base --eval-checkpoint {tmp_path / 'lstm.pt'}",
    ]
    scores = {}
    for args in runs:
        result = CliRunner().invoke(module.app, (base + args).split())
        assert result.exit_code == 0, result.output
        name = args.split("--run-name ")[1].split()[0]
        folder = tmp_path / "runs" / name
        out = json.loads((folder / "results.json").read_text())
        assert out["complete"]
        with np.load(folder / "test_samples.npz") as z:
            assert len(z["sample_id"]) == len(z["confusion"]) == out["splits"]["test"]["n"]
            macro, compound = f1_scores(z["confusion"].sum(axis=0))
        assert macro == pytest.approx(out["splits"]["test"]["macro_f1"])
        assert compound == pytest.approx(out["splits"]["test"]["f1"][3])
        scores[name] = macro
    assert scores["mo"] == scores["again"]
