"""Nile-ViT v0: the fused imagery + meteo model (PRD 5.1-5.3; milestone M7).

Shape walk-through for one batch (PRD 5.1 numbering)::

    image (B, 6, 224, 224) --(1) Prithvi-EO-2.0-300M, T=1, LoRA r=16 --> (B, 196, 1024)
    meteo (B, 90, 7) + flags --(2) Time2Vec + Transformer (4 x d256) --> (B, 90, 256)
    (3) project both to d=512
    (4) fusion: cross_attn (default) | late_concat | film | early_concat --> (B, 196, 512)
    (5) tokens -> grid (B, 512, 14, 14)
    (6) light upsampling head, x16                            --> (B, 4, 224, 224)

Two choices go beyond the PRD, both driven by the M6 result (F3: single-date imagery
alone is near chance, the meteo series carries most of the signal):

- **Meteo logit skip** (``meteo_skip``, on by default). The auxiliary meteo-only head
  (PRD 5.3) also adds its patch logits to every pixel of the fused output, so the
  model starts from a meteo-only prediction and the image path learns a spatial
  correction to it. Without it, a weak image path can drown the meteo signal.
- **Validity flags** go into the meteo encoder beside the z-scored values (as in the
  LSTM baseline), since about 1 in 10 meteo values is missing.

M8 ablation options (deviations G9-G11): ``early_concat`` feeds the raw meteo series in at the
patch embedding instead of after the backbone; a Clay v1 backbone (``backbone:
timm_clay_v1_base``) replaces Prithvi; ``use_image=False`` drops the image path, leaving the
meteo head alone under the same loss (the meteo-only control).

``lora_r=0`` gives a fully frozen backbone (the M8 "frozen" arm). The backbone's
frozen weights are not saved in checkpoints; the LoRA weights are (see
``nilevit.train.loop.checkpoint_state``).
"""

from __future__ import annotations

import contextlib

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from nilevit.schemas import LABEL_NODATA, NUM_CLASSES

IMAGE_SIZE = 224
GRID = IMAGE_SIZE // 16
PRITHVI_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
CLAY_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]  # same six HLS bands
CLAY_GSD = 30.0  # HLS ground sampling distance in metres; scales Clay's position encoding
FUSIONS = ("cross_attn", "late_concat", "film", "early_concat")
METEO_ENCODERS = ("transformer", "lstm")
# Attention qkv and both MLP layers (PRD 5.2): Prithvi's names, then Clay's.
LORA_TARGETS = ("qkv", "fc1", "fc2", "to_qkv", "net.1", "net.3")
METEO_STEPS, METEO_CHANNELS = 90, 7


class Time2Vec(nn.Module):
    """Time2Vec (Kazemi et al. 2019) over the day index: 1 linear + ``k - 1`` sine terms."""

    def __init__(self, k: int = 8) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, k - 1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:  # t: (T,) -> (T, k)
        t = t[:, None]
        return torch.cat([self.linear(t), torch.sin(self.periodic(t))], dim=-1)


class MeteoEncoder(nn.Module):
    """(B, 90, C) values + (B, 90, C) validity flags -> (B, 90, d) tokens and (B, d) pooled.

    Inputs are ``[values, flags, Time2Vec(day)]``, a linear embedding, and a pre-norm
    Transformer encoder (PRD 5.1 step 2). Pooling is a learned CLS token.
    """

    def __init__(
        self,
        channels: int = 7,
        *,
        steps: int = 90,
        d_model: int = 256,
        heads: int = 4,
        layers: int = 4,
        ffn: int = 512,
        dropout: float = 0.1,
        t2v_k: int = 8,
    ) -> None:
        super().__init__()
        self.steps = steps
        self.t2v = Time2Vec(t2v_k)
        self.embed = nn.Linear(2 * channels + t2v_k, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ffn, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(
        self, meteo: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = meteo.shape
        day = torch.arange(t, device=meteo.device, dtype=meteo.dtype) / self.steps
        time = self.t2v(day)[None].expand(b, -1, -1)
        x = self.embed(torch.cat([meteo, valid.to(meteo.dtype), time], dim=-1))
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1)
        x = self.norm(self.encoder(x))
        return x[:, 1:], x[:, 0]


class LSTMMeteoEncoder(nn.Module):
    """The M6 LSTM baseline's encoder: (values + flags) -> 2-layer LSTM.

    Returns per-day states ``(B, 90, hidden)`` as fusion tokens and the last layer's final
    state ``(B, hidden)`` as the pooled vector. Parameter names match
    ``nilevit.models.baselines.LSTMMeteo`` so its checkpoint loads (``meteo_init``).
    """

    def __init__(
        self, channels: int = 7, *, hidden: int = 128, layers: int = 2, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            2 * channels, hidden, num_layers=layers, batch_first=True, dropout=dropout
        )

    def forward(
        self, meteo: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([meteo, valid.to(meteo.dtype)], dim=-1)
        out, (h, _) = self.lstm(x)
        return out, h[-1]


class CrossAttnFusion(nn.Module):
    """h_f = h_v + CrossAttn(q=h_v, kv=h_m), then a width-1x feed-forward block (one layer)."""

    def __init__(self, dim: int = 512, heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )

    def forward(self, hv: torch.Tensor, hm: torch.Tensor, _pooled: torch.Tensor) -> torch.Tensor:
        kv = self.norm_kv(hm)
        hv = hv + self.attn(self.norm_q(hv), kv, kv, need_weights=False)[0]
        return hv + self.ff(self.norm_ff(hv))


class LateConcatFusion(nn.Module):
    """No attention: the pooled meteo vector is concatenated to every image token."""

    def __init__(self, dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, hv: torch.Tensor, _hm: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        return self.mix(torch.cat([hv, pooled[:, None].expand_as(hv)], dim=-1))


class FiLMFusion(nn.Module):
    """h_f = gamma(m) * h_v + beta(m), initialised to the identity."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.to_gb = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)

    def forward(self, hv: torch.Tensor, _hm: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.to_gb(pooled).chunk(2, dim=-1)
        return (1 + gamma[:, None]) * hv + beta[:, None]


class EarlyConcatFusion(nn.Module):
    """Meteo concatenated to the image at the input, as spatially constant extra channels.

    Patch-embedding ``concat(image, m)`` with ``m`` constant over the patch equals
    ``embed(image) + linear(m)``, so this is one linear map from the flattened 90-day series
    (values + validity flags) to the backbone width, added to every patch embedding before
    the first block. Zero-initialised: the pretrained backbone starts out unchanged and its
    LoRA adapters learn to use the signal. There is no fusion after the backbone.
    """

    def __init__(self, vis_dim: int, steps: int = METEO_STEPS, channels: int = METEO_CHANNELS):
        super().__init__()
        self.to_embed = nn.Linear(2 * channels * steps, vis_dim)
        nn.init.zeros_(self.to_embed.weight)
        nn.init.zeros_(self.to_embed.bias)

    def offset(self, meteo: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = torch.cat([meteo, valid.to(meteo.dtype)], dim=-1).flatten(1)
        return self.to_embed(x)[:, None]  # (B, 1, D)


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True)
    )


class UpHead(nn.Module):
    """PRD 5.1 step 6, "UPerNet-light": three conv blocks with x2, x2, x4 upsampling."""

    def __init__(
        self, dim: int = 512, num_classes: int = NUM_CLASSES, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.b1 = _conv_block(dim, 256)
        self.b2 = _conv_block(256, 128)
        self.b3 = _conv_block(128, 64)
        self.out = nn.Sequential(nn.Dropout2d(dropout), nn.Conv2d(64, num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, dim, 14, 14)
        x = F.interpolate(self.b1(x), scale_factor=2, mode="bilinear", align_corners=False)
        x = F.interpolate(self.b2(x), scale_factor=2, mode="bilinear", align_corners=False)
        x = self.b3(x)  # 56 x 56
        x = self.out(x)
        return F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a trainable low-rank update (Hu et al. 2021).

    ``y = base(x) + (alpha / r) * B(A(dropout(x)))`` with B initialised to zero, so the
    wrapped layer starts out identical to the pretrained one. Written here instead of
    using ``peft`` so the adapters do not depend on the peft/transformers versions that
    happen to be installed (Colab's broke ``peft.inject_adapter_in_model``).
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.drop = nn.Dropout(dropout)
        self.scaling = alpha / r

    @property
    def weight(self) -> torch.Tensor:  # for code that reads ``layer.weight`` directly
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(self.drop(x))) * self.scaling


def add_lora(backbone: nn.Module, r: int, alpha: int, dropout: float) -> int:
    """Wrap the PRD 5.2 targets (``qkv``, ``mlp.fc1``, ``mlp.fc2``) with LoRA in place, or
    their Clay equivalents (``to_qkv``, ``net.1``, ``net.3``).

    Freezes the backbone; only the adapter weights train. Returns the number of
    adapted linear layers.
    """
    backbone.requires_grad_(False)
    targets = [
        name
        for name, module in backbone.named_modules()
        if isinstance(module, nn.Linear) and name.endswith(tuple(f".{t}" for t in LORA_TARGETS))
    ]
    if not targets:
        raise RuntimeError(f"LoRA found none of {LORA_TARGETS} in the backbone")
    for name in targets:
        parent_name, _, child = name.rpartition(".")
        parent = backbone.get_submodule(parent_name) if parent_name else backbone
        setattr(parent, child, LoRALinear(getattr(parent, child), r, alpha, dropout))
    return len(targets)


def build_backbone(name: str, *, pretrained: bool) -> nn.Module:
    """A TerraTorch backbone for the six HLS bands at 224 x 224, single date."""
    from terratorch.registry import BACKBONE_REGISTRY

    if "clay" in name:
        return BACKBONE_REGISTRY.build(
            name, pretrained=pretrained, bands=CLAY_BANDS, img_size=IMAGE_SIZE
        )
    return BACKBONE_REGISTRY.build(name, pretrained=pretrained, bands=PRITHVI_BANDS, num_frames=1)


class NileViT(nn.Module):
    """Prithvi-EO-2.0 or Clay v1 (LoRA) + meteo Transformer + fusion + light head.

    ``forward`` returns pixel logits ``(B, 4, 224, 224)`` like every M6 baseline, and keeps
    the meteo-only patch logits in ``self.aux_logits`` for :meth:`loss`.
    """

    modality = "fused"

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        *,
        backbone: str = "terratorch_prithvi_eo_v2_300",
        pretrained: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        fusion: str = "cross_attn",
        dim: int = 512,
        meteo_dim: int = 256,
        meteo_layers: int = 4,
        meteo_heads: int = 4,
        meteo_ffn: int = 512,
        dropout: float = 0.1,
        meteo_skip: bool = True,
        aux_weight: float = 0.1,
        dice_weight: float = 0.3,
        meteo_encoder: str = "transformer",
        meteo_dropout: float = 0.2,
        meteo_init: str | None = None,
        use_image: bool = True,
    ) -> None:
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion {fusion!r}: choose from {FUSIONS}")
        if meteo_encoder not in METEO_ENCODERS:
            raise ValueError(f"meteo_encoder {meteo_encoder!r}: choose from {METEO_ENCODERS}")
        self.use_image = use_image
        self.lora_r = lora_r
        self.is_clay = "clay" in backbone

        if meteo_encoder == "lstm":
            self.meteo = LSTMMeteoEncoder(
                hidden=meteo_dim, layers=meteo_layers, dropout=meteo_dropout
            )
        else:
            self.meteo = MeteoEncoder(
                d_model=meteo_dim, heads=meteo_heads, layers=meteo_layers, ffn=meteo_ffn,
                dropout=dropout,
            )  # fmt: skip
        self.aux_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(meteo_dim, num_classes))
        self.meteo_skip = meteo_skip
        self.aux_weight = aux_weight
        self.dice_weight = dice_weight
        self.aux_logits: torch.Tensor | None = None
        if use_image:
            self._build_image_path(
                backbone, pretrained, fusion, dim, meteo_dim, num_classes, dropout,
                lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            )  # fmt: skip
        if meteo_init:
            self.load_meteo_baseline(meteo_init)

    def _build_image_path(
        self,
        backbone: str,
        pretrained: bool,
        fusion: str,
        dim: int,
        meteo_dim: int,
        num_classes: int,
        dropout: float,
        *,
        lora_alpha: int,
        lora_dropout: float,
    ) -> None:
        self.backbone = build_backbone(backbone, pretrained=pretrained)
        if self.lora_r > 0:
            add_lora(self.backbone, self.lora_r, lora_alpha, lora_dropout)
        else:
            self.backbone.requires_grad_(False)
        vis_dim = 768 if self.is_clay else self.backbone.embed_dim
        self.proj_v = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, dim))
        self.pos = nn.Parameter(torch.zeros(1, GRID * GRID, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.fusion_kind = fusion
        self.fusion = {
            "cross_attn": lambda: CrossAttnFusion(dim, dropout=dropout),
            "late_concat": lambda: LateConcatFusion(dim, dropout=dropout),
            "film": lambda: FiLMFusion(dim),
            "early_concat": lambda: EarlyConcatFusion(vis_dim),
        }[fusion]()
        self._offset: torch.Tensor | None = None
        if fusion == "early_concat":  # nothing is fused after the backbone
            embed = (
                self.backbone.clay_encoder.patch_embedding
                if self.is_clay
                else self.backbone.patch_embed
            )
            embed.register_forward_hook(self._add_offset)
        else:
            self.proj_m = nn.Linear(meteo_dim, dim)
        self.head = UpHead(dim, num_classes, dropout)

    def _add_offset(self, _module: nn.Module, _args: tuple, out):
        """Forward hook on the patch embedding (``early_concat``). Clay returns a tuple."""
        if self._offset is None:
            return out
        if isinstance(out, tuple):
            return (out[0] + self._offset, *out[1:])
        return out + self._offset

    def load_meteo_baseline(self, path: str) -> None:
        """Warm-start from an M6 ``lstm_meteo`` checkpoint (``best.pt``).

        Loads its LSTM into the meteo encoder and its classifier into the meteo head, and
        with ``meteo_skip`` zeroes the image head's last layer. The model then starts out
        making exactly the LSTM baseline's predictions, and training learns what the
        imagery adds on top (deviation G7). Without the skip the image head keeps its
        random initialisation, since it is the only path to the output.
        """
        if not isinstance(self.meteo, LSTMMeteoEncoder):
            raise ValueError("meteo_init needs meteo_encoder: lstm")
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("model", state)
        lstm = {k.removeprefix("lstm."): v for k, v in state.items() if k.startswith("lstm.")}
        head = {k.removeprefix("head."): v for k, v in state.items() if k.startswith("head.")}
        if not lstm or not head:
            raise KeyError(f"{path}: not an lstm_meteo checkpoint (no lstm.* / head.* keys)")
        self.meteo.lstm.load_state_dict(lstm)  # strict: shapes must match the baseline
        self.aux_head.load_state_dict(head)
        if self.use_image and self.meteo_skip:
            for p in self.head.out.parameters():
                nn.init.zeros_(p)

    def train(self, mode: bool = True) -> NileViT:
        super().train(mode)
        if self.use_image and self.lora_r == 0:
            self.backbone.eval()  # frozen: keep it deterministic
        return self

    def image_tokens(self, image: torch.Tensor) -> torch.Tensor:
        """(B, 6, 224, 224) -> (B, 196, D) last-layer patch tokens (CLS dropped).

        Clay's 8-pixel patches give a 28 x 28 grid; it is mean-pooled 2 x 2 to 14 x 14 so
        everything after the backbone is the same for both backbones."""
        frozen = self.lora_r == 0 and self._offset is None
        with torch.no_grad() if frozen else contextlib.nullcontext():
            feats = self.backbone(image, gsd=CLAY_GSD) if self.is_clay else self.backbone(image)
        tokens = feats[-1] if isinstance(feats, list | tuple) else feats
        if not self.is_clay:
            return tokens[:, -GRID * GRID :]
        b, _n, d = tokens.shape
        grid = tokens[:, 1:].transpose(1, 2).reshape(b, d, 2 * GRID, 2 * GRID)
        return F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)

    def forward(self, batch: dict) -> torch.Tensor:
        meteo, valid = batch["meteo"], batch["meteo_valid"]
        hm, pooled = self.meteo(meteo, valid)
        aux = self.aux_head(pooled)  # (B, C) meteo-only patch logits
        self.aux_logits = aux
        if not self.use_image:
            return aux[:, :, None, None].expand(-1, -1, IMAGE_SIZE, IMAGE_SIZE)

        early = self.fusion_kind == "early_concat"
        self._offset = self.fusion.offset(meteo, valid) if early else None
        try:
            hv = self.proj_v(self.image_tokens(batch["image"])) + self.pos
        finally:
            self._offset = None
        hf = hv if early else self.fusion(hv, self.proj_m(hm), self.proj_m(pooled))
        b, _n, d = hf.shape
        logits = self.head(hf.transpose(1, 2).reshape(b, d, GRID, GRID))
        if self.meteo_skip:
            logits = logits + aux[:, :, None, None]
        return logits

    def loss(
        self,
        logits: torch.Tensor,
        batch: dict,
        *,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
    ) -> torch.Tensor:
        """PRD 5.3: focal CE + dice_weight * Dice(classes 1-3) + aux_weight * CE(meteo head)."""
        from nilevit.train.losses import dice_loss, patch_majority, segmentation_loss

        target = batch["label"]
        loss = segmentation_loss(logits, target, weight=weight, gamma=gamma)
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * dice_loss(logits, target)
        if self.aux_weight > 0 and self.aux_logits is not None:
            patch = patch_majority(target)
            keep = patch != LABEL_NODATA
            if keep.any():
                aux = F.cross_entropy(self.aux_logits[keep].float(), patch[keep], weight=weight)
                loss = loss + self.aux_weight * aux
        return loss


def build_nile_vit(**kwargs) -> NileViT:
    return NileViT(**kwargs)


def param_budget(model: NileViT) -> dict[str, int]:
    """Trainable parameters per module (PRD 5.4 table)."""
    groups: dict[str, int] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = "lora" if "lora_" in name else name.split(".")[0]
        groups[key] = groups.get(key, 0) + p.numel()
    groups["total"] = sum(groups.values())
    groups["frozen"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return groups


__all__ = [
    "FUSIONS",
    "METEO_ENCODERS",
    "EarlyConcatFusion",
    "LSTMMeteoEncoder",
    "LoRALinear",
    "NileViT",
    "add_lora",
    "build_nile_vit",
    "param_budget",
]
