"""Generate README.md (model card) + modeling.py for each staged HF repo under staging/hf/.

  ../.venv/bin/python scripts/hf_upload/generate_repo_artifacts.py

Grading repos get a shared self-contained modeling.py (timm backbone + funnel head,
load_model(safetensors, config) -> GradingModel, CORN decode helpers). The segmenter
repo gets its own (UNetVessel 5-head). Checkpoint tables are built from each staged
meta.json (val QWK). Nothing here contacts Hugging Face.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGING = REPO / "staging/hf"

GRADING_REPOS = ["3ch-unbalanced", "3ch-balanced", "4ch-unbalanced", "7ch-unbalanced"]
SEG_REPO = "seg-unet-5head"
GITHUB = "https://github.com/ahmed-farhanur-rashid/gradeeye"

REPO_META = {
    "3ch-unbalanced": {
        "variant": "3ch",
        "blurb": ("3-channel RGB grading with **natural (unbalanced) class proportions**, plain CORN "
                  "(no class weights). This is the pool-selected arm of the paper's matrix "
                  "(`pools.unbalanced`) and the **primary model configuration**."),
        "channels": "RGB only (3 input channels).",
    },
    "3ch-balanced": {
        "variant": "3ch",
        "blurb": ("3-channel RGB grading with the **class-balanced sampler** arm (all images kept, "
                  "per-fold balanced weights, `max_ratio: 1.0`), plain CORN. This is the pool-comparison "
                  "arm of the paper's matrix (`pools.balanced`)."),
        "channels": "RGB only (3 input channels).",
    },
    "4ch-unbalanced": {
        "variant": "4ch",
        "blurb": ("4-channel grading: **RGB + union soft-mask** channel, natural class proportions, "
                  "plain CORN. The 4th channel is the segmentation U-Net's UNION sigmoid probability "
                  "map (uint16 pool / 65535 -> [0,1])."),
        "channels": ("RGB (ImageNet-normalized) + 1 soft-mask channel in [0,1] (NOT normalized). "
                     "Mask source: [gradeeye/seg-unet-5head](https://huggingface.co/gradeeye/seg-unet-5head), "
                     "pooled exactly as in the GitHub pipeline."),
    },
    "7ch-unbalanced": {
        "variant": "7ch",
        "blurb": ("7-channel grading: **RGB + MA, HE, EX, SE soft-mask** channels, natural class "
                  "proportions, plain CORN. Each mask channel is the corresponding lesion-head sigmoid "
                  "probability map (uint16 pool / 65535 -> [0,1])."),
        "channels": ("RGB (ImageNet-normalized) + 4 soft-mask channels in [0,1] (NOT normalized): "
                     "MA, HE, EX, SE. Mask source: "
                     "[gradeeye/seg-unet-5head](https://huggingface.co/gradeeye/seg-unet-5head), "
                     "pooled exactly as in the GitHub pipeline."),
    },
}

# --------------------------------------------------------------------------- modeling.py (grading)
GRADING_MODELING = '''"""Self-contained GradeEye grading model (no training-repo imports).

Architecture: timm backbone -> global pool -> funnel head -> 4 CORN logits.
Weights: EMA state dict saved by training; they are the ones that produced the
paper's reported metrics.

Dependencies: torch, timm, safetensors.

    from modeling import load_model, corn_predict, corn_predict_probas
    model = load_model("convnext_tiny/aptos/seed_42/model.safetensors",
                       "convnext_tiny/aptos/seed_42/config.json")
    logits = model(x)                     # (B, 4) raw CORN logits
    label  = corn_predict(logits)         # (B,)   ordinal class in {0..4}
    proba  = corn_predict_probas(logits)  # (B, 5) class probabilities
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

NUM_THRESHOLDS = 4  # 5 ICDR classes -> 4 CORN logits


@dataclass(frozen=True)
class ArchSpec:
    timm_name: str
    channels_last: bool = False
    accepts_img_size: bool = False
    pass_img_size: bool = False
    native_size: int = 384


ARCHS = {
    "convnext_tiny": ArchSpec("convnext_tiny", channels_last=True),
    "convnext_small": ArchSpec("convnext_small.fb_in22k_ft_in1k", channels_last=True),
    "deit3_small_patch16_384": ArchSpec("deit3_small_patch16_384.fb_in1k",
                                        accepts_img_size=True, pass_img_size=True),
    "maxvit_tiny_tf_384": ArchSpec("maxvit_tiny_tf_384", accepts_img_size=True),
}


def adapt_stem(backbone: nn.Module, in_chans: int, mode: str = "zero", std: float = 1e-3) -> str:
    """Extend the first 3-input Conv2d to in_chans inputs (trained weights are loaded after)."""
    if in_chans < 3:
        raise ValueError("in_chans must be >= 3")
    stem_name, stem = None, None
    for name, mod in backbone.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            stem_name, stem = name, mod
            break
    if stem is None:
        raise RuntimeError("no 3-input Conv2d found to adapt")
    if in_chans == 3:
        return stem_name
    if stem.groups != 1:
        raise RuntimeError(f"stem {stem_name} is grouped; cannot adapt")
    w = stem.weight.data
    new = torch.zeros(w.shape[0], in_chans, *w.shape[2:], dtype=w.dtype, device=w.device)
    new[:, :3] = w
    if mode == "small":
        new[:, 3:].normal_(0.0, std)
    elif mode != "zero":
        raise ValueError("extra_chan_init must be 'zero' or 'small'")
    stem.weight = nn.Parameter(new)
    stem.in_channels = in_chans
    return stem_name


class GradingModel(nn.Module):
    def __init__(self, arch: str, in_chans: int = 3, img_size: int = 384,
                 hidden_dim: int = 512, dropout: float = 0.4,
                 num_thresholds: int = NUM_THRESHOLDS, extra_chan_init: str = "zero"):
        super().__init__()
        import timm
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}; supported: {sorted(ARCHS)}")
        spec = ARCHS[arch]
        self.arch, self.in_chans, self.img_size = arch, in_chans, img_size
        kwargs = dict(pretrained=False, num_classes=0, global_pool="avg")
        if spec.accepts_img_size and (spec.pass_img_size or img_size != spec.native_size):
            kwargs["img_size"] = (img_size, img_size)
        self.backbone = timm.create_model(spec.timm_name, **kwargs)
        self.stem_name = adapt_stem(self.backbone, in_chans, extra_chan_init)
        feat = int(self.backbone.num_features)
        self.head = nn.Sequential(
            nn.BatchNorm1d(feat),
            nn.Dropout(dropout),
            nn.Linear(feat, hidden_dim),
            nn.Mish(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_thresholds),
        )
        self.channels_last = spec.channels_last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def load_model(safetensors_path: str | Path, config_path: str | Path) -> GradingModel:
    """Build the architecture from the run's config.json and load the EMA weights."""
    cfg = json.loads(Path(config_path).read_text())
    m, r = cfg["model"], cfg["run"]
    model = GradingModel(
        arch=cfg["arch"],
        in_chans=int(r["in_chans"]),
        img_size=int(m["img_size"]),
        hidden_dim=int(m["head_hidden_dim"]),
        dropout=float(m["dropout"]),
        extra_chan_init=m.get("extra_chan_init", "zero"),
    )
    sd = load_file(str(safetensors_path))
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


# ---------------------------------------------------------------- CORN decode (identical to training)

def corn_logits_to_probas(logits: torch.Tensor) -> torch.Tensor:
    """Conditional probabilities P(y > k | y >= k) = sigmoid(z_k)."""
    return torch.sigmoid(logits)


def corn_cumulative_probas(logits: torch.Tensor) -> torch.Tensor:
    """Unconditional P(y > k) = prod_{j<=k} sigmoid(z_j)."""
    return torch.cumprod(corn_logits_to_probas(logits), dim=1)


def corn_predict(logits: torch.Tensor) -> torch.Tensor:
    """Ordinal class in {0..4}: count of thresholds with P(y > k) > 0.5."""
    return (corn_cumulative_probas(logits) > 0.5).sum(dim=1)


def corn_predict_probas(logits: torch.Tensor) -> torch.Tensor:
    """Per-class probabilities (B, 5) derived from unconditional P(y > k)."""
    unconditional = corn_cumulative_probas(logits)
    b, k = logits.size(0), logits.size(1)
    out = torch.zeros(b, k + 1, device=logits.device, dtype=unconditional.dtype)
    out[:, 0] = 1 - unconditional[:, 0]
    for i in range(1, k):
        out[:, i] = unconditional[:, i - 1] - unconditional[:, i]
    out[:, k] = unconditional[:, k - 1]
    return out.clamp(min=0.0)
'''

# --------------------------------------------------------------------------- modeling.py (segmenter)
SEG_MODELING = '''"""Self-contained GradeEye 5-head lesion U-Net (no training-repo imports).

Encoder: timm efficientnet_b4 (features_only) -> U-Net decoder -> 5 logits
[MA, HE, EX, SE, UNION] at input resolution. Apply sigmoid per head.

Dependencies: torch, timm, safetensors.

    from modeling import load_model
    model = load_model("unet/fgadr_idrid/seed_42/model.safetensors",
                       "unet/fgadr_idrid/seed_42/config.json")
    logits = model(x)          # (B, 5, H, W) logits, head order MA,HE,EX,SE,UNION
    probs  = logits.sigmoid()  # per-lesion probability maps
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file

HEAD_NAMES = ["MA", "HE", "EX", "SE", "UNION"]


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetVessel(nn.Module):
    def __init__(self, encoder: str = "efficientnet_b4", out_channels: int = 5):
        super().__init__()
        self.out_channels = out_channels
        self.encoder = timm.create_model(encoder, pretrained=False, features_only=True)
        c = self.encoder.feature_info.channels()
        self.up5 = nn.ConvTranspose2d(c[4], 256, 2, stride=2)
        self.dec5 = ConvBlock(256 + c[3], 256)
        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec4 = ConvBlock(128 + c[2], 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = ConvBlock(64 + c[1], 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = ConvBlock(32 + c[0], 32)
        self.up1 = nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.dec1 = ConvBlock(32, 32)
        self.final = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        skips = self.encoder(x)
        d = self.dec5(torch.cat([self.up5(skips[4]), skips[3]], dim=1))
        d = self.dec4(torch.cat([self.up4(d), skips[2]], dim=1))
        d = self.dec3(torch.cat([self.up3(d), skips[1]], dim=1))
        d = self.dec2(torch.cat([self.up2(d), skips[0]], dim=1))
        d = self.dec1(self.up1(d))
        return self.final(d)


def load_model(safetensors_path: str | Path, config_path: str | Path) -> UNetVessel:
    """Build the U-Net from the run's config.json and load the saved weights."""
    cfg = json.loads(Path(config_path).read_text())
    model = UNetVessel(encoder=cfg["seg"]["encoder"], out_channels=len(HEAD_NAMES))
    model.load_state_dict(load_file(str(safetensors_path)), strict=True)
    model.eval()
    return model
'''


def table_rows(repo_dir: Path) -> list[tuple[str, str, str, float, str]]:
    rows = []
    for meta_path in sorted(repo_dir.rglob("meta.json")):
        run = meta_path.parent                       # <arch>/<fold>/seed_<n> (or unet/...)
        meta = json.loads(meta_path.read_text())
        parts = run.parts
        if len(parts) >= 3 and parts[-1].startswith("seed_"):
            arch, fold, seed = parts[-3], parts[-2], parts[-1].replace("seed_", "")
        else:
            arch = fold = "?"
            seed = parts[-1]
        rows.append((arch, fold, seed, float(meta["best"]["qwk"]), str(run)))
    return rows


def grading_readme(repo: str) -> str:
    info = REPO_META[repo]
    rows = table_rows(STAGING / repo)
    table = "\n".join(
        f"| `{arch}` | {fold} | {seed} | {qwk:.4f} | `{rel}/` |"
        for arch, fold, seed, qwk, rel in rows)
    siblings = " | ".join(
        f"[{r}](https://huggingface.co/gradeeye/{r})"
        for r in GRADING_REPOS + [SEG_REPO])
    return f"""---
license: cc-by-nc-4.0
tags:
  - medical-imaging
  - diabetic-retinopathy
  - domain-generalization
  - ordinal-regression
  - corn
pipeline_tag: image-classification
library_name: pytorch
---

# GradeEye {repo}

{info["blurb"]}

Part of the GradeEye leave-one-dataset-out (LODO) diabetic-retinopathy grading matrix:
**{len(rows)} checkpoints** = 4 backbones × 4 held-out folds (eyepacs, aptos, messidor2, ddr) × 3 seeds.
Every checkpoint is the **EMA** state dict of the best-validation-QWK step — the weights that
produced the paper's reported metrics. Raw (non-EMA) weights were not kept.

Sibling arms: {siblings}. Code + full pipeline: [{GITHUB}]({GITHUB}).

## Checkpoints

| Architecture | Fold (held-out) | Seed | Val QWK | Path |
|---|---|---:|---:|---|
{table}

Each folder contains `model.safetensors` (weights), `config.json` (full training config),
`meta.json` (training metadata incl. `best.qwk`), and `calibration.json` (see below).

## Preprocessing

1. Neutral border crop + square pad, then resize to 384×384 (identical to the offline
   `00_preprocess` step; see the GitHub repo).
2. RGB -> float [0,1] -> ImageNet normalize: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225).
{("- " + info["channels"]) if repo in ("4ch-unbalanced", "7ch-unbalanced") else "- Input: 3-channel RGB only."}
3. Tensor layout: (B, {3 if repo.startswith("3ch") else 4 if repo.startswith("4ch") else 7}, 384, 384).

## Loading

```python
from modeling import load_model, corn_predict, corn_predict_probas

model = load_model("{rows[0][4]}/model.safetensors",
                   "{rows[0][4]}/config.json")     # GradingModel, eval mode
logits = model(x)                                  # (B, 4) raw CORN logits
label = corn_predict(logits)                       # (B,)   class in {{0..4}}
proba = corn_predict_probas(logits)                # (B, 5)
```

Requirements: `torch`, `timm`, `safetensors`.

## Per-threshold calibration (optional)

`calibration.json` holds calibrators fitted on the **val split only** (binary conditional NLL;
never sees id_test/ood_test). Three alternatives — pick one, apply to the 4 logits *before* decode:

- `global_temperature`: z'_k = z_k / T_global
- `temperature`: z'_k = z_k / T_k (per threshold)
- `bias`: z'_k = z_k + b_k (per threshold)

Decode is unchanged. Fit provenance and per-threshold diagnostics: `results/calibration/`
in the GitHub repo; evaluation protocol: `docs/METHODOLOGY.md` §8.

## Evaluation protocol (summary)

LODO: each fold's held-out dataset is 100% test (never re-split, never used for selection);
checkpoints selected on val QWK only. Reported metrics (QWK, accuracy, macro-F1, AUROC, 95%
bootstrap CIs) for id_test vs ood_test are in the GitHub repo under `results/eval/`.
"""


def seg_readme() -> str:
    repo_dir = STAGING / SEG_REPO
    meta_path = next(repo_dir.rglob("meta.json"))
    run = meta_path.parent
    meta = json.loads(meta_path.read_text())
    cfg = json.loads((run / "config.json").read_text())
    encoder = cfg["seg"]["encoder"]
    heads = ["MA", "HE", "EX", "SE", "UNION"]           # training order (02_train_segmentation)
    best = meta["best"]
    head_rows = "\n".join(
        f"| {h} | {best['per_head'][h]['dice']:.4f} | {best['per_head'][h]['iou']:.4f} | {best['per_head'][h]['n_eval']} |"
        for h in heads)
    return f"""---
license: cc-by-nc-4.0
tags:
  - medical-imaging
  - diabetic-retinopathy
  - lesion-segmentation
  - u-net
pipeline_tag: image-segmentation
library_name: pytorch
---

# GradeEye {SEG_REPO}

5-head retinal lesion U-Net: **timm `{encoder}` encoder** (features_only) + U-Net decoder,
trained on **FGADR + IDRiD** (DDR excluded) at {meta["train_size"]}×{meta["train_size"]}, EMA weights.

| File | Encoder | Heads | Train size | Val mean Dice | Best epoch |
|---|---|---|---:|---:|---:|
| `{run.relative_to(repo_dir)}/model.safetensors` | {encoder} | {", ".join(heads)} | {meta["train_size"]} | {best["dice"]:.4f} | {best["epoch"]} |

Per-head validation Dice / IoU at the selected checkpoint:

| Head | Dice | IoU | n_eval |
|---|---:|---:|---:|
{head_rows}

Output: `(B, 5, H, W)` logits, head order **{", ".join(heads)}** — apply `sigmoid` per head
for probability maps. `input_enhance: {meta["input_enhance"]}` (RGB input, ImageNet-normalized).

These lesion maps are the source of the extra channels used by
[gradeeye/4ch-unbalanced](https://huggingface.co/gradeeye/4ch-unbalanced) (UNION) and
[gradeeye/7ch-unbalanced](https://huggingface.co/gradeeye/7ch-unbalanced) (MA, HE, EX, SE);
pool construction lives in the GitHub pipeline. Code: [{GITHUB}]({GITHUB}).

## Loading

```python
from modeling import load_model

model = load_model("{run.relative_to(repo_dir)}/model.safetensors",
                   "{run.relative_to(repo_dir)}/config.json")   # UNetVessel, eval mode
logits = model(x)                           # (B, 5, 512, 512)
probs = logits.sigmoid()                    # per-lesion probability maps
```

Requirements: `torch`, `timm`, `safetensors`.
"""


def main() -> int:
    missing = [r for r in GRADING_REPOS + [SEG_REPO] if not (STAGING / r).is_dir()]
    if missing:
        print(f"missing staging dirs (run convert first): {missing}", file=sys.stderr)
        return 1
    for repo in GRADING_REPOS:
        (STAGING / repo / "README.md").write_text(grading_readme(repo))
        (STAGING / repo / "modeling.py").write_text(GRADING_MODELING)
        n = len(table_rows(STAGING / repo))
        print(f"{repo}: README ({n} checkpoint rows) + modeling.py")
    (STAGING / SEG_REPO / "README.md").write_text(seg_readme())
    (STAGING / SEG_REPO / "modeling.py").write_text(SEG_MODELING)
    print(f"{SEG_REPO}: README + modeling.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
