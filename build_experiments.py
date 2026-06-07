"""
Tiny ImageNet Term Project — Experiment Generator
==================================================
Generates 5 ablation notebooks from DL_Baseline.ipynb by surgically replacing
the 3 [EDITABLE] cells (c07 Data Aug, c10 Model, c13 Training Setup) with
progressively-stacked configurations.

Output (in working dir):
  experiments/exp1_baseline.ipynb   — pure baseline (untouched)
  experiments/exp2_training.ipynb   — exp1 + new c13 (Plan C1)
  experiments/exp3_aug.ipynb        — exp2 + new c07 (Plan A1+A3)
  experiments/exp4_model.ipynb      — exp3 + new c10 (Plan B2+B3, no CutMix)
  experiments/exp5_full.ipynb       — exp4 + CutMix forward-patch (Plan A2)

Locked constants (EPOCHS=25, BATCH_SIZE=128, SEED=42, IMG_SIZE=64, NUM_CLASSES=200)
are never touched — they live in c02 which is not [EDITABLE].

This script is meant to be run once locally; the produced .ipynb files are
uploaded to Colab and run there (T4 GPU + Drive-mounted dataset required).
"""
from __future__ import annotations

import copy
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "DL_Baseline.ipynb"
OUT_DIR = ROOT / "experiments"
OUT_DIR.mkdir(exist_ok=True)


# ------------------------------------------------------------------
# c07 — Data Augmentation [EDITABLE A]
# Plan A1 (Resolution-Preserving Geometric) + A3 (TrivialAugmentWide)
# val_tf untouched per rule.
# ------------------------------------------------------------------
C07_NEW = '''# [EDITABLE] Data augmentation — Plan A1 + A3
# A1 (Resolution-Preserving Geometric Aug): RandomCrop pad=8 reflect + HFlip(p=0.5)
# A3 (TrivialAugmentWide, Müller & Hutter NeurIPS 2021): tuning-free strong aug,
#     14-op pool with uniform magnitude. Operates on uint8 Tensor so place BEFORE
#     ConvertImageDtype(float32). val_tf is left untouched (Normalize-only) per rule.
MEAN = [0.4802, 0.4481, 0.3975]
STD  = [0.2770, 0.2691, 0.2821]

train_tf = transforms.Compose([
    transforms.RandomCrop(64, padding=8, padding_mode='reflect'),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.TrivialAugmentWide(),
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(MEAN, STD),
])
val_tf = transforms.Compose([
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(MEAN, STD),
])
'''


# ------------------------------------------------------------------
# c10 — Model Definition [EDITABLE B]
# Variant M_SE: Baseline stem (preserved) + SE + Identity-Init + Stochastic Depth,
#               *without* CutMix forward-patch.
# Variant M_FULL: All of M_SE + CutMix forward-patch with dominant-label hack.
# ------------------------------------------------------------------
_C10_COMMON_PREAMBLE = '''# [EDITABLE] Model — ResNet family only, no pretrained weights.
# Baseline stem (3x3 s=1 + Identity maxpool) is PRESERVED.
# Added (B2): Squeeze-and-Excitation per BasicBlock, reduction=8.
# Added (B3): Identity-Init (γ=0 on bn2) + linear-decay Stochastic Depth (p_max=0.10).
{cutmix_blurb}

class SEModule(nn.Module):
    """Squeeze-and-Excitation channel-wise feature gating (Hu et al. 2018)."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
    def forward(self, x):
        # NOTE: use F.relu(..., inplace=False). inplace=True here is safe in isolation
        # (operates on fresh fc1 output), but staying non-inplace is consistent with the
        # global fix below and avoids any AMP/autograd version-counter issues.
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(self.pool(x)))))
        return x * w


def _patch_block(block, drop_p, reduction=8):
    """Inject SE before residual add + identity-init (γ=0) + stochastic depth.

    IMPORTANT: This patched forward uses ``F.relu`` (non-inplace) instead of
    ``block.relu`` (which is ``nn.ReLU(inplace=True)`` from torchvision).
    Reason: the stochastic-depth shortcut ``return F.relu(identity)`` is applied
    to ``identity = x`` (the previous block's output) when downsample is None.
    An inplace ReLU here would mutate a tensor that autograd needs for the
    previous block's backward → "version 2, expected version 1" RuntimeError
    under AMP. See README/runbook for full diagnosis.
    """
    ch = block.bn2.num_features
    block.se = SEModule(ch, reduction=reduction)
    block.drop_p = drop_p
    nn.init.zeros_(block.bn2.weight)  # B3 identity-init: block ≡ identity at t=0
    def new_forward(x):
        identity = x if block.downsample is None else block.downsample(x)
        out = F.relu(block.bn1(block.conv1(x)))
        out = block.se(block.bn2(block.conv2(out)))               # SE pre-add
        # Stochastic depth: drop residual branch with probability drop_p in training
        if block.training and block.drop_p > 0 and torch.rand((), device=x.device) < block.drop_p:
            return F.relu(identity)
        return F.relu(out + identity)
    block.forward = new_forward
'''


_C10_SE_ONLY = _C10_COMMON_PREAMBLE.format(cutmix_blurb='# (CutMix forward-patch is NOT applied in this variant.)') + '''

def build_model(num_classes=NUM_CLASSES):
    # Baseline stem-fixed ResNet-18 (preserve the conv1 3x3 s=1 + maxpool=Identity fix)
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # B2 + B3: patch every BasicBlock with SE + identity-init + stochastic depth
    blocks = [b for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for b in layer]
    L = len(blocks)  # 8 for ResNet-18
    for i, blk in enumerate(blocks):
        _patch_block(blk, drop_p=(i / max(L - 1, 1)) * 0.10, reduction=8)

    # Compatibility sweep: disable inplace on any remaining nn.ReLU instances.
    # torchvision's BasicBlock ships with nn.ReLU(inplace=True); even though our
    # patched forward uses F.relu (non-inplace) directly, the module-level ReLU
    # may still be referenced in edge cases. Setting inplace=False guarantees no
    # AMP/autograd version-counter conflicts under any code path.
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    return model
'''


_C10_FULL = _C10_COMMON_PREAMBLE.format(
    cutmix_blurb='# Added (A2): CutMix via forward-patch (dynamic method patching). The training\n'
                 '#             loop (c15/c16) is non-editable, so CutMix is injected at the model\'s\n'
                 '#             forward entry. λ≥0.7 "Dominant-Label Hack" keeps y_a as the canonical\n'
                 '#             target so the existing `criterion(logits, y)` interface holds; residual\n'
                 '#             label noise is absorbed by Label Smoothing(0.1) in c13.\n'
                 '#             Epoch is inferred from a self-registered step counter buffer\n'
                 '#             (steps_per_epoch = 100_000 // 128 = 781, drop_last=True).'
) + '''

def build_model(num_classes=NUM_CLASSES):
    # Baseline stem-fixed ResNet-18 (preserve the conv1 3x3 s=1 + maxpool=Identity fix)
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # B2 + B3: patch every BasicBlock with SE + identity-init + stochastic depth
    blocks = [b for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for b in layer]
    L = len(blocks)  # 8 for ResNet-18
    for i, blk in enumerate(blocks):
        _patch_block(blk, drop_p=(i / max(L - 1, 1)) * 0.10, reduction=8)

    # Compatibility sweep: disable inplace on any remaining nn.ReLU instances.
    # torchvision's BasicBlock ships with nn.ReLU(inplace=True); even though our
    # patched forward uses F.relu (non-inplace) directly, the module-level ReLU
    # may still be referenced in edge cases. Setting inplace=False guarantees no
    # AMP/autograd version-counter conflicts under any code path.
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    # A2: CutMix via forward-patch with Dominant-Label Hack (λ≥0.7).
    # Schedule (epoch-aware, inferred from self._train_step // 781):
    #   epoch 0..2  : p_cutmix = 0.0  (warmup, clean signal)
    #   epoch 3..19 : p_cutmix = 0.5  (heavy regularization)
    #   epoch 20..24: p_cutmix = 0.0  (clean tail, manifold convergence)
    model.register_buffer('_train_step', torch.zeros(1, dtype=torch.long))
    _resnet_forward = model.forward  # capture original bound method

    STEPS_PER_EPOCH = 781   # 100_000 // 128 (drop_last=True)
    CUTMIX_ALPHA   = 1.0
    CUTMIX_P_MAX   = 0.5

    def patched_forward(x):
        # Safety net: skip ALL CutMix logic when not training OR when grad is disabled
        # (this covers c11's no_grad sanity check and c19/c20's eval-mode visualization).
        if model.training and torch.is_grad_enabled():
            epoch = int(model._train_step.item()) // STEPS_PER_EPOCH
            p_cm  = CUTMIX_P_MAX if 3 <= epoch < 20 else 0.0
            if p_cm > 0 and torch.rand(()).item() < p_cm:
                # Sample λ from Beta(1.0, 1.0) = Uniform(0,1)
                lam = float(torch.distributions.Beta(CUTMIX_ALPHA, CUTMIX_ALPHA).sample())
                # Dominant-Label Hack: force λ ≥ 0.7 so y_a remains the majority label
                if lam < 0.7:
                    lam = 1.0 - lam
                B, _, H, W = x.shape
                cw  = int(W * (1.0 - lam) ** 0.5)
                chh = int(H * (1.0 - lam) ** 0.5)
                cx = int(torch.randint(W, (1,)).item())
                cy = int(torch.randint(H, (1,)).item())
                x1 = max(0, cx - cw // 2);  x2 = min(W, cx + cw // 2)
                y1 = max(0, cy - chh // 2); y2 = min(H, cy + chh // 2)
                if x2 > x1 and y2 > y1:
                    perm = torch.randperm(B, device=x.device)
                    x = x.clone()
                    x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
            model._train_step += 1
        return _resnet_forward(x)

    model.forward = patched_forward
    return model
'''


# ------------------------------------------------------------------
# c13 — Training Setup [EDITABLE C]
# Plan C1: SGD-M(nesterov) + LinearLR warmup(3 ep) + Cosine + Label Smoothing(0.1)
# ------------------------------------------------------------------
C13_NEW = '''# [EDITABLE] Optimizer, scheduler, loss — Plan C1 (Robust Classic)
# Loss: CE + Label Smoothing(0.1) — calibration + absorbs CutMix residual label noise.
# Optimizer: SGD lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True.
# Scheduler: SequentialLR(
#     [LinearLR(0.01→0.1 over 3 epochs), CosineAnnealingLR(0.1→0 over 22 epochs)],
#     milestones=[3])
# - Warmup protects BN running-stat instability while LR is high.
# - Cosine decay is monotone, fits a 25-epoch budget far better than StepLR.
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                      weight_decay=5e-4, nesterov=True)

warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=3)
cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - 3, eta_min=0.0)
scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[3])
'''


# ------------------------------------------------------------------
# v3 payloads — exp6 / exp7 / exp8
# ------------------------------------------------------------------

# exp6: ResNet-34 backbone (capacity bet). Same stem fix as baseline.
_C10_RESNET34 = '''# [EDITABLE] Model — exp6: ResNet-34 capacity bet
# Baseline stem fix preserved (3x3 s=1 + maxpool=Identity).
# Backbone swap only: ResNet-18 (11M) -> ResNet-34 (21M).
# Hypothesis: ResNet-18 may be capacity-bound for 200 classes; ResNet-34 is the
# boundary case before the rejected ResNet-50/101 zone (plan §8).
# Wall-time: ~4 min/epoch on T4 (was ~2.5 min for R18). 25 epoch ~= 100 min.
def build_model(num_classes=NUM_CLASSES):
    model = models.resnet34(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # AMP/autograd safety: keep all ReLU non-inplace
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    return model
'''


# exp8: Baseline ResNet-18 + stem fix + CutMix forward-patch ONLY (no SE, no B3).
# Tests whether exp5's loss came from CutMix itself or from B3.
_C10_CUTMIX_ONLY = '''# [EDITABLE] Model — exp8: Baseline ResNet-18 + CutMix forward-patch ONLY
# Tests whether the -3.35pp loss in exp5 came from CutMix itself or from B3
# (Identity-Init + Stochastic Depth). By isolating CutMix without B3:
#   - If result is close to exp3 (~65%): CutMix is neutral, B3 was the culprit
#   - If result is lower than exp3: CutMix also hurts in 25-epoch budget
#
# CutMix is injected via model.forward patching (training-loop interface preserved
# via Dominant-Label Hack lambda>=0.7 + label smoothing in c13).

def build_model(num_classes=NUM_CLASSES):
    # Baseline stem-fixed ResNet-18
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # AMP/autograd safety
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    # CutMix via forward-patch with Dominant-Label Hack (lambda>=0.7).
    # Schedule: epoch 0..2 OFF, epoch 3..19 p=0.5, epoch 20..24 OFF.
    model.register_buffer('_train_step', torch.zeros(1, dtype=torch.long))
    _resnet_forward = model.forward

    STEPS_PER_EPOCH = 781   # 100_000 // 128 (drop_last=True)
    CUTMIX_ALPHA   = 1.0
    CUTMIX_P_MAX   = 0.5

    def patched_forward(x):
        # Skip CutMix during eval/no_grad (c11 sanity + c19/c20 visualization)
        if model.training and torch.is_grad_enabled():
            epoch = int(model._train_step.item()) // STEPS_PER_EPOCH
            p_cm  = CUTMIX_P_MAX if 3 <= epoch < 20 else 0.0
            if p_cm > 0 and torch.rand(()).item() < p_cm:
                lam = float(torch.distributions.Beta(CUTMIX_ALPHA, CUTMIX_ALPHA).sample())
                if lam < 0.7:
                    lam = 1.0 - lam
                B, _, H, W = x.shape
                cw  = int(W * (1.0 - lam) ** 0.5)
                chh = int(H * (1.0 - lam) ** 0.5)
                cx = int(torch.randint(W, (1,)).item())
                cy = int(torch.randint(H, (1,)).item())
                x1 = max(0, cx - cw // 2);  x2 = min(W, cx + cw // 2)
                y1 = max(0, cy - chh // 2); y2 = min(H, cy + chh // 2)
                if x2 > x1 and y2 > y1:
                    perm = torch.randperm(B, device=x.device)
                    x = x.clone()
                    x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
            model._train_step += 1
        return _resnet_forward(x)

    model.forward = patched_forward
    return model
'''


# exp9 c07: exp3 augmentation (A1 + A3) + RandomErasing mild occlusion
C07_PLUS_RE = '''# [EDITABLE] Data augmentation — exp9: A1 + A3 + RandomErasing
# Same as exp3's c07 but with RandomErasing(p=0.25) added AFTER Normalize.
# Rationale: exp3 settled at Train=70.6%/Val=65.8% (gap 4.8pp, healthy). With
# ResNet-34 capacity (exp6 Train=72%, Val=67.1%, still NOT overfit), there is
# room for mild additional regularization. RandomErasing erases a contiguous
# patch with mean-value (= 0 in normalized space) -> spatial occlusion robustness.
MEAN = [0.4802, 0.4481, 0.3975]
STD  = [0.2770, 0.2691, 0.2821]

train_tf = transforms.Compose([
    transforms.RandomCrop(64, padding=8, padding_mode='reflect'),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.TrivialAugmentWide(),
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), value=0),
])
val_tf = transforms.Compose([
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(MEAN, STD),
])
'''


# exp9 c10: SE-ResNet-34 (capacity bet + channel attention, NO B3)
# Combines exp6's ResNet-34 backbone with exp4's SE pattern, but excludes the
# Identity-Init / Stochastic Depth (B3) that caused exp4/5 underfit.
_C10_SE_RESNET34 = '''# [EDITABLE] Model — exp9: SE-ResNet-34 (capacity + attention, NO B3)
# Backbone: ResNet-34 (21M, validated by exp6 = 67.11%) with same stem fix.
# Adds: Squeeze-and-Excitation per BasicBlock (r=8, ~0.5M extra params).
# Excludes: Identity-Init gamma=0 and Stochastic Depth (B3) — proven under-fit
# culprits in exp4/exp5 (val Train=58.56% vs healthy exp3 Train=70.61%).

class SEModule(nn.Module):
    """Squeeze-and-Excitation channel-wise feature gating (Hu et al. 2018)."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
    def forward(self, x):
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(self.pool(x)))))
        return x * w


def _patch_block_se_only(block, reduction=8):
    """Inject SE before residual add. NO Identity-Init, NO Stochastic Depth."""
    ch = block.bn2.num_features
    block.se = SEModule(ch, reduction=reduction)
    def new_forward(x):
        identity = x if block.downsample is None else block.downsample(x)
        out = F.relu(block.bn1(block.conv1(x)))
        out = block.se(block.bn2(block.conv2(out)))   # SE pre-add
        return F.relu(out + identity)
    block.forward = new_forward


def build_model(num_classes=NUM_CLASSES):
    # ResNet-34 with the same stem fix as baseline ResNet-18 (3x3 s=1, no maxpool)
    model = models.resnet34(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # SE on every BasicBlock (16 total for ResNet-34: 3+4+6+3)
    blocks = [b for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for b in layer]
    for blk in blocks:
        _patch_block_se_only(blk, reduction=8)

    # AMP/autograd safety: keep all ReLU non-inplace
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    return model
'''


# exp10 c10: Pure ResNet-50 (big capacity bet, revisits plan section 8 reject zone)
_C10_RESNET50 = '''# [EDITABLE] Model — exp10: ResNet-50 capacity bet
# Same stem fix as baseline + ResNet-50 backbone (25M params, ~3x ResNet-18).
# Tests plan section 8's "ResNet-50 -> 25ep underfit" rejection empirically.
# Hypothesis: if ResNet-34 (exp6) was NOT underfit at 25 epochs, ResNet-50's
# Bottleneck-block efficiency may still converge. Wall-time risk is the main
# concern (~6 min/epoch on T4, total ~160 min).
def build_model(num_classes=NUM_CLASSES):
    model = models.resnet50(weights=None, num_classes=num_classes)
    # Same stem fix: 3x3 stride 1, no maxpool (preserve 64x64 spatial budget)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # AMP/autograd safety
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    return model
'''


# exp7 c13: AdamW + same warmup+cosine + LS, replacing SGD-Nesterov.
C13_ADAMW = '''# [EDITABLE] Optimizer, scheduler, loss — exp7: AdamW family swap
# Tests whether AdamW (decoupled weight decay, Loshchilov & Hutter 2019) can
# outperform SGD-Nesterov in the 25-epoch budget. Same SequentialLR
# (LinearLR warmup 3ep + CosineAnnealingLR 22ep) structure as exp3, only the
# optimizer family changes.
#
# - lr=1e-3: AdamW conventional peak for vision from-scratch
# - weight_decay=0.05: heavier than SGD's 5e-4 because decoupled
# - betas=(0.9, 0.999): standard
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05,
                        betas=(0.9, 0.999))

warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=3)
cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - 3, eta_min=0.0)
scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[3])

print(f'Optimizer: AdamW(lr={optimizer.param_groups[0]["lr"]:.5f}, wd=0.05)')
print(f'Scheduler: LinearLR(0.1->1.0, 3ep) + CosineAnnealingLR(T_max=22)')
'''


# ------------------------------------------------------------------
# Backup cell template — auto-injected at the end of each notebook.
# Prevents the "disconnect overwrites best_model.pt" disaster we hit in v2.
# ------------------------------------------------------------------
def make_backup_cell(exp_name: str) -> str:
    return f'''# ============================================================
# AUTO-BACKUP + LOCAL DOWNLOAD (auto-injected by build_experiments.py)
# Prevents next experiment from overwriting this best_model.pt:
#   - Drive: archive/best_model_{exp_name}.pt (permanent)
#   - Local: ~/Downloads/best_model_{exp_name}.pt (browser auto-download)
# ============================================================
import shutil, os, torch
from google.colab import files

EXP_NAME = "{exp_name}"
SRC = "/content/drive/MyDrive/dl_project/best_model.pt"

ckpt = torch.load(SRC, map_location="cpu", weights_only=False)
val_acc_pct = ckpt["val_acc"] * 100
epoch = ckpt["epoch"]
print(f"Best checkpoint: epoch={{epoch}}, val_acc={{val_acc_pct:.2f}}%")

# Drive permanent backup
ARCHIVE = "/content/drive/MyDrive/dl_project/archive"
os.makedirs(ARCHIVE, exist_ok=True)
DST_DRIVE = f"{{ARCHIVE}}/best_model_{{EXP_NAME}}.pt"
shutil.copy(SRC, DST_DRIVE)
print(f"OK Drive backup: {{DST_DRIVE}}")

# Local browser download
LOCAL_TMP = f"/content/best_model_{{EXP_NAME}}.pt"
shutil.copy(SRC, LOCAL_TMP)
files.download(LOCAL_TMP)
print(f"OK Browser download started -> ~/Downloads/best_model_{{EXP_NAME}}.pt")
print(f"   Move it to Mac results/best_model.pt (or rename to keep all variants).")
'''


# ------------------------------------------------------------------
# Experiment configurations
# ------------------------------------------------------------------
EXPERIMENTS = [
    dict(
        name="exp1_baseline",
        title="Experiment 1 — Pure Baseline (no edits)",
        c07=None, c10=None, c13=None,  # untouched
    ),
    dict(
        name="exp2_training",
        title="Experiment 2 — Baseline + C1 Training Setup",
        c07=None, c10=None, c13=C13_NEW,
    ),
    dict(
        name="exp3_aug",
        title="Experiment 3 — exp2 + A1+A3 Augmentation",
        c07=C07_NEW, c10=None, c13=C13_NEW,
    ),
    dict(
        name="exp4_model",
        title="Experiment 4 — exp3 + B2+B3 Model (SE + Identity-Init + Stoch.Depth)",
        c07=C07_NEW, c10=_C10_SE_ONLY, c13=C13_NEW,
    ),
    dict(
        name="exp5_full",
        title="Experiment 5 — Best Recipe (exp4 + A2 CutMix forward-patch)",
        c07=C07_NEW, c10=_C10_FULL, c13=C13_NEW,
    ),
    # v3 experiments — plan §10
    dict(
        name="exp6_resnet34",
        title="Experiment 6 — exp3 recipe with ResNet-34 backbone (capacity bet)",
        c07=C07_NEW, c10=_C10_RESNET34, c13=C13_NEW,
    ),
    dict(
        name="exp7_adamw",
        title="Experiment 7 — exp3 recipe with AdamW optimizer (family swap)",
        c07=C07_NEW, c10=None, c13=C13_ADAMW,
    ),
    dict(
        name="exp8_cutmix_only",
        title="Experiment 8 — exp3 + CutMix only, no B3 (narrative completion)",
        c07=C07_NEW, c10=_C10_CUTMIX_ONLY, c13=C13_NEW,
    ),
    # v4 experiments — plan §11 (70%+ target)
    dict(
        name="exp9_se_resnet34_re",
        title="Experiment 9 — SE-ResNet-34 + RandomErasing (aggressive stack, 70% target)",
        c07=C07_PLUS_RE, c10=_C10_SE_RESNET34, c13=C13_NEW,
    ),
    dict(
        name="exp10_resnet50",
        title="Experiment 10 — ResNet-50 + exp3 recipe (big capacity bet, revisit plan §8)",
        c07=C07_NEW, c10=_C10_RESNET50, c13=C13_NEW,
    ),
]


def cell_id(cell) -> str:
    return cell.get("id", "")


def replace_editable_cells(nb, *, c07=None, c10=None, c13=None):
    """Replace c07/c10/c13 source if a replacement is provided; clear their outputs."""
    replacements = {"c07": c07, "c10": c10, "c13": c13}
    for cell in nb.cells:
        cid = cell_id(cell)
        if cid in replacements and replacements[cid] is not None:
            cell["source"] = replacements[cid]
            if cell.cell_type == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
    return nb


def stamp_title(nb, title: str):
    """Prepend an experiment banner to the first markdown cell so the runner knows
    which experiment they're about to execute. Non-destructive."""
    banner = f"> **🧪 {title}** — generated by `build_experiments.py`\n\n"
    if nb.cells and nb.cells[0].cell_type == "markdown":
        if not nb.cells[0]["source"].startswith("> **🧪"):
            nb.cells[0]["source"] = banner + nb.cells[0]["source"]


def append_backup_cell(nb, exp_name: str):
    """Append a new code cell at the end of the notebook that auto-backups the
    best_model.pt and triggers a local download. Idempotent: skips if a cell
    with the same EXP_NAME marker already exists."""
    marker = f'EXP_NAME = "{exp_name}"'
    for c in nb.cells:
        if c.cell_type == "code" and marker in c.get("source", ""):
            return  # already injected
    cell = new_code_cell(source=make_backup_cell(exp_name))
    nb.cells.append(cell)


def main():
    print(f"Reading baseline: {BASELINE}")
    base_nb = nbformat.read(str(BASELINE), as_version=4)
    print(f"Baseline cells: {len(base_nb.cells)}")
    print()

    for exp in EXPERIMENTS:
        nb = copy.deepcopy(base_nb)
        replace_editable_cells(nb, c07=exp["c07"], c10=exp["c10"], c13=exp["c13"])
        stamp_title(nb, exp["title"])
        append_backup_cell(nb, exp["name"])  # auto-backup at end (v3 disaster prevention)

        out = OUT_DIR / f"{exp['name']}.ipynb"
        nbformat.write(nb, str(out))
        # Tally what changed
        changed = [k for k in ("c07", "c10", "c13") if exp[k] is not None]
        print(f"  wrote {out.name:32s}  cells_replaced={changed or '[]'}  +backup_cell")

    print()
    print(f"Done. {len(EXPERIMENTS)} notebooks in {OUT_DIR}")


if __name__ == "__main__":
    main()
