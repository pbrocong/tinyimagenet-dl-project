"""
Verify which experiment a saved checkpoint came from, without running inference.

Strategy (no dataset/GPU required):
  1. Read the `{'model': state_dict, 'epoch': N, 'val_acc': X}` metadata baked
     in by c16 — this directly tells us best_epoch + best_val_acc.
  2. Inspect state_dict keys + presence of `_train_step` buffer to identify the
     architecture variant (plain ResNet-18 vs SE-ResNet-18 vs SE + CutMix-wrap).
  3. Cross-match against the 5 known experiment fingerprints from results/metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "results" / "best_model.pt"

# Known fingerprints — v1-v3 measured, v4 (exp9-10) PREDICTED until executed.
# Architecture key counts (state_dict keys, approximate, all measured):
#   ResNet-18 plain          ~122
#   ResNet-18 + cutmix       ~123 (+_train_step buffer)
#   SE-ResNet-18             ~155 (+32 SE keys, 8 blocks * 4 keys)
#   SE-ResNet-18 + cutmix    ~156
#   ResNet-34 plain          ~218
#   SE-ResNet-34             ~282 (+64 SE keys, 16 blocks * 4 keys)
#   ResNet-50 Bottleneck     ~318 (3 conv per block, 16 blocks)
KNOWN = {
    # v1-v2 measured
    "exp1_baseline":      dict(val_acc=0.5851, best_epoch=14, arch="plain",            n_keys=122),
    "exp2_training":      dict(val_acc=0.5964, best_epoch=24, arch="plain",            n_keys=122),
    "exp3_aug":           dict(val_acc=0.6590, best_epoch=25, arch="plain",            n_keys=122),
    "exp4_model":         dict(val_acc=0.6188, best_epoch=25, arch="SE-resnet",        n_keys=155),
    "exp5_full":          dict(val_acc=0.5853, best_epoch=25, arch="SE-resnet+cutmix", n_keys=155),
    # v3 MEASURED
    "exp6_resnet34":      dict(val_acc=0.6711, best_epoch=25, arch="plain-r34",        n_keys=218),
    "exp7_adamw":         dict(val_acc=0.6440, best_epoch=25, arch="plain",            n_keys=122),
    "exp8_cutmix_only":   dict(val_acc=0.6464, best_epoch=25, arch="plain+cutmix",     n_keys=123),
    # v4 MEASURED
    "exp9_se_resnet34_re":dict(val_acc=0.6730, best_epoch=25, arch="SE-resnet-r34",   n_keys=282),
    "exp10_resnet50":     dict(val_acc=0.6716, best_epoch=25, arch="plain-r50",       n_keys=320),
}


def detect_arch(state_dict) -> str:
    keys = list(state_dict.keys())
    n_keys = len(keys)
    has_se = any(".se.fc1.weight" in k for k in keys)
    has_train_step = any(k.endswith("_train_step") for k in keys)
    # ResNet-50 Bottleneck has a 3rd conv per block (conv3/bn3) — unique fingerprint
    has_bottleneck = any(".bn3.weight" in k and k.startswith("layer") for k in keys)

    if has_bottleneck:
        return "plain-r50"
    if has_se and has_train_step:
        return "SE-resnet+cutmix"
    if has_se:
        # Distinguish SE-R18 vs SE-R34 by key count
        return "SE-resnet-r34" if n_keys >= 250 else "SE-resnet"
    if has_train_step:
        return "plain+cutmix"
    # Plain ResNet: distinguish R18 vs R34 by key count
    if n_keys >= 200:
        return "plain-r34"
    return "plain"


def main():
    if not CKPT.exists():
        print(f"❌ Not found: {CKPT}")
        return

    print(f"Loading: {CKPT}")
    print(f"File size: {CKPT.stat().st_size / 1024 / 1024:.1f} MB\n")

    ckpt = torch.load(str(CKPT), map_location="cpu", weights_only=False)

    print("=== Checkpoint top-level keys ===")
    print(f"  {list(ckpt.keys())}")
    print()

    epoch = ckpt.get("epoch")
    val_acc = ckpt.get("val_acc")
    state_dict = ckpt.get("model", ckpt)

    print("=== Metadata (baked in by c16's torch.save) ===")
    print(f"  best epoch    : {epoch}")
    if val_acc is not None:
        print(f"  best val_acc  : {val_acc * 100:.2f}%")
    print()

    print("=== Architecture fingerprint ===")
    arch = detect_arch(state_dict)
    n_params = sum(v.numel() for v in state_dict.values() if torch.is_tensor(v))
    n_keys = len(state_dict)
    print(f"  state_dict keys : {n_keys}")
    print(f"  total params    : {n_params / 1e6:.2f}M")
    print(f"  arch detected   : {arch}")

    # Show a few SE-related keys if present
    se_keys = [k for k in state_dict if ".se." in k][:6]
    if se_keys:
        print(f"  SE keys (sample): {se_keys}")
    train_step_keys = [k for k in state_dict if "_train_step" in k]
    if train_step_keys:
        print(f"  CutMix buffer   : {train_step_keys}")
    print()

    print("=== Match against known experiments ===")
    matches = []
    for name, fp in KNOWN.items():
        score = 0
        reasons = []
        if val_acc is not None and fp["val_acc"] is not None and abs(val_acc - fp["val_acc"]) < 0.005:
            score += 2
            reasons.append(f"val_acc match ({val_acc*100:.2f}% ≈ {fp['val_acc']*100:.2f}%)")
        if epoch is not None and fp["best_epoch"] is not None and epoch == fp["best_epoch"]:
            score += 1
            reasons.append(f"epoch match ({epoch}={fp['best_epoch']})")
        if arch == fp["arch"]:
            score += 2
            reasons.append(f"arch match ({arch})")
        matches.append((score, name, fp, reasons))

    matches.sort(reverse=True, key=lambda t: t[0])
    for score, name, fp, reasons in matches:
        bullet = "★" if score == max(m[0] for m in matches) else " "
        print(f"  {bullet} {name:20s}  score={score}/5  | expected: {fp}")
        for r in reasons:
            print(f"          ✓ {r}")
    print()

    top = matches[0]
    if top[0] >= 4:
        print(f"✅ VERDICT: 이 체크포인트는 **{top[1]}** 입니다.")
        if top[1] == "exp3_aug":
            print(f"   → 제출용으로 쓰면 됩니다. Val Top-1 = {val_acc*100:.2f}%")
        else:
            print(f"   → 이건 exp3가 아닙니다 — 제출 전 exp3을 재실행해야 합니다.")
    else:
        print("⚠️  명확한 매칭 없음. 수동 확인 필요.")


if __name__ == "__main__":
    main()
