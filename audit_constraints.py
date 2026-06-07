"""
Constraint Audit — Tiny ImageNet Term Project
==============================================
Scans all 5 generated experiment notebooks (and the original baseline) for
compliance with the locked rules. Outputs a markdown checklist that can be
pasted into ablation_results.md.

Checks:
  1. Locked constants (EPOCHS=25, BATCH_SIZE=128, SEED=42, IMG_SIZE=64,
     NUM_CLASSES=200) defined exactly once (in c02) and not re-defined.
  2. No pretrained weight loading: no 'pretrained=True', no 'weights=' with
     anything other than 'None'.
  3. val_tf is Normalize-only (ConvertImageDtype + Normalize, no augmentation).
  4. Non-editable cells (c04–c08, c15–c16, c18–c20) are byte-identical to baseline.
  5. ResNet family only — no other backbone imports/calls.
  6. Checkpoint format preserved (torch.save({'model': ..., 'epoch': ..., 'val_acc': ...}, ...)).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import nbformat

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "DL_Baseline.ipynb"
EXP_DIR = ROOT / "experiments"

EDITABLE = {"c07", "c10", "c13"}
NON_EDIT = {"c04", "c05", "c08", "c11", "c15", "c16", "c18", "c19", "c20"}
LOCKED_CONSTANTS = ["EPOCHS", "BATCH_SIZE", "SEED", "IMG_SIZE", "NUM_CLASSES"]
LOCKED_VALUES = {
    "EPOCHS": "25",
    "BATCH_SIZE": "128",
    "SEED": "42",
    "IMG_SIZE": "64",
    "NUM_CLASSES": "200",
}

# Regex helpers
RE_PRETRAINED_TRUE = re.compile(r"pretrained\s*=\s*True")
# Only match `weights=...` in a kwarg context (preceded by `(` or `,`),
# not bare `weights = ...` local-variable assignments (e.g. inside Grad-CAM).
RE_WEIGHTS_NOT_NONE = re.compile(
    r"[(,]\s*weights\s*=\s*(?!None\b)['\"]?[A-Za-z0-9_.]+"
)
RE_OTHER_BACKBONE = re.compile(
    r"\b(models\.(?!resnet)\w+|EfficientNet|ConvNeXt|VisionTransformer|ViT|MobileNet|DenseNet|VGG|RegNet)\b"
)


def get_cell(nb, cid: str):
    for c in nb.cells:
        if c.get("id", "") == cid:
            return c
    return None


def all_code_source(nb, *, include: Iterable[str] | None = None) -> str:
    chunks = []
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        if include is not None and c.get("id", "") not in include:
            continue
        chunks.append(c.source)
    return "\n".join(chunks)


def check_locked_constants(nb, name: str) -> list[str]:
    """Each constant must be defined exactly once in c02 with the canonical value."""
    issues = []
    c02 = get_cell(nb, "c02")
    if c02 is None:
        return [f"[{name}] c02 missing"]
    c02_src = c02.source

    for const, val in LOCKED_VALUES.items():
        m = re.search(rf"^{const}\s*=\s*([^\s#]+)", c02_src, re.M)
        if m is None:
            issues.append(f"[{name}] {const} not defined in c02")
        elif m.group(1) != val:
            issues.append(f"[{name}] {const} = {m.group(1)} (expected {val})")

    # Anywhere else: forbidden re-definition (LHS) — `EPOCHS = ...` outside c02
    other_src = all_code_source(nb, include=None).replace(c02_src, "")
    for const in LOCKED_VALUES:
        for m in re.finditer(rf"^[ \t]*{const}\s*=", other_src, re.M):
            issues.append(f"[{name}] {const} re-defined outside c02 ({m.group(0).strip()})")
    return issues


def check_no_pretrained(nb, name: str) -> list[str]:
    issues = []
    src = all_code_source(nb)
    if RE_PRETRAINED_TRUE.search(src):
        issues.append(f"[{name}] pretrained=True found")
    for m in RE_WEIGHTS_NOT_NONE.finditer(src):
        # Allow `weights=None`
        full = m.group(0)
        if "None" not in full:
            issues.append(f"[{name}] non-None weights= load: {full}")
    return issues


def check_val_tf_clean(nb, name: str) -> list[str]:
    issues = []
    c07 = get_cell(nb, "c07")
    if c07 is None:
        return [f"[{name}] c07 missing"]
    src = c07.source
    m = re.search(r"val_tf\s*=\s*transforms\.Compose\(\[(.*?)\]\)", src, re.S)
    if m is None:
        return [f"[{name}] val_tf assignment not found in c07"]
    body = m.group(1)
    # Allowed ops in val_tf
    allowed = {"ConvertImageDtype", "Normalize"}
    found = set(re.findall(r"transforms\.(\w+)", body))
    forbidden = found - allowed
    if forbidden:
        issues.append(f"[{name}] val_tf has non-Normalize ops: {sorted(forbidden)}")
    return issues


def check_non_editable_unchanged(nb_base, nb_exp, name: str) -> list[str]:
    issues = []
    base_by_id = {c.get("id", ""): c for c in nb_base.cells}
    for cid in NON_EDIT:
        b = base_by_id.get(cid)
        e = get_cell(nb_exp, cid)
        if b is None or e is None:
            issues.append(f"[{name}] missing non-editable cell {cid}")
            continue
        if b.source != e.source:
            issues.append(f"[{name}] non-editable cell {cid} MODIFIED")
    return issues


def check_resnet_only(nb, name: str) -> list[str]:
    issues = []
    src = all_code_source(nb)
    for m in RE_OTHER_BACKBONE.finditer(src):
        token = m.group(0)
        # `models.resnet18` etc is fine; this regex already excludes models.resnet*
        # but catches things like models.efficientnet_b0
        issues.append(f"[{name}] non-ResNet backbone reference: {token}")
    return issues


def check_checkpoint_format(nb, name: str) -> list[str]:
    issues = []
    c16 = get_cell(nb, "c16")
    if c16 is None:
        return [f"[{name}] c16 missing"]
    if "torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_acc': va_acc}, BEST_PATH)" not in c16.source:
        issues.append(f"[{name}] c16 checkpoint save format altered")
    return issues


def audit(name: str, nb_path: Path, nb_base):
    nb = nbformat.read(str(nb_path), as_version=4)
    issues = []
    issues += check_locked_constants(nb, name)
    issues += check_no_pretrained(nb, name)
    issues += check_val_tf_clean(nb, name)
    issues += check_non_editable_unchanged(nb_base, nb, name)
    issues += check_resnet_only(nb, name)
    issues += check_checkpoint_format(nb, name)
    return issues


def main():
    nb_base = nbformat.read(str(BASELINE), as_version=4)

    targets = [
        ("baseline_original", BASELINE),
        ("exp1_baseline",     EXP_DIR / "exp1_baseline.ipynb"),
        ("exp2_training",     EXP_DIR / "exp2_training.ipynb"),
        ("exp3_aug",          EXP_DIR / "exp3_aug.ipynb"),
        ("exp4_model",        EXP_DIR / "exp4_model.ipynb"),
        ("exp5_full",         EXP_DIR / "exp5_full.ipynb"),
    ]

    all_results = {}
    for name, path in targets:
        all_results[name] = audit(name, path, nb_base)

    # Markdown output
    print("```")
    total_issues = 0
    for name, issues in all_results.items():
        status = "✅ PASS" if not issues else f"❌ FAIL ({len(issues)} issue{'s' if len(issues)>1 else ''})"
        print(f"  {name:24s}  {status}")
        for i in issues:
            print(f"      • {i}")
        total_issues += len(issues)
    print(f"\n  TOTAL ISSUES: {total_issues}")
    print("```")
    return 0 if total_issues == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
