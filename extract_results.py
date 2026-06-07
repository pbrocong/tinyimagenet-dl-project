"""
Extract per-experiment training metrics from notebook cell outputs.
Parses c16's printed log to recover:
  - per-epoch (train_loss, train_acc, val_loss, val_acc, seconds)
  - best_epoch, best_val_acc
  - total wall-time
  - final reported val accuracy

Output: JSON file `results/metrics.json` keyed by experiment name.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"

EXPS = [
    "exp1_baseline", "exp2_training", "exp3_aug", "exp4_model", "exp5_full",
    # v3
    "exp6_resnet34", "exp7_adamw", "exp8_cutmix_only",
    # v4
    "exp9_se_resnet34_re", "exp10_resnet50",
]


def gather_text_outputs(cell) -> str:
    chunks = []
    for o in cell.get("outputs", []):
        ot = o.get("output_type", "")
        if ot == "stream":
            chunks.append(o.get("text", ""))
        elif ot in ("display_data", "execute_result"):
            d = o.get("data", {})
            if "text/plain" in d:
                t = d["text/plain"]
                if isinstance(t, list):
                    t = "".join(t)
                chunks.append(t)
    return "".join(chunks)


def parse_training_log(text: str) -> dict:
    """Parse c16 / resume-cell output. Returns dict with per-epoch metrics + summary."""
    # Per-epoch line:
    # [ 1/25] train_loss=4.474 train_acc= 7.50% | val_loss=4.074 val_acc=12.11% | 162s  <- best
    pat = re.compile(
        r"\[\s*(\d+)/(\d+)\]\s+"
        r"train_loss=([0-9.]+)\s+train_acc=\s*([0-9.]+)%\s*\|\s*"
        r"val_loss=([0-9.]+)\s+val_acc=\s*([0-9.]+)%\s*\|\s*"
        r"(\d+)s"
        r"(\s*<- best)?"
    )
    rows = []
    for m in pat.finditer(text):
        rows.append({
            "epoch": int(m.group(1)),
            "epoch_total": int(m.group(2)),
            "train_loss": float(m.group(3)),
            "train_acc": float(m.group(4)),
            "val_loss": float(m.group(5)),
            "val_acc": float(m.group(6)),
            "sec": int(m.group(7)),
            "is_best": bool(m.group(8)),
        })

    # Dedup: if resume cells exist, the same epoch may appear twice. Keep last.
    by_epoch = {}
    for r in rows:
        by_epoch[r["epoch"]] = r
    rows = [by_epoch[e] for e in sorted(by_epoch)]

    # Best epoch (by val_acc, latest if tied)
    best = max(rows, key=lambda r: r["val_acc"]) if rows else None

    # Wall-time and final reported acc
    m_total = re.search(r"Training finished in ([0-9.]+) min", text)
    total_min = float(m_total.group(1)) if m_total else None

    m_final = re.search(
        r"Final Validation Top-1 Accuracy:\s*([0-9.]+)%\s*\(best epoch (\d+)\)", text
    )
    final_acc = float(m_final.group(1)) if m_final else None
    final_best_epoch = int(m_final.group(2)) if m_final else None

    return {
        "n_epochs_logged": len(rows),
        "per_epoch": rows,
        "best_in_log": best,
        "wall_time_min": total_min,
        "final_val_acc": final_acc,
        "final_best_epoch": final_best_epoch,
    }


def extract_from_notebook(nb_path: Path) -> dict:
    nb = nbformat.read(str(nb_path), as_version=4)
    # Combine ALL code cell outputs (c16 + any resume cell)
    full_log = []
    for c in nb.cells:
        if c.cell_type == "code":
            full_log.append(gather_text_outputs(c))
    blob = "\n".join(full_log)
    return parse_training_log(blob)


def main():
    out = {}
    for name in EXPS:
        path = RES_DIR / f"{name}.ipynb"
        if not path.exists():
            print(f"  MISSING: {name}")
            continue
        m = extract_from_notebook(path)
        out[name] = m
        rows = m["per_epoch"]
        last = rows[-1] if rows else {}
        print(f"\n=== {name} ===")
        print(f"  epochs logged : {m['n_epochs_logged']}")
        if m["best_in_log"]:
            b = m["best_in_log"]
            print(f"  best (log)    : epoch {b['epoch']}  val_acc={b['val_acc']}%  val_loss={b['val_loss']}")
        if m["final_val_acc"] is not None:
            print(f"  final reported: {m['final_val_acc']}% (best epoch {m['final_best_epoch']})")
        if m["wall_time_min"] is not None:
            print(f"  wall-time     : {m['wall_time_min']} min")
        if rows:
            print(f"  last epoch    : E{last['epoch']}  train_acc={last['train_acc']}% val_acc={last['val_acc']}%")

    with open(RES_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved metrics → {RES_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
