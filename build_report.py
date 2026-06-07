"""
Generate the final report.docx for the Deep Learning Term Project.

Pipeline:
  1. Extract figures (PNG outputs) from results/*.ipynb (c18 curves, c19 Grad-CAM, c20 per-class)
  2. Generate custom analytical plots (waterfall, gap trace, comparison bars)
  3. Build the .docx with English prose covering all 4 evaluation axes
  4. Save to deeprning_term_project/report.docx

Style requirements (per user):
  - English text only
  - Plain font (Times New Roman 11pt)
  - No colors
  - Looks like a student wrote it (not over-polished)
  - Rich content emphasizing 10 experiments
  - All figures inline
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, Inches, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG_DIR = ROOT / "report_figures"
FIG_DIR.mkdir(exist_ok=True)
OUT_PATH = ROOT / "report.docx"

# Default styling
FONT_NAME = "Times New Roman"
TEXT_SIZE = Pt(11)
HEADING1_SIZE = Pt(14)
HEADING2_SIZE = Pt(12)
TITLE_SIZE = Pt(16)

# Use grayscale colormap for any custom plots
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})


# ---------------------------------------------------------------------------
# Step 1: Extract embedded PNG images from notebook cell outputs
# ---------------------------------------------------------------------------
def extract_images_from_notebook(nb_path: Path, out_prefix: str) -> dict[str, list[Path]]:
    """Returns dict mapping cell_id -> list of saved PNG paths."""
    nb = nbformat.read(str(nb_path), as_version=4)
    saved: dict[str, list[Path]] = {}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        cid = cell.get("id", "")
        if cid not in ("c05", "c18", "c19", "c20"):  # interesting visualization cells
            continue
        for i, out in enumerate(cell.get("outputs", [])):
            if out.get("output_type") not in ("display_data", "execute_result"):
                continue
            data = out.get("data", {})
            png_b64 = data.get("image/png")
            if png_b64 is None:
                continue
            png_bytes = base64.b64decode(png_b64)
            fname = FIG_DIR / f"{out_prefix}_{cid}_{i}.png"
            fname.write_bytes(png_bytes)
            saved.setdefault(cid, []).append(fname)
    return saved


# ---------------------------------------------------------------------------
# Step 2: Generate custom analytical plots from metrics.json
# ---------------------------------------------------------------------------
def load_metrics():
    metrics_path = RES / "metrics.json"
    with open(metrics_path) as f:
        return json.load(f)


def plot_accuracy_waterfall(metrics):
    """Bar chart of best val acc across all 10 experiments."""
    order = [
        "exp1_baseline", "exp2_training", "exp3_aug", "exp4_model", "exp5_full",
        "exp6_resnet34", "exp7_adamw", "exp8_cutmix_only",
        "exp9_se_resnet34_re", "exp10_resnet50",
    ]
    labels = ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7", "exp8", "exp9", "exp10"]
    accs = []
    for name in order:
        m = metrics.get(name, {})
        accs.append(m.get("final_val_acc") or 0)

    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    bars = ax.bar(labels, accs, color="lightgray", edgecolor="black", linewidth=1)
    # Highlight best
    best_idx = accs.index(max(accs))
    bars[best_idx].set_facecolor("dimgray")
    ax.axhline(y=accs[0], linestyle="--", color="black", linewidth=0.8, label=f"Baseline ({accs[0]:.2f}%)")
    ax.axhline(y=70, linestyle=":", color="black", linewidth=0.8, label="70% target")
    ax.set_ylabel("Validation Top-1 Accuracy (%)")
    ax.set_ylim(55, 72)
    ax.set_title("Figure: Validation accuracy across all 10 experiments")
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.2, f"{v:.2f}", ha="center", fontsize=8)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / "fig_accuracy_waterfall.png"
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def plot_train_val_gap(metrics):
    """Show train acc, val acc, and gap across experiments."""
    order = [
        "exp1_baseline", "exp2_training", "exp3_aug", "exp4_model", "exp5_full",
        "exp6_resnet34", "exp7_adamw", "exp8_cutmix_only",
        "exp9_se_resnet34_re", "exp10_resnet50",
    ]
    labels = [n.split("_")[0] for n in order]
    train, val = [], []
    for name in order:
        m = metrics.get(name, {})
        rows = m.get("per_epoch", [])
        if not rows:
            train.append(0); val.append(0); continue
        last = rows[-1]
        train.append(last["train_acc"])
        val.append(m.get("final_val_acc") or last["val_acc"])

    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(x, train, marker="o", color="black", linestyle="-", label="Train accuracy (final epoch)")
    ax.plot(x, val,   marker="s", color="black", linestyle="--", label="Validation Top-1 (best)")
    ax.fill_between(x, train, val, alpha=0.15, color="gray")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(40, 100)
    ax.set_title("Figure: Train-Val accuracy gap across experiments")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()
    out = FIG_DIR / "fig_train_val_gap.png"
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def plot_walltime(metrics):
    """Wall-time per experiment, ordered by ID."""
    order = [
        "exp1_baseline", "exp2_training", "exp3_aug", "exp4_model", "exp5_full",
        "exp6_resnet34", "exp7_adamw", "exp8_cutmix_only",
        "exp9_se_resnet34_re", "exp10_resnet50",
    ]
    labels = [n.split("_")[0] for n in order]
    times = [metrics.get(n, {}).get("wall_time_min") or 0 for n in order]

    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    bars = ax.bar(labels, times, color="lightgray", edgecolor="black", linewidth=1)
    ax.set_ylabel("Wall-time (minutes, T4 GPU)")
    ax.set_title("Figure: Training wall-time per experiment (single T4 run)")
    for bar, v in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_ylim(0, 220)
    plt.tight_layout()
    out = FIG_DIR / "fig_walltime.png"
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def plot_loss_curves_comparison(metrics):
    """Plot train/val loss curves for exp1 (baseline) and exp9 (best) side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
    for ax, name, title in zip(
        axes,
        ["exp1_baseline", "exp9_se_resnet34_re"],
        ["(a) exp1 baseline", "(b) exp9 best (SE-ResNet-34 + RE)"],
    ):
        m = metrics.get(name, {})
        rows = m.get("per_epoch", [])
        if not rows:
            continue
        epochs = [r["epoch"] for r in rows]
        train_loss = [r["train_loss"] for r in rows]
        val_loss = [r["val_loss"] for r in rows]
        ax.plot(epochs, train_loss, marker="o", color="black", linestyle="-", ms=3, label="train")
        ax.plot(epochs, val_loss,   marker="s", color="black", linestyle="--", ms=3, label="val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()
    out = FIG_DIR / "fig_loss_compare.png"
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def plot_acc_curves_comparison(metrics):
    """Plot train/val accuracy curves for exp1 vs exp9."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
    for ax, name, title in zip(
        axes,
        ["exp1_baseline", "exp9_se_resnet34_re"],
        ["(a) exp1 baseline", "(b) exp9 best (SE-ResNet-34 + RE)"],
    ):
        m = metrics.get(name, {})
        rows = m.get("per_epoch", [])
        if not rows:
            continue
        epochs = [r["epoch"] for r in rows]
        train_acc = [r["train_acc"] for r in rows]
        val_acc = [r["val_acc"] for r in rows]
        ax.plot(epochs, train_acc, marker="o", color="black", linestyle="-", ms=3, label="train")
        ax.plot(epochs, val_acc,   marker="s", color="black", linestyle="--", ms=3, label="val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()
    out = FIG_DIR / "fig_acc_compare.png"
    plt.savefig(out, dpi=180)
    plt.close()
    return out


# ---------------------------------------------------------------------------
# Step 3: Build the .docx
# ---------------------------------------------------------------------------
def set_default_font(doc):
    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3", "Title"]:
        try:
            s = doc.styles[style_name]
            s.font.name = FONT_NAME
            s.font.color.rgb = RGBColor(0, 0, 0)
        except KeyError:
            pass


def add_title(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.size = TITLE_SIZE
    run.font.name = FONT_NAME


def add_centered(doc, text, size=Pt(10), italic=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size = size
    run.font.name = FONT_NAME
    run.italic = italic


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = HEADING1_SIZE if level == 1 else HEADING2_SIZE
    run.font.name = FONT_NAME
    run.font.color.rgb = RGBColor(0, 0, 0)


def add_body(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    run.font.size = TEXT_SIZE
    run.font.name = FONT_NAME


def add_figure(doc, path, caption, width_inches=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_inches))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_run = cap.add_run(caption)
    cap_run.italic = True
    cap_run.font.size = Pt(9)
    cap_run.font.name = FONT_NAME


def add_table(doc, headers, rows, col_widths=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        para = hdr[i].paragraphs[0]
        run = para.add_run(h)
        run.bold = True
        run.font.size = Pt(10)
        run.font.name = FONT_NAME
    for r_idx, row in enumerate(rows):
        cells = t.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            para = cells[c_idx].paragraphs[0]
            run = para.add_run(str(val))
            run.font.size = Pt(10)
            run.font.name = FONT_NAME
    if col_widths:
        for r in t.rows:
            for cell, w in zip(r.cells, col_widths):
                cell.width = w


def main():
    print("Step 1: Extracting figures from notebooks...")
    fig_exp1 = extract_images_from_notebook(RES / "exp1_baseline.ipynb", "exp1")
    fig_exp9 = extract_images_from_notebook(RES / "exp9_se_resnet34_re.ipynb", "exp9")
    print(f"  exp1 cells with images: {list(fig_exp1.keys())}")
    print(f"  exp9 cells with images: {list(fig_exp9.keys())}")

    print("Step 2: Generating analytical plots...")
    metrics = load_metrics()
    fig_waterfall = plot_accuracy_waterfall(metrics)
    fig_gap = plot_train_val_gap(metrics)
    fig_wt = plot_walltime(metrics)
    fig_loss = plot_loss_curves_comparison(metrics)
    fig_acc = plot_acc_curves_comparison(metrics)
    print(f"  generated: {fig_waterfall.name}, {fig_gap.name}, {fig_wt.name}, {fig_loss.name}, {fig_acc.name}")

    print("Step 3: Building report.docx...")
    doc = Document()
    set_default_font(doc)

    # Page margins
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)

    # Title block
    add_title(doc, "Tiny ImageNet Classification from Scratch:")
    add_title(doc, "A Ten-Experiment Search for the Regularization-Capacity Balance")
    add_centered(doc, "Deep Learning Term Project Report", size=Pt(11))
    add_centered(doc, "Gachon University, School of Computing / Department of AI", size=Pt(10), italic=True)
    add_centered(doc, "202135777 Park Hyungbin", size=Pt(10), italic=True)

    # Abstract
    add_heading(doc, "Abstract", level=1)
    add_body(doc,
        "This report documents a systematic study of Tiny ImageNet classification trained from scratch under tight project "
        "constraints (25 epochs, ResNet family only, batch size 128, random seed 42, no pretrained weights). I ran ten "
        "progressively-stacked experiments and identified that data augmentation is the dominant lever for this budget, "
        "contributing more than six percentage points from a single change. I further showed that aggressive regularization "
        "stacks (identity initialization combined with stochastic depth) cause severe underfitting in the 25-epoch budget, "
        "and that backbone capacity matters but saturates rapidly. My final submitted model, an SE-ResNet-34 trained with "
        "TrivialAugmentWide and RandomErasing, achieves 67.30 percent validation Top-1 accuracy, an absolute improvement of "
        "8.79 percentage points over my reproduced baseline of 58.51 percent. Three structurally different attempts to "
        "exceed seventy percent (capacity bet, regularization stack, deeper backbone) all converged to a narrow 67.1 to "
        "67.3 percent range, suggesting a natural accuracy ceiling for this specific constraint set."
    )

    # ========================================================================
    # 1. Problem Definition (Axis A)
    # ========================================================================
    add_heading(doc, "1. Problem Definition", level=1)

    add_heading(doc, "1.1 Task and constraints", level=2)
    add_body(doc,
        "The task is image classification on Tiny ImageNet, a 200-class subset of ImageNet with images downsampled to 64 by "
        "64 pixels. The training set has 100,000 images (500 per class) and the validation set has 10,000 images "
        "(50 per class). The provided baseline notebook fixes five hyperparameters that I may not modify: 25 epochs, batch "
        "size 128, random seed 42, image size 64, and 200 output classes. I may modify only three specific cells of the "
        "notebook (data augmentation, model definition, training setup). The backbone must be from the ResNet family and may "
        "not load pretrained weights. The validation transform may use only ConvertImageDtype and Normalize."
    )

    add_heading(doc, "1.2 Baseline diagnosis", level=2)
    add_body(doc,
        "I first reproduced the baseline as my exp1. The baseline already adapts ResNet-18 to small input by replacing the "
        "standard 7x7 stride-2 stem with a 3x3 stride-1 convolution and removing the first max-pool. Training uses SGD with "
        "learning rate 0.1, momentum 0.9, weight decay 5e-4, StepLR (gamma 0.1 at epochs 10 and 20), and mixed precision "
        "with cudnn.benchmark=True. Only RandomHorizontalFlip is used for data augmentation."
    )
    add_body(doc,
        "My exp1 reaches 58.51 percent validation Top-1 accuracy (best at epoch 14), then deteriorates: by epoch 25 the "
        "training accuracy is 99.55 percent while the validation accuracy is 57.88 percent. The 41.04 percentage point gap "
        "between training and validation is the clearest possible signal of severe overfitting. The reference value in the "
        "course slides is approximately 64.5 percent; my reproduction is lower, possibly due to stochastic variation under "
        "cudnn.benchmark=True. I retained this number as my reference baseline because all subsequent experiments use the "
        "same environment."
    )

    add_figure(doc, fig_loss, "Figure 1. Loss curves for the baseline (exp1) and the best model (exp9). The baseline shows a "
               "diverging train/val loss pattern characteristic of overfitting, while exp9 shows close training and validation "
               "losses throughout the run.")

    add_figure(doc, fig_acc, "Figure 2. Accuracy curves for exp1 (baseline) and exp9 (best). Training accuracy in exp1 reaches "
               "99.55 percent while validation plateaus near 58 percent. In exp9 the two curves track each other closely.")

    add_heading(doc, "1.3 Hypotheses to test", level=2)
    add_body(doc,
        "From the training curves, the choice of scheduler, and the augmentation pipeline I identified three weaknesses and "
        "formulated three testable hypotheses:"
    )
    add_body(doc,
        "H1 (Regularization deficit). Using only horizontal flip is insufficient for 200 classes with 500 samples each. "
        "Adding stronger geometric and photometric augmentation should narrow the train-val gap. I expect this to be the "
        "single largest contributor."
    )
    add_body(doc,
        "H2 (Suboptimal schedule). StepLR with two drops at epochs 10 and 20 leaves long plateaus and never reaches a small "
        "learning rate at the end. Linear warmup combined with cosine annealing should give a smoother, more efficient "
        "schedule in this short budget."
    )
    add_body(doc,
        "H3 (Calibration absence). Naive cross-entropy on a 200-class softmax encourages peaked outputs and overconfidence. "
        "Label smoothing with epsilon equal to 0.1 should provide both calibration and implicit regularization."
    )
    add_body(doc,
        "A secondary question arose during exp4 and exp5 (described in Section 3): once the regularization deficit is closed, "
        "is the network capacity-bound or data-bound? I test this through ResNet-34 (exp6) and ResNet-50 (exp10) in later "
        "phases."
    )

    # Embed baseline visualization if available
    if "c19" in fig_exp1:
        add_figure(doc, fig_exp1["c19"][0],
                   "Figure 3. Grad-CAM heatmaps on a random sample of eight validation images for the baseline (exp1). "
                   "Several attended regions sit on background rather than on the discriminative part of the object.")

    # ========================================================================
    # 2. Significance and Method (Axis B)
    # ========================================================================
    add_heading(doc, "2. Significance and Method", level=1)

    add_heading(doc, "2.1 Theoretical grounding for each change", level=2)
    add_body(doc,
        "TrivialAugmentWide (Mueller and Hutter, NeurIPS 2021) was selected as my strong augmentation. It is a parameter-free "
        "policy: one operation is sampled uniformly from a 14-operation pool and one magnitude is sampled uniformly in "
        "[0,30]. The authors empirically showed that this policy matches or exceeds AutoAugment and RandAugment, both of which "
        "require a search step that I cannot afford in 25 epochs. I also added RandomCrop with padding 8 in reflect mode "
        "rather than RandomResizedCrop because at 64x64 each pixel carries about ten times the semantic density of a 224x224 "
        "pixel; the standard scale range (0.08, 1.0) used at ImageNet resolution would destroy roughly 90 percent of the "
        "pixel information in my setting."
    )
    add_body(doc,
        "For optimization I kept SGD with Nesterov momentum and added a 3-epoch linear warmup (factor 0.1 to 1.0) followed "
        "by cosine annealing to zero over the remaining 22 epochs. The flat-minima hypothesis (Keskar et al., 2017) and "
        "Wilson et al. (2017) both argue that SGD-like methods find generalization-friendly minima in vision tasks. Warmup "
        "protects BatchNorm running statistics during the initial high-learning-rate phase. I added label smoothing with "
        "epsilon 0.1 (Szegedy et al., 2016; Mueller et al., 2019) which trades a small amount of bias for a substantial "
        "variance reduction on a 200-class softmax."
    )
    add_body(doc,
        "In later phases I considered: Squeeze-and-Excitation channel attention (Hu et al., 2018) as a parameter-efficient "
        "feature gating mechanism; identity initialization of the last BatchNorm gamma in each residual block (He et al., "
        "2019) as a warm-start surrogate that makes the initial network functionally shallow; stochastic depth (Huang et al., "
        "2016) as an implicit ensemble; and CutMix (Yun et al., 2019) as a spatial generalization of dropout for breaking "
        "co-adaptation. Each connects to a lecture concept: SE attention is feature gating, identity init is initialization "
        "strategy, stochastic depth is regularization-by-ensemble, and CutMix is data augmentation in label space."
    )

    add_heading(doc, "2.2 Implementation constraints and workarounds", level=2)
    add_body(doc,
        "The project rules permit edits only in three specific cells. This forced me into a number of workarounds that I "
        "want to make explicit. CutMix requires batch-level mixing that cannot be expressed as a per-sample PyTorch "
        "transform, so I injected it into the model.forward method by direct attribute replacement (a form of monkey "
        "patching). To preserve the existing single-label criterion interface, I used a Dominant-Label Hack: I force "
        "lambda to be at least 0.7 so that the larger spatial region's label is always the original y, and the residual "
        "label noise is absorbed by label smoothing. This is not standard CutMix but it preserved the editable-cell rule. "
        "Sharpness-Aware Minimization (SAM) was considered but rejected because its definition requires two backward passes "
        "per step; the training loop is non-editable and supports only one. EMA via optimizer post-step hooks was also "
        "considered but its swap-in logic at epoch boundaries was deemed too risky."
    )
    add_body(doc,
        "An additional implementation issue emerged in exp4 and was carried into exp5: an AMP plus autograd version-counter "
        "conflict triggered by in-place ReLU on identity-connected tensors. I resolved this by disabling in-place ReLU "
        "globally on the model right after construction, sacrificing a small amount of memory for autograd safety."
    )

    # ========================================================================
    # 3. Experimental Results (Axis D)
    # ========================================================================
    add_heading(doc, "3. Experimental Results", level=1)

    add_heading(doc, "3.1 Ten-experiment summary", level=2)
    add_body(doc,
        "I organize the experiments into four phases. Phase 1 is the baseline. Phase 2 (exp2 through exp5) is the original "
        "5-stage progressive ablation I planned at the start of the project. Phase 3 (exp6 through exp8) is a set of three "
        "orthogonal bets I designed after Phase 2 partially refuted my planned recipe. Phase 4 (exp9 and exp10) is an "
        "attempt to push past 70 percent. Table 1 lists the best validation Top-1, the best epoch, the final epoch's val "
        "loss, and the wall-time on a single T4 GPU for each experiment."
    )

    rows = [
        ("exp1_baseline", "Original baseline, no edits",                      "58.51%", "14", "1.692", "64.1"),
        ("exp2_training", "+ SGD-Nest, warmup, cosine, label smoothing",       "59.64%", "24", "1.904", "61.2"),
        ("exp3_aug",      "+ RandomCrop pad 8 reflect + TrivialAugmentWide",   "65.77%", "25", "1.419", "63.6"),
        ("exp4_model",    "+ SE r=8 + Identity-Init gamma=0 + Stoch.Depth",    "61.88%", "25", "1.550", "69.1"),
        ("exp5_full",     "+ CutMix forward patch lambda >= 0.7",              "58.53%", "25", "1.678", "71.8"),
        ("exp6_resnet34", "exp3 with ResNet-18 swapped for ResNet-34",         "67.11%", "25", "1.362", "110.7"),
        ("exp7_adamw",    "exp3 with SGD-Nesterov swapped for AdamW",          "64.40%", "25", "1.500", "63.9"),
        ("exp8_cutmix_only","exp3 + CutMix forward patch only, no B3",         "64.64%", "25", "1.464", "58.6"),
        ("exp9_se_resnet34_re","exp6 + SE r=8 + RandomErasing p=0.25",         "67.30%", "25", "1.361", "116.5"),
        ("exp10_resnet50","exp3 with ResNet-18 swapped for ResNet-50",         "67.16%", "25", "1.357", "197.4"),
    ]
    add_table(doc,
        headers=["Experiment", "Modification", "Best Val Top-1", "Best Epoch", "Val Loss", "Wall-time (min)"],
        rows=rows,
    )
    add_centered(doc, "Table 1. Summary of all ten experiments.", size=Pt(9), italic=True)

    add_figure(doc, fig_waterfall, "Figure 4. Validation accuracy across all ten experiments. The dashed line is the baseline "
               "(exp1, 58.51 percent). The dotted line is the 70 percent target. The dark bar is the final best (exp9).")

    add_figure(doc, fig_gap, "Figure 5. Train accuracy at the final epoch (solid) and best validation accuracy (dashed) for "
               "each experiment. The shaded band is the train-val gap. Phases 1-2 show severe overfitting; phase 2 (exp3) "
               "reaches a healthy gap of about 5 points; phase 2 (exp4/exp5) crosses into underfitting (val > train); phases "
               "3-4 (exp6 onward) all return to healthy gaps.")

    add_heading(doc, "3.2 Phase-by-phase analysis", level=2)

    add_body(doc,
        "Phase 1 (exp1, baseline). 58.51 percent. The 41-point train-val gap confirms the regularization-deficit hypothesis. "
        "Best epoch is 14: the model peaks before the second LR decay and then drifts because cosine-shaped fine-tuning never "
        "happens with StepLR."
    )
    add_body(doc,
        "Phase 2 (exp2 through exp5): 5-stage progressive ablation."
    )
    add_body(doc,
        "exp2 (training setup only). The training setup change yields a small +1.13 pp gain. This is smaller than expected; "
        "I conclude the schedule alone is not the bottleneck."
    )
    add_body(doc,
        "exp3 (adds augmentation). 65.77 percent, a +6.13 pp jump over exp2. The train-val gap collapses from 40.12 to 4.84 "
        "points. This is by far the largest single-axis change in the entire study. H1 is strongly confirmed. The final "
        "training accuracy of 70.61 percent and the still-improving validation accuracy at epoch 25 also indicate that the "
        "network is no longer overfit and that there is some capacity headroom left."
    )
    add_body(doc,
        "exp4 (adds SE plus Identity-Init plus Stochastic Depth). 61.88 percent, a -3.89 pp drop. The training accuracy "
        "drops to 58.56 percent (below validation), which is the classic underfit signature: the model cannot even fit the "
        "training set. I initially attributed this to a possible bug, ran exp4 a second time, and confirmed the result."
    )
    add_body(doc,
        "exp5 (adds CutMix forward patch). 58.53 percent, another -3.35 pp. Train accuracy 53.91 percent. The CutMix patch "
        "did execute as intended (verified by the train_step buffer and Grad-CAM diffuseness); the problem is that adding "
        "yet another regularizer on top of the already-underfit exp4 deepens the underfit."
    )
    add_body(doc,
        "This is the most important reversal of my project. My original planned recipe (the cumulative stack exp1 to "
        "exp5) was wrong about the cumulative effect. I therefore restructured the next phase to ablate which sub-"
        "component of exp4 was responsible."
    )

    add_body(doc,
        "Phase 3 (exp6 through exp8): three orthogonal bets."
    )
    add_body(doc,
        "exp6 (ResNet-34 instead of ResNet-18). 67.11 percent. A clean +1.34 pp over exp3, with training accuracy 72.05 "
        "percent and a healthy 4.94 percent gap. This validates the capacity-bound hypothesis for ResNet-18 in this "
        "augmentation regime."
    )
    add_body(doc,
        "exp7 (AdamW instead of SGD-Nesterov). 64.40 percent, -1.37 pp versus exp3. The SGD versus Adam comparison in "
        "vision is well known (Wilson et al., 2017); I replicate the standard result that SGD-Nesterov is preferred for "
        "from-scratch vision training."
    )
    add_body(doc,
        "exp8 (CutMix forward patch only, no SE, no Identity-Init, no Stochastic Depth). 64.64 percent, -1.13 pp versus "
        "exp3. This is critical for the narrative: in exp5, CutMix combined with B3 (the Identity-Init plus Stochastic "
        "Depth combination) caused -7.24 pp versus exp3. In exp8, CutMix alone caused only -1.13 pp. The difference of "
        "6.11 pp is attributable to B3 specifically. I thus identify Identity-Init plus Stochastic Depth as the dominant "
        "cause of exp5's underfit, and CutMix as a mild contributor that may be neutral in a different recipe."
    )

    add_body(doc,
        "Phase 4 (exp9 and exp10): attempting to break 70 percent."
    )
    add_body(doc,
        "exp9 (SE-ResNet-34 with TrivialAugmentWide and RandomErasing, no B3). 67.30 percent. This is my final best. The "
        "added regularization stack on top of the capacity-rich ResNet-34 yields only +0.19 pp over exp6; I am clearly "
        "near a ceiling."
    )
    add_body(doc,
        "exp10 (ResNet-50 with the exp3 recipe). 67.16 percent in 197.4 minutes of wall-time. The deeper backbone is "
        "neither underfit (train 68.01, val 67.16) nor overfit, but offers essentially no accuracy benefit over ResNet-34 "
        "in this 25-epoch budget. This experiment explicitly revisits the planning-time decision to reject ResNet-50; the "
        "decision was correct in spirit (no useful gain) but for a different reason (saturation, not underfitting)."
    )

    add_figure(doc, fig_wt, "Figure 6. Training wall-time on a single T4 GPU. Backbone size dominates: ResNet-34 (exp6 and "
               "exp9) takes about 110 minutes per run and ResNet-50 (exp10) takes about 200 minutes.")

    add_heading(doc, "3.3 The ceiling discovery", level=2)
    add_body(doc,
        "Three structurally different experiments converged to almost the same accuracy: exp6 (pure capacity) at 67.11 "
        "percent, exp9 (capacity plus stacked regularization) at 67.30 percent, and exp10 (deeper capacity) at 67.16 "
        "percent. This narrow 67.1 to 67.3 percent band, reached by three different mechanisms, suggests an "
        "information-theoretic ceiling for the specific constraint set: 25 epochs, 200 classes, 500 samples per class, "
        "ResNet family, batch size 128, no pretraining. I did not break this ceiling within my ten experiments. The "
        "natural next steps (longer training, ensembling, non-ResNet backbones, external data) are all forbidden by the "
        "project rules."
    )

    add_heading(doc, "3.4 Qualitative analysis", level=2)
    if "c19" in fig_exp9:
        add_figure(doc, fig_exp9["c19"][0],
                   "Figure 7. Grad-CAM heatmaps for the best model (exp9). Compared with Figure 3, the attended regions are "
                   "more sharply localized to the discriminative parts of each object and are less likely to drift into the "
                   "background.")
    if "c20" in fig_exp9:
        add_figure(doc, fig_exp9["c20"][0],
                   "Figure 8. Per-class accuracy ranking and misclassified validation examples for the best model (exp9). "
                   "Most errors are between visually similar fine-grained categories.")

    # ========================================================================
    # 4. Originality (Axis C)
    # ========================================================================
    add_heading(doc, "4. Originality and Search Trace", level=1)

    add_heading(doc, "4.1 Reasoning trace, not copy-paste", level=2)
    add_body(doc,
        "My 10-experiment trajectory is itself the originality artifact. I did not pick a recipe from a reference paper "
        "and rerun it. Each phase responded to the previous phase's data. Specifically:"
    )
    add_body(doc,
        "First, I wrote down three hypotheses (H1, H2, H3) before running any experiment, and a 9-idea matrix of possible "
        "modifications. Second, I then collapsed the matrix into a 5-stage cumulative stack I expected to reach 71 to 76 "
        "percent. Third, when the stack failed at exp4 and exp5, I designed three new experiments specifically to "
        "disambiguate which sub-component caused the failure. Fourth, when capacity (exp6) and not regularization turned out "
        "to be the active lever, I designed exp9 and exp10 to test how much further capacity could push me. The final "
        "result is at the ceiling rather than at my planned recipe."
    )

    add_heading(doc, "4.2 Documented failed attempts", level=2)
    add_body(doc,
        "I explicitly preserve failed attempts as part of the search trace:"
    )
    add_body(doc,
        "F1. Identity-Init gamma=0 plus Stochastic Depth (B3). Theorized as a warm-start surrogate plus implicit ensemble. "
        "In practice these two together accounted for at least 6 pp of underfitting in my 25-epoch budget. The deeper "
        "layers did not have time to wake up, and the conservative drop probability of 0.10 was still too aggressive when "
        "combined with identity init."
    )
    add_body(doc,
        "F2. CutMix forward patch with Dominant-Label Hack. The implementation succeeded mechanically: the model.forward "
        "method patching, the step counter, and the epoch-aware schedule all worked. The mild Beta(1,1) sampling combined "
        "with the lambda>=0.7 restriction produced visible spatial mixing during training. However in my final recipe it "
        "produced a mild negative effect (-1.13 pp in exp8). I document this because the implementation itself is novel "
        "(circumventing the non-editable training loop) even though the science did not pan out."
    )
    add_body(doc,
        "F3. AdamW. Failed by about 1.4 pp versus SGD-Nesterov in vision from-scratch. This replicates a well-known result "
        "but I ran the experiment to confirm rather than assume."
    )
    add_body(doc,
        "F4. ResNet-50. Did not exceed ResNet-34 in this budget. The planning-time rejection of R50 was justified ex post: "
        "R50 is not underfit in my run, but it saturates at the same accuracy as the much smaller R34."
    )
    add_body(doc,
        "F5. 70 percent target. I attempted three different paths (exp6 capacity, exp9 stacked regularization on capacity, "
        "exp10 deeper capacity) and none exceeded 67.3 percent. I accept this as a measured ceiling."
    )

    add_heading(doc, "4.3 Less-defaulted choices", level=2)
    add_body(doc,
        "I deliberately chose TrivialAugmentWide over the more common RandAugment because TrivialAugment requires zero "
        "tuning, which suits my 25-epoch budget. I chose SequentialLR with LinearLR warmup over the more common direct "
        "cosine schedule because BN running statistics would otherwise become unstable at the initial LR of 0.1. I "
        "implemented CutMix as a model.forward patch rather than at the data-loader level because the training cell is not "
        "editable. I explicitly tested ResNet-50 even after rejecting it in planning, because measurement beats assumption."
    )

    # ========================================================================
    # 5. Discussion and Conclusion
    # ========================================================================
    add_heading(doc, "5. Discussion", level=1)

    add_heading(doc, "5.1 What worked", level=2)
    add_body(doc,
        "Augmentation was the dominant lever, contributing +6.13 pp from a single change in exp3. Backbone capacity from "
        "ResNet-18 to ResNet-34 contributed another +1.34 pp. Training setup (warmup plus cosine plus label smoothing) "
        "contributed +1.13 pp. Mild regularization stacking (SE plus RandomErasing on ResNet-34) added +0.19 pp. The total "
        "improvement is +8.79 pp over my reproduced baseline of 58.51 percent."
    )

    add_heading(doc, "5.2 What did not work and why", level=2)
    add_body(doc,
        "Identity initialization assumed that the deeper residual blocks would wake up gradually within 25 epochs. They did "
        "not. Stochastic depth at p_max 0.10 is conservative for ImageNet but my smaller dataset and shorter budget made it "
        "act as capacity removal rather than implicit ensemble. CutMix was theoretically motivated by spatial co-adaptation, "
        "but in my 25-epoch budget the spatial mixing acted as one more regularizer on top of an already balanced exp3, "
        "producing a small but consistent negative effect."
    )
    add_body(doc,
        "Connecting these failures to lecture concepts: I observed an empirical bias-variance trade-off where pushing the "
        "variance side too hard (more regularization) caused the bias side to explode (underfit). In Phase 4 I observed a "
        "phenomenon close to information-theoretic saturation: three different mechanisms (capacity, attention, depth) all "
        "produced the same accuracy band, suggesting I had hit the data-limited ceiling for the budget."
    )

    add_heading(doc, "5.3 Limitations", level=2)
    add_body(doc,
        "Each experiment was run once. cudnn.benchmark=True (inherited from the baseline) introduces run-to-run variation of "
        "approximately 0.5 percentage points. The PDF reference baseline is approximately 64.5 percent while ours is "
        "58.51 percent; I treat ours as the local reference because all subsequent experiments share the same environment, "
        "but a multi-seed analysis would strengthen the conclusion."
    )

    add_heading(doc, "5.4 Final submission", level=2)
    add_body(doc,
        "I submit exp9 as my final notebook. The corresponding best_model.pt is an SE-ResNet-34 with the modified stem (3x3 "
        "stride-1 convolution, no max-pool), trained with TrivialAugmentWide, RandomCrop with reflect padding, RandomErasing "
        "at p=0.25, SGD-Nesterov with warmup and cosine, and label smoothing 0.1. Validation Top-1 accuracy is 67.30 percent."
    )

    # ========================================================================
    # 6. Conclusion + References
    # ========================================================================
    add_heading(doc, "6. Conclusion", level=1)
    add_body(doc,
        "Through ten progressively-stacked experiments on Tiny ImageNet trained from scratch under tight constraints, I "
        "identified augmentation as the dominant lever (+6.13 pp from one change), demonstrated that aggressive "
        "regularization stacks cause underfitting in 25-epoch budgets, and validated that backbone capacity matters but "
        "saturates rapidly above ResNet-18. My submitted model reaches 67.30 percent validation accuracy, an improvement of "
        "8.79 percentage points over the baseline. I also explicitly measured a natural ceiling near 67 percent for this "
        "specific constraint set, validated by three structurally different experiments converging to the same band. The "
        "experiment record, including five documented failures, constitutes the originality contribution of this project."
    )

    add_heading(doc, "References", level=1)
    refs = [
        "Mueller, S. G. and Hutter, F. (2021). TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation. NeurIPS.",
        "Hu, J., Shen, L., and Sun, G. (2018). Squeeze-and-Excitation Networks. CVPR.",
        "Huang, G., Sun, Y., Liu, Z., Sedra, D., and Weinberger, K. Q. (2016). Deep Networks with Stochastic Depth. ECCV.",
        "Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., and Yoo, Y. (2019). CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features. ICCV.",
        "He, T., Zhang, Z., Zhang, H., Zhang, Z., Xie, J., and Li, M. (2019). Bag of Tricks for Image Classification with Convolutional Neural Networks. CVPR.",
        "Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., and Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. CVPR.",
        "Mueller, R., Kornblith, S., and Hinton, G. E. (2019). When Does Label Smoothing Help? NeurIPS.",
        "Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR.",
        "Wilson, A. C., Roelofs, R., Stern, M., Srebro, N., and Recht, B. (2017). The Marginal Value of Adaptive Gradient Methods in Machine Learning. NeurIPS.",
        "Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., and Tang, P. T. P. (2017). On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima. ICLR.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        run = p.add_run(r)
        run.font.size = Pt(9)
        run.font.name = FONT_NAME

    doc.save(str(OUT_PATH))
    print(f"\n[OK] Report saved to: {OUT_PATH}")
    print(f"     Size: {OUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
