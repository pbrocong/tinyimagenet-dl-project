# Tiny ImageNet Classification from Scratch

Deep Learning Term Project @ Gachon University (2026 Spring)

A ten-experiment ablation study on Tiny ImageNet (200 classes, 64x64) trained from scratch
within tight constraints (25 epochs, ResNet family only, no pretrained weights, batch size
128, random seed 42).

## Result

**Best validation Top-1 accuracy: 67.30%** (exp9: SE-ResNet-34 with TrivialAugmentWide and
RandomErasing). Baseline reproduction: 58.51%. Improvement: +8.79 percentage points.

| # | Experiment | Modification | Val Top-1 |
|---|---|---|---:|
| 1 | exp1_baseline | Baseline, no edits | 58.51% |
| 2 | exp2_training | + SGD-Nesterov + Warmup + Cosine + Label Smoothing | 59.64% |
| 3 | exp3_aug | + RandomCrop pad8 reflect + TrivialAugmentWide | 65.77% |
| 4 | exp4_model | + SE + Identity-Init gamma=0 + Stochastic Depth | 61.88% |
| 5 | exp5_full | + CutMix forward-patch | 58.53% |
| 6 | exp6_resnet34 | ResNet-18 -> ResNet-34 | 67.11% |
| 7 | exp7_adamw | SGD-Nesterov -> AdamW | 64.40% |
| 8 | exp8_cutmix_only | CutMix without B3 (ablation) | 64.64% |
| 9 | **exp9_se_resnet34_re** | **SE-ResNet-34 + RandomErasing (final best)** | **67.30%** |
| 10 | exp10_resnet50 | ResNet-50 capacity bet | 67.16% |

## Repo structure

```
.
├── DL_Baseline.ipynb              # Provided baseline notebook
├── DL-Term Project.pdf            # Project specification
├── build_experiments.py           # Generator for 10 experiment notebooks
├── build_report.py                # Generator for the final report (docx)
├── verify_checkpoint.py           # Identify which experiment a .pt belongs to
├── audit_constraints.py           # Rule compliance audit (locked constants, etc.)
├── extract_results.py             # Parse cell outputs into metrics.json
├── claude.md                      # Project guide / rules
├── ablation_results.md            # 10-experiment analysis writeup
├── runbook.md                     # Colab execution instructions
├── experiments/                   # Pre-execution notebook templates (10 files)
├── results/                       # Executed notebooks with cell outputs preserved
│   └── metrics.json
├── report_figures/                # Auto-generated figures for the report
├── report.docx                    # Final report source
└── report.pdf                     # Final report (4-axis, 8 figures)
```

Large binaries (model checkpoints `*.pt`, dataset `tiny-imagenet-200/`, submission `*.zip`)
are gitignored. The notebooks in `results/` contain the full training logs as cell outputs.

## Reproducing the experiments

1. Download the Tiny ImageNet dataset zip from the link in `DL-Term Project.pdf`.
2. Upload `experiments/expN_*.ipynb` to Google Colab (T4 GPU).
3. Each notebook runs for 25 epochs (~60-200 minutes depending on backbone).
4. A backup cell at the end of each notebook automatically saves
   `archive/best_model_expN.pt` to Drive and triggers a local browser download.
5. Move the downloaded `.pt` to `results/best_model.pt` and run `python3 verify_checkpoint.py`.

## Key findings

- **Augmentation dominates other levers**: a single change (exp3) contributed +6.13 pp,
  more than any other single intervention.
- **Aggressive regularization stacks cause underfitting in short budgets**: exp4 and exp5
  dropped 3-4 pp each despite using theoretically motivated techniques (Identity-Init,
  Stochastic Depth, CutMix).
- **Capacity headroom exists but saturates quickly**: ResNet-18 -> ResNet-34 (+1.34 pp),
  but ResNet-34 -> ResNet-50 (+0.05 pp).
- **Natural ~67% ceiling identified**: three structurally different paths (capacity bet
  exp6, regularization stack exp9, deeper backbone exp10) all converged to the 67.1-67.3%
  band, suggesting an information-theoretic limit for this budget.

See `report.pdf` for the full 4-axis writeup (Problem Definition, Significance, Originality,
Experimental Proof) and `ablation_results.md` for the analytical details.
