# ★ 최종 최고 Validation Top-1 Accuracy — Tiny ImageNet Term Project

```
╔══════════════════════════════════════════════════════════════════╗
║  🏆 BEST VAL TOP-1:  67.30%  (exp9_se_resnet34_re, v4 stack)     ║
║  BASELINE (exp1):    58.51%                                      ║
║  IMPROVEMENT:        +8.79 pp                                    ║
║  ⚠️ 1차 목표(70%) 미달성. 25-epoch budget 자연 천장이 ~67%대    ║
║     로 식별됨 (exp6/9/10이 모두 67.1~67.3% 구간 클러스터링).     ║
║  ✅ best_model_exp9_se_resnet34_re.pt 검증 완료 (SE-R34, 5/5).   ║
╚══════════════════════════════════════════════════════════════════╝
```

> ✅ **상태**: 10개 실험 모두 Colab T4 완주. `results/` 에 `.ipynb` (셀 출력 보존) + `.pt` checkpoints 모두 회수됨.

---

## 🔬 10-Stage Progressive Ablation Study — 실제 결과

| # | 실험명 | 구성 (누적/변경) | Best Val Top-1 | Best Epoch | Val Loss | Wall-time | ΔAcc 기준선 |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | `exp1_baseline` | 베이스라인 원본 | 58.51% | 14 | 1.692 | 64.1 min | — |
| 2 | `exp2_training` | + C1 (SGD-Nest + Warmup3 + Cosine + LS0.1) | 59.64% | 24 | 1.904 | 61.2 min | +1.13 vs exp1 |
| 3 | `exp3_aug` | + A1+A3 (RandomCrop pad8 + HFlip + TrivialAugmentWide) | 65.77% | 25 | 1.419 | 63.6 min | **+6.13** vs exp2 |
| 4 | `exp4_model` | + B2+B3 (SE r=8 + Identity-Init γ=0 + Stoch.Depth) | 61.88% | 25 | 1.550 | 69.1 min | **−3.89** ❌ |
| 5 | `exp5_full` | + A2 (CutMix forward-patch λ≥0.7) | 58.53% | 25 | 1.678 | 71.8 min | **−3.35** ❌ |
| 6 | `exp6_resnet34` | exp3 base + ResNet-18 → ResNet-34 (capacity bet) | 67.11% | 25 | 1.362 | 110.7 min | **+1.34** vs exp3 |
| 7 | `exp7_adamw` | exp3 base + SGD-Nest → AdamW(1e-3, wd=0.05) | 64.40% | 25 | 1.500 | 63.9 min | −1.37 vs exp3 |
| 8 | `exp8_cutmix_only` | exp3 base + CutMix only (no B3) | 64.64% | 25 | 1.464 | 58.6 min | −1.13 vs exp3 |
| 9 | **`exp9_se_resnet34_re`** | exp6 base + SE(r=8) + RandomErasing(p=0.25) | **🥇 67.30%** | 25 | **1.361** | 116.5 min | **+0.19** vs exp6 |
| 10 | `exp10_resnet50` | exp3 base + ResNet-18 → ResNet-50 | 67.16% | 25 | 1.357 | 197.4 min | +0.05 vs exp6 |

### Train acc vs Val acc — *regularization sweet-spot + capacity-ceiling 진단표*

| Exp | Train Acc (E25) | Val Acc (best) | Train−Val Gap | 진단 |
|---|---:|---:|---:|---|
| exp1 | 99.55% | 58.51% | +41.04 pp | **심각한 과적합** (예측 가설 검증) |
| exp2 | 99.76% | 59.64% | +40.12 pp | 여전히 과적합 |
| **exp3** | **70.61%** | **65.77%** | **+4.84 pp** | **정상 수렴, sweet spot** ✓ |
| exp4 | 58.56% | 61.88% | **−3.32 pp** | **과정규화 (val > train)** ⚠️ |
| exp5 | 53.91% | 58.53% | **−4.62 pp** | **심각한 underfit** ⚠️ |
| **exp6** | **72.05%** | **67.11%** | **+4.94 pp** | **healthy + capacity 헤드룸 살아있음** ✓ |
| exp7 | 71.70% | 64.40% | +7.30 pp | 정상 수렴, AdamW가 generalization 약간 깎음 |
| exp8 | 66.23% | 64.64% | +1.59 pp | mild regularization (CutMix 단독은 안전) |
| **exp9** | **69.15%** | **67.30%** | **+1.85 pp** | **새 best, 정규화 stack이 sweet spot 부근** ✓ |
| exp10 | 68.01% | 67.16% | +0.85 pp | ResNet-50 도 healthy, 그러나 R34 대비 추가 이득 미미 |

→ **exp6/9/10 모두 67.1–67.3% 구간에 클러스터링** — 25-epoch budget 의 *자연 ceiling* 이 ~67%대에 형성됨이 강하게 시사.

---

## 🧭 핵심 실험 결론 (v4 분석 추가)

### 1. 단일 축 최대 기여자 — **Augmentation (A1+A3)** + **Capacity (R34)**

| 변경 | ΔAcc | 평가 |
|---|---|---|
| Aug 단독 (exp3) | **+6.13pp** | 압도적 1위 — 베이스라인의 진짜 약점은 정규화 결손 |
| ResNet-34 capacity (exp6 vs exp3) | **+1.34pp** | 두 번째 큰 기여 — capacity 헤드룸 존재 확인 |
| SE-R34 + RE stack (exp9 vs exp6) | +0.19pp | 거의 saturate — 추가 정규화 한계 효용 영(零) 근접 |
| ResNet-50 (exp10 vs exp6) | +0.05pp | 추가 깊이 효용 사실상 없음 |

### 2. v3-v4 새 발견 — *25-epoch ceiling* 의 식별

- exp6 (ResNet-34) = 67.11% — 처음으로 ResNet-18 (exp3 65.77%) 천장 깨뜨림
- exp9 (SE-R34 + RE) = 67.30% — 정규화 stack +0.19pp 만 추가
- exp10 (ResNet-50) = 67.16% — 더 큰 capacity 도 +0.05pp 만
- 세 실험 모두 *서로 다른 방향* 의 변경 (capacity / regularization / depth) 인데 **같은 67%대 천장에 수렴**
- → **25-epoch + from-scratch + ResNet 한정 + 200-class + bs=128 환경의 자연 ceiling** 으로 추정. 보고서 (D) Experimental Proof 의 강력한 결론.

### 3. Plan §8 의 "ResNet-50 reject" 가설 — *경계점 측정* 결과

기존 plan 은 ResNet-50 을 "25-epoch 에서 underfit" 으로 reject 했었음. 실측 결과:
- exp10 (ResNet-50) Train 68.01% / Val 67.16% — gap +0.85pp, **underfit 도 overfit 도 아닌 cleanly healthy 수렴**
- 기존 가설 *부분 반증*: ResNet-50 이 25-epoch 에서 underfit 되지 않았다
- 다만 **추가 효용은 없음** (R34 대비 +0.05pp만)
- 보고서 narrative: "ResNet-50 가 학습 불가능한 게 아니라, 25 ep budget 에서 R34 와 동일 ceiling 에 묶임"

### 4. AdamW 가설 — *vision 에서 SGD 우위 통념 재확인*
- exp7 (AdamW) = 64.40% vs exp3 (SGD-Nest) = 65.77% → -1.37pp
- Loshchilov & Hutter 2019 의 decoupled WD 이론적 우위에도 불구, vision from-scratch + 25 ep + lr=1e-3 조합에서는 SGD-Nesterov 가 여전히 더 나음

### 5. CutMix 단독 효과 — *B3 가 exp5 의 진짜 주범 확정*
- exp5 (CutMix + B3) = 58.53% → exp3 대비 -7.27pp
- exp8 (CutMix only, no B3) = 64.64% → exp3 대비 -1.26pp
- 차이 +6.01pp 가 **순수 B3 (Identity-Init γ=0 + Stochastic Depth) 의 해 effect**
- CutMix 자체는 약한 negative (-1.26pp) — 25 ep budget 에서 살짝 부정적이지만 치명적이지 않음

---

## 🎯 제출 전략 — **exp9 를 최종 제출 베이스로**

새 best 가 exp9 으로 갱신됨에 따라 제출 자료 재설정:

| 항목 | 변경 전 (v2) | 현재 |
|---|---|---|
| 제출 노트북 | `results/exp3_aug.ipynb` | **`results/exp9_se_resnet34_re.ipynb`** |
| 제출 best_model.pt | exp3 (65.90%) | **`results/best_model_exp9_se_resnet34_re.pt`** (67.30%) |
| Val Top-1 | 65.90% | **67.30%** |
| ΔAcc vs baseline | +7.39 pp | **+8.79 pp** |

### 즉시 할 작업
```bash
cd "/Users/parkhyungbin/Desktop/딥러닝 term_project/results/"
cp best_model_exp9_se_resnet34_re.pt best_model.pt   # 제출 베이스 갈아끼우기
```
→ `python3 verify_checkpoint.py` 로 exp9 매칭 (val_acc=67.30%) 확인.

---

## 📑 보고서 4축 매핑 (v4 결과 통합)

### A. Problem Definition
- 베이스라인 train 99.55% / val 57.88% → +41pp gap, **정규화 3중 결손** 가설 진술
- Grad-CAM (c19 baseline) 에서 attention 분산도 분석
- c20 hardest-classes 의 시각적 혼동 패턴

### B. Significance
- **Aug 성공** (+6.13pp, exp3) — translation invariance + photometric diversity 가 manifold support 확장의 직접 증거
- **B3 실패** (-3.89pp, exp4) — bias-variance trade-off 의 variance 측면을 과하게 줄여 bias 폭증
- **Capacity 성공** (+1.34pp, exp6) — 100k samples × 200 class 환경에서 ResNet-18 이 미세하게 capacity-bound
- **Ceiling 도달** (exp9/10 ≈ exp6) — 25 ep budget 의 information-theoretic 한계 시사

### C. Originality (v4 추가로 *3 단계* search trace)
- **Plan v2 가설 (Best Recipe = exp5)** → **실험 반증 (exp5 = -7.27pp)** → **B3 격리 검증 (exp8)** → **B3 가 주범 확정**
- **70% 도전 (v4) 실패** → 25 ep budget ceiling 측정 자료로 활용
- 시도/결과 모두 정량 보존: SE / Stochastic Depth / CutMix / AdamW / ResNet-50 각각의 한계 명시
- *비편집 셀 권한 제약 하의 creative workaround*: CutMix forward-patch + Dominant-Label Hack — 의도와 다른 결과까지 정직히 기록

### D. Experimental Proof
- **10-row ablation 표** ✓
- **Train-Val Gap 진단표** (sweet-spot + capacity-ceiling 동시 시각화) ✓
- 핵심 figure: c18 (train/val curve) — exp1 vs exp3 vs exp9 3-way 비교
- c19 (Grad-CAM) — baseline vs exp9 attention 변화
- c20 (per-class accuracy) — class-level 효과 분석

---

## ✅ Constraint Audit — 모든 실행 노트북 무결성 검증

```
  exp1_baseline             PASS*  (* c05 ID 변경, 내용 동일 — 규정 위반 아님)
  exp2_training             PASS
  exp3_aug                  PASS
  exp4_model                PASS
  exp5_full                 PASS
  exp6_resnet34             PASS
  exp7_adamw                PASS
  exp8_cutmix_only          PASS
  exp9_se_resnet34_re       PASS
  exp10_resnet50            PASS
```

### 점검 항목
- [x] 고정 상수 무결성 (EPOCHS / BATCH_SIZE / SEED / IMG_SIZE / NUM_CLASSES)
- [x] Pretrained 부재 (`weights=None` 만 사용)
- [x] val_tf 무결성 (ConvertImageDtype + Normalize only)
- [x] 비편집 셀 보존 (c04, c08, c15, c16, c18-20)
- [x] ResNet 계열 한정 (R18 / R34 / R50)
- [x] 체크포인트 형식 (`{'model': sd, 'epoch':..., 'val_acc':...}`)
- [x] inplace ReLU 버그 fix 적용 (v3+ c10 에 baked-in)

---

## 📦 최종 Submission Mapping

| 제출 파일 | Source | 비고 |
|---|---|---|
| `notebook.ipynb` | **`results/exp9_se_resnet34_re.ipynb`** | 셀 출력 보존, 67.30% 결과 |
| `best_model.pt` | **`results/best_model_exp9_se_resnet34_re.pt`** | SE-ResNet-34, 21.72M params, val=67.30% |
| `report.pdf` | 별도 작성 — 위 4축 매핑 기반 | 10-stage search trace 가 (C) Originality 핵심 |
