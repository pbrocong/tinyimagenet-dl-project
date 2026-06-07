# Runbook — 5-Stage Ablation Execution on Colab

> 사용자가 자리에 돌아오면 이 절차를 따라 5개 노트북을 Colab T4에서 순차 실행. 본 assistant는 사용자 Mac 로컬에서 동작했으므로 GPU 학습은 직접 수행 불가 → 노트북 파일만 자율 생성. 각 실험은 25 epoch, T4에서 약 60–90분 예상.

---

## 0. 사전 점검 (1회)

1. **데이터셋 zip이 Drive에 있는지 확인**: `/content/drive/MyDrive/tiny-imagenet-200.zip` (PDF 제공 링크에서 받은 파일)
2. **출력 디렉토리 확인**: `/content/drive/MyDrive/dl_project/` (없으면 노트북 첫 실행 시 자동 생성됨)
3. **Colab 런타임**: 메뉴 → Runtime → Change runtime type → **T4 GPU** 선택

---

## 1. 5개 노트북 순차 실행

각 노트북은 `experiments/exp{N}_*.ipynb` 에 자동 생성됨. **순서대로** 실행할 것 — 누적 ablation이므로.

### 실험 1 — Pure Baseline (변조 없음)
- **파일**: `experiments/exp1_baseline.ipynb`
- **목적**: 64.5% 재현 + T4 wall-clock 기준선 + 학습 곡선/Grad-CAM/오분류 figure 확보 (보고서 A축 자료)
- **실행 방법**:
  1. Colab에 업로드 (또는 `Open in Colab`)
  2. Runtime → Run all
  3. 약 60분 후 마지막 셀의 `Final Validation Top-1 Accuracy: XX.XX%` 라인 확인
- **체크포인트**: `/content/drive/MyDrive/dl_project/best_model.pt` 에 저장됨 — exp1용으로 별도 백업 권장 (`best_model_exp1.pt` 로 rename)

### 실험 2 — + C1 Training Setup (Plan §3 C1)
- **파일**: `experiments/exp2_training.ipynb`
- **변경**: c13만. SGD Nesterov + LinearLR Warmup(3) + CosineAnnealingLR(22) + LS(0.1).
- **기대**: +2~3 pp vs exp1
- **체크포인트 백업 후 실행**

### 실험 3 — + A1+A3 Augmentation (Plan §3 A1, A3)
- **파일**: `experiments/exp3_aug.ipynb`
- **변경**: c07 추가. RandomCrop(64, pad=8, reflect) + HFlip + TrivialAugmentWide.
- **기대**: +2~4 pp 누적 vs exp1

### 실험 4 — + B2+B3 Model (Plan §3 B2, B3)
- **파일**: `experiments/exp4_model.ipynb`
- **변경**: c10 변경. SE 모듈(r=8) + Identity-Init γ=0 + Stochastic Depth(p_max=0.10). **CutMix 미적용**.
- **기대**: +1~2 pp 누적 vs exp3

### 실험 5 — Best Recipe (Plan §3 A2 추가)
- **파일**: `experiments/exp5_full.ipynb`  ← **최종 제출용 노트북**
- **변경**: c10에 CutMix forward-patch 추가 (Dominant-Label Hack λ≥0.7).
- **기대**: +1~2 pp 누적 → 최종 **71% ~ 76%** 범위
- **이 노트북의 실행 결과(셀 출력 보존)가 제출용 `notebook.ipynb`** 가 됨

---

## 2. 각 실험 종료 후 — `ablation_results.md` 갱신

5개 노트북 각각의 마지막 셀에 다음 형식으로 출력됨:
```
Final Validation Top-1 Accuracy: XX.XX%  (best epoch N)
Training finished in YY.Y min
```

이 값들을 `ablation_results.md` 의 **5-Stage Progressive Ablation Study** 표 해당 row에 기입.
- Best Val Top-1
- Best Epoch
- Final Val Loss (학습 마지막 epoch 의 `val_loss=` 값)
- Wall-time

---

## 3. 최종 제출 (실험 5 완료 후)

```
team{N}_tinyimagenet.zip
├── notebook.ipynb       ← exp5_full.ipynb (셀 출력 보존된 상태로 다운로드)
├── best_model.pt        ← Drive의 dl_project/best_model.pt
└── report.pdf           ← 별도 작성 (Plan v2 §5 4축 매핑 기반)
```

**zip 생성 명령 (Colab 셀에서)**:
```python
import shutil
shutil.copy('/content/drive/MyDrive/dl_project/best_model.pt', '/content/best_model.pt')
# notebook.ipynb 와 report.pdf 는 직접 업로드
!zip -r team{N}_tinyimagenet.zip notebook.ipynb best_model.pt report.pdf
```

---

## 4. 트러블슈팅 — 흔히 발생할 수 있는 이슈

### A. c11 sanity check 실패 — `out.shape != (2, 200)`
- 원인: c10 변경 시 `build_model()` 가 잘못 구성됨
- 해결: 해당 실험을 baseline에서 다시 generate (`python3 build_experiments.py`)

### B. CUDA OOM (실험 4·5에서 발생 가능)
- 원인: SE 모듈로 메모리 약간 증가, CutMix가 `x.clone()` 으로 임시 메모리 사용
- 해결: T4 (15GB)로는 ResNet-18 + SE + batch=128 OK여야 함. 만약 발생 시:
  - Colab 런타임 재시작 (메모리 garbage)
  - 그래도 OOM이면 plan §6 backoff 순서 적용 (SE r=8 → r=16 등)

### C. 학습 시간이 4분/epoch 초과
- 원인: TAW + SE + CutMix 로 1 epoch ≈ 3.5분 예상. T4가 다른 셀과 공유 중이면 더 느릴 수 있음
- 해결: T4 단독 점유 확인. 25 epoch × 4분 = 100분 이내면 안전.

### D. SequentialLR PyTorch 버전 호환
- 본 코드는 PyTorch ≥ 1.10 의 SequentialLR/LinearLR/CosineAnnealingLR 시그니처 사용. Colab 기본 PyTorch는 충분히 최신이므로 문제 없을 것.

### E. CutMix가 작동 안 함 (exp5에서 train_loss 가 exp4와 동일)
- 원인 추정: `_train_step` 카운터가 의도대로 증가하지 않음
- 디버깅: 학습 도중 한 번 `print(model._train_step.item())` 셀 추가 (선택), 781*epoch에 가까운 값이 나와야 함
- 단, c16 셀은 [EDITABLE]이 아니므로 디버깅 print는 별도 셀에 임시로 추가했다가 제거

---

## 5. 보고서 작성 시 활용 (제출 직전)

각 실험의 c18 출력(train/val curve)은 그대로 보고서 figure로 활용 가능. exp1 vs exp5 비교 figure를 만들 때:
- exp1 학습 종료 후 history dict 를 Drive에 pickle dump (또는 plot을 그대로 캡처)
- exp5 학습 종료 후 두 plot 을 나란히 → 보고서 D축 핵심 figure

Grad-CAM (c19)·misclassified (c20) 시각화도 마찬가지 — exp1 vs exp5 출력을 보고서에 매칭.
