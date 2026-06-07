# CLAUDE.md — 딥러닝 Term Project

이 문서는 가천대학교 딥러닝 과목 텀프로젝트(Tiny ImageNet Classification, trained from scratch)를 진행할 때 Claude가 따라야 할 프로젝트 규칙·맥락·작업 지침을 한 곳에 모은 가이드다. 작업 전 반드시 이 문서를 읽고, **고정 환경 / 편집 가능 영역 / 제출 요건**을 위반하지 않도록 한다.

---

## 1. 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 과목 | Deep Learning (Gachon University, School of Computing / Dept. of AI) |
| 담당 | Prof. Jhonghyun An |
| 태스크 | Tiny ImageNet 이미지 분류 — **trained from scratch** |
| 클래스 수 | 200 |
| 이미지 크기 | 64 × 64 RGB |
| 데이터 | Train 100,000 / Val 10,000 |
| 모델 제약 | **ResNet 계열 한정** (ResNet-18 / 34 / 50 / 101 …) |
| 사전학습 | **금지** — `pretrained=True`, `weights=...` 일체 사용 불가 |
| 실행 환경 | Google Colab — **T4 GPU** |
| 팀 구성 | 3–4명 / 팀 |
| 마감 | **2026-06-12 (금) 23:59 KST** |

### 리소스
- Baseline notebook (Colab): https://drive.google.com/file/d/1y9f_KoOTobaHsrjMhwn4a10JIZ1C4pyT/view?usp=sharing
- Dataset (Tiny ImageNet, .zip): https://drive.google.com/file/d/1o391ftU2zDsNK0chYOM1-oc83RD5RPjH/view?usp=drive_link

### 리더보드 점수
- **Validation Top-1 Accuracy** 가 리더보드 점수
- 베이스라인 출력 예시: `val_acc ≈ 64.53%` (best epoch 24, ~61.9분 학습)

---

## 2. 고정 환경 — **MUST NOT MODIFY**

아래 값은 공정한 리더보드 비교를 위해 모든 팀에 동일하게 적용된다. 코드 어디에서도 덮어쓰거나 재정의하지 말 것.

```python
EPOCHS      = 25
BATCH_SIZE  = 128
SEED        = 42
IMG_SIZE    = 64
NUM_CLASSES = 200
```

### 절대 금지 사항 (위반 시 제출 무효 / 감점)
- ❌ Train/Validation **split 변경**
- ❌ **Pretrained weights** 로드 (`pretrained=True`, `weights=...` 등 어떤 형태로든 금지)
- ❌ ResNet 계열 **외** 아키텍처 사용 (ViT, EfficientNet, ConvNeXt, MobileNet 등 모두 금지)
- ❌ **외부 라벨링 데이터** 추가
- ❌ 위 5개 하이퍼파라미터 상수 재정의

Claude는 코드 변경을 제안하기 전에 위 5가지 금지 사항 중 하나라도 건드리는지 자체 점검할 것.

---

## 3. 편집 가능 영역 — `[EDITABLE]` 3구역만 허용

노트북 내 `[EDITABLE]` 주석이 달린 셀만 수정 가능. 그 외 셀은 절대 건드리지 않는다.

### ① Data Augmentation
- `transforms` 구성 자유 변경 가능
- 권장 기법: `RandomHorizontalFlip`, `RandomCrop(64, padding=4/8)`, `ColorJitter`, `AutoAugment`(`CIFAR10` 정책 등), `RandAugment`, `Cutout` / `RandomErasing`, `MixUp`, `CutMix`
- **IMPORTANT**: augmentation은 **train 전용**. `val/test` transform은 **Resize + Normalize만** 유지할 것 (그 외 augmentation 추가 시 평가 왜곡)

### ② Model Definition
- ResNet 변종 선택 자유 (ResNet-18/34/50/101)
- 세부 구조 변경 허용: block 수, channel width, **stem 조정**
- **권장**: 64×64 입력에 맞게 `conv1`의 7×7 stride=2 → **3×3 stride=1** 로 교체, 첫 `maxpool` **제거**
  - 이유: 표준 ResNet은 224×224 기준 설계 → 작은 입력에서 초반 다운샘플링이 과도해 feature 손실
- 추가 모듈 허용: **SE block**, **CBAM**, **Dropout**, **Stochastic Depth**, Label Smoothing head 등

### ③ Training Setup
- **Optimizer**: SGD(momentum) / Adam / AdamW / SAM 등 자유
- **Scheduler**: StepLR / CosineAnnealingLR / OneCycleLR / Warmup+Cosine 등 자유
- **Loss**: CrossEntropyLoss / Label Smoothing CE / FocalLoss 등 자유
- **IMPORTANT**: 변경 후 **EPOCHS=25 안에 수렴**하는지 반드시 확인 (LR이 너무 작거나 warmup이 너무 길면 25 epoch 안에 학습 미완료)

### 베이스라인 학습 설정 (PDF 예시)
```python
# [EDITABLE] Optimizer, scheduler, and loss
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
```
→ 이 베이스라인 약점을 분석하고 개선하는 것이 프로젝트 핵심.

---

## 4. 제출물 — `team{N}_tinyimagenet.zip`

zip 내 **3개 파일 모두 포함 필수**. 하나라도 빠지면 **제출 무효**.

| 파일 | 조건 |
|---|---|
| `notebook.ipynb` | **셀 실행 출력(output) 보존** 상태로 저장 (학습 로그, 최종 정확도 출력 포함) |
| `best_model.pt` | Val Top-1 Accuracy **최고 epoch의 `state_dict`** |
| `report.pdf` | A4 · **4~6페이지** · 아래 4축 모두 포함 |

### 체크포인트 저장 패턴
```python
if val_acc > best_val_acc:
    best_val_acc = val_acc
    torch.save(model.state_dict(), 'best_model.pt')  # state_dict만 저장
```

---

## 5. `report.pdf` — 필수 4축

> 구조: **problem → hypothesis → method → results → discussion**

### A. Problem Definition
- 베이스라인 **약점 분석**: training curves, **Grad-CAM**, 오분류(misclassified) 샘플 시각화 기반
- 검증하려는 **가설** 명확히 명시 (예: "stem의 과도한 다운샘플링이 작은 이미지에서 정보 손실을 일으킨다")

### B. Significance
- 개선 방법의 **이론적 근거**
- **수업 개념과 명시적으로 연결**: 과적합/언더피팅, 최적화(SGD vs Adam), regularization, normalization, receptive field 등
- "왜 이 개선이 효과가 있을 것으로 기대되는가" 를 논리적으로 서술

### C. Originality
- 본인의 **사고 과정 기록** — search trace(검색 경로, 시도 이력) = 사고의 증거
- **실패한 시도도 반드시 포함** (어떤 augmentation/모듈/스케줄을 시도했고, 왜 효과가 없었는가)
- 카피-페이스트가 아닌 **자기 추론의 비중**이 평가 대상

### D. Experimental Proof
- baseline **vs** 개선 정량 비교: accuracy / loss
- **train·val curve** 그래프
- **ablation study**: 각 개선 요소 단독 효과 분리 검증
- 정성 분석: Grad-CAM, confusion matrix, 클래스별 정확도 등

---

## 6. 채점 기준

### Full marks — **두 조건 모두** 충족해야 만점
- **(A)** Validation Top-1 Accuracy **≥ XX%** (정확한 threshold는 공지 예정 / TBD)
- **(B)** Report가 **4축 전체** 충족

### Bonus — 추가 가산점 + 발표
- 만점 팀들 중 **리더보드 상위 1–2팀** 선정
- 발표: **10분 발표 + Q&A 5분**
- 평가 포커스: **(C) Originality** 와 **(D) Experimental Proof** 의 깊이
- 추가 가산점: base score의 **5–10%** (TBD)

---

## 7. Claude 작업 지침 (이 프로젝트 한정)

### 작업 시 항상 지킬 것
1. **코드 수정 전 셀의 `[EDITABLE]` 주석 확인** — 없는 셀은 수정 제안 금지
2. 변경 제안 시 **3 영역(Aug / Model / Training) 중 어디에 속하는지 명시**
3. 새로운 기법 도입 시 **수업 개념과의 연결**을 한 줄이라도 적어줘서 report B축 작성을 보조
4. 학습 시간 추정: T4에서 ResNet-18 기준 1 epoch ≈ 2~3분 → 25 epoch ≈ **60~90분**. 모델/배치/aug 변경이 이 예산을 크게 넘기지 않는지 사전 점검
5. `val_acc` 기반 best checkpoint 저장 로직이 살아있는지 확인 (덮어쓰지 말 것)
6. **재현성**: SEED=42 고정. 추가 난수 사용 시 동일 시드 적용

### 실험 제안 우선순위 (베이스라인 약점 기반 권장 순서)
1. **Stem 수정** (7×7/s2 → 3×3/s1, maxpool 제거) — 64×64에 가장 critical
2. **Augmentation 강화** (RandomCrop+padding, HFlip, AutoAugment/RandAugment, Cutout/RandomErasing)
3. **Optimizer/Scheduler** — SGD+momentum+wd + **CosineAnnealing** 또는 **OneCycle** (StepLR보다 25 epoch 예산에서 유리)
4. **Label Smoothing** (0.1) — 200 클래스에서 효과적
5. **MixUp / CutMix** — 추가 정규화
6. **SE block / Dropout** — 과적합 완화
7. (선택) **TTA** — 평가 단계에서만, val transform 규칙 위반하지 않는 선에서 신중히

### 분석/디버깅 시
- Grad-CAM, confusion matrix, per-class accuracy, misclassified 샘플 시각화 → **report A/D축 근거**로 바로 활용
- ablation 표는 보고서에 그대로 들어갈 수 있도록 표 형태로 정리

### 보고서 작성 보조
- 사용자가 코드 변경을 요청하면 **변경 사항을 report 4축 중 어느 축의 근거가 되는지** 한 문장으로 같이 답해주기
- 실패한 시도도 폐기하지 말고 **search trace** 로 보존 (C축 자료)

---

## 8. 파일 / 디렉토리 현황

```
/Users/parkhyungbin/Desktop/딥러닝 term_project/
├── DL-Term Project.pdf   # 과제 명세서 (원본)
└── claude.md             # 이 파일
```

베이스라인 노트북과 데이터셋은 위 Resources 링크에서 받아 작업 디렉토리에 배치한다.

---

## 9. 자주 발생할 실수 — 체크리스트

- [ ] `pretrained=True` 또는 `weights=ResNet*_Weights.*` 가 어디에도 없는가?
- [ ] EPOCHS / BATCH_SIZE / SEED / IMG_SIZE / NUM_CLASSES 가 원래 값과 동일한가?
- [ ] val/test transform 에 augmentation 이 섞이지 않았는가? (Resize + Normalize만)
- [ ] best checkpoint 가 **state_dict** 로 저장되어 있는가? (전체 모델 객체 X)
- [ ] notebook 의 **셀 출력**이 살아있는 상태로 저장되었는가?
- [ ] zip 파일명이 `team{N}_tinyimagenet.zip` 형식이며 3개 파일이 모두 들어있는가?
- [ ] 25 epoch 내에 학습이 정상 수렴(overfit/underfit 아님)했는가?
