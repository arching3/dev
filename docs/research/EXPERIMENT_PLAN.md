<!-- knowledge: {"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","status":"확정","checked":"2026-12-10","sources":["DATASETS.md","DECISIONS.md","../../PROJECT_PLAN.md","../../SPEC.md"],"aliases":["실험 설계서","experiment plan","모델 비교 계획"],"supersedes":[],"references":[{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_2f9542a5-00fa-4de7-aaa3-3cc389e5ea35","relation":"based_on"},{"id":"doc_9ccc7230-ce97-48c8-959f-00dc712fde47","relation":"based_on"},{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"links_to"}]} -->
# 본 실험 설계서 (Experiment Plan)

확인일: 2026-12-10

## 1. 연구 목표 및 전제

- **핵심 질문**: 포트홀 vs 일반 도로 이진 분류(DS-02, `62,951장`)에서 어떤 모델 아키텍처와 ViT 학습 전략이 가장 좋은 성능을 내는가?
- **산출물 및 가용 자원**: 발표 및 보고서 / RTX 3060 12GB 연구 PC 3대 (`CVMAIN`, `CVSUB1`, `CVSUB2`)
- **고정 데이터셋**: DS-02 (`a8fb76ea07fe125dd5ba6c1b864585b280a7f57ff5b457d65423c25b0806955e`, 62,951장 — `train` 44,065 / `val` 9,443 / `test` 9,443)
- **사전학습 전제 (확정)**: **모든 비교 모델은 사전학습(pretrained) 가중치에서 출발**한다 (`pretrained=True` 고정; 스크래치 학습은 비교 범위에서 제외).

## 2. 비교 모델 및 실험 매트릭스 (13개 실험, Parts 1~5)

공통 출력 헤드(`LayerNorm(D) -> Dropout(0.1) -> Linear(D, 2)`)를 전 백본에 동일 적용하고, 각 백본의 사전학습 정규화(`mean`/`std`)를 자동 매칭한다.

| 번호 | 실험 Key | 파트 | 모델 / 백본 | 사전학습 | 학습 범위 | 해상도 |
| :---: | --- | :---: | --- | --- | --- | :---: |
| 1 | `vit_b16_linear_probe` | P3 (ViT 심화) | `google/vit-base-patch16-224` | IN21k→1k | Head만 (`0`) | 224 |
| 2 | `vit_b16_last4` | P3 (ViT 심화) | `google/vit-base-patch16-224` | IN21k→1k | Last 4 (`4`) | 224 |
| 3 | `vit_b16_full` | P1 · P2 · P3 | `google/vit-base-patch16-224` | IN21k→1k | Full FT | 224 |
| 4 | `vgg16_bn_full` | P1 (4대 아키텍처) | `vgg16_bn` (GAP, `torchvision`) | IN1k | Full FT | 224 |
| 5 | `resnet50_full` | P1 (4대 아키텍처) | `resnet50` (`torchvision`, V2) | IN1k V2 | Full FT | 224 |
| 6 | `mixer_b16_full` | P1 (4대 아키텍처) | `mixer_b16_224.goog_in21k_ft_in1k` (`timm`) | IN21k→1k | Full FT | 224 |
| 7 | `swin_base_full` | P2 (ViT 변형) | `swin_base_patch4_window7_224.ms_in22k_ft_in1k` (`timm`) | IN22k→1k | Full FT | 224 |
| 8 | `dinov2_vitb14_full` | P2 (ViT 변형) | `vit_base_patch14_dinov2.lvd142m` (`timm`) | LVD-142M (SSL) | Full FT | 224 |
| 9 | `vit_b16_384` | P3 (ViT 해상도) | `google/vit-base-patch16-224` (pos 보간) | IN21k→1k | Full FT | 384 |
| 10 | `vit_b16_full_bbox_crop` | P4 (BBox 크롭 아블레이션) | `google/vit-base-patch16-224` *(또는 P1·P2 1위 모델)* | IN21k→1k | Full FT | 224 |
| 11 | `unet_resnet50_full` | P5 (Seg→Cls 전이) | `U-Net` (`ResNet-50` Encoder + 4-stage Skip Decoder) | IN1k V2 | Full FT | 224 |
| 12 | `deeplabv3_resnet50_full` | P5 (Seg→Cls 전이) | `DeepLabV3-ResNet50` (ASPP, `torchvision`) | COCO-Seg | Full FT | 224 |
| 13 | `yolo11m_seg_full` | P5 (Seg→Cls 전이) | `YOLO11m-seg` (Backbone+Neck P3/P4/P5, `ultralytics`) | COCO-Seg | Full FT | 224 |

## 3. 학습 전략 (확정 — [D04](DECISIONS.md), [D05](DECISIONS.md), [D07](DECISIONS.md))

- **LR 정책 (`D07` 개정 확정)**: **`Linear Warmup (1 epoch) + Cosine Annealing (eta_min=1e-6)`** 공통 적용.
  - **모든 파인튜닝 실험 (`Exp 2~10`) 공통 초기 LR = `3e-5` 통일** (6개 백본 간 LR 편향 제거; 15 epochs ≈ 20,655 steps에서 Warmup으로 ViT·Swin·DINOv2 초반 붕괴를 방지하고 CNN도 충분히 수렴).
  - **비파인튜닝(`Exp 1: Linear Probe`)만 예외 `1e-3`** (백본 완전 동결 + 1.5K 선형 헤드 단독 학습 특성; 동일 Warmup + Cosine 적용).
- **데이터 증강 (Part 1~3 공통 기준)**: 포트홀 안전 증강(`A1`: `RandomResizedCrop(scale=(0.85, 1.0), ratio=(0.85, 1.18))` + `HorizontalFlip(0.5)` + `ColorJitter(0.15, 0.15, 0.1)`). `VerticalFlip`·`RandomErasing` 미사용.
- **Part 4 (BBox 1.5~6× 대칭 크롭 유무 아블레이션 — [D05](DECISIONS.md) 확정)**:
  - **방식 (`M1`, 온라인 증강)**: 원본 라벨에서 정규화 bbox 좌표만 경량 `data/bboxes.json`(수 MB)으로 추출하여 기존 `roadcls_stage2.tar` 및 `dataset_id`를 유지한 채, `train` 로딩 시 확률 `p=0.5`로 BBox 1.5~6× 대칭 크롭 적용 (나머지 `0.5`는 전체 프레임 `A1` 안전 증강).
  - **기하학 규칙**: bbox 긴 변 기준 `scale=(1.5, 6.0)`, 선택된 bbox 100% 포함 보장, 최소 크롭 크기 `64 px`(448px 기준), 종횡비 `ratio=(0.85, 1.18)`, 다중 포트홀 시 무작위 1개 선택.
  - **Normal 대칭 크롭 (Scale Shortcut 차단)**: AIHub Normal은 `Manhole`/`Filled pothole` bbox 기준 1.5~6×, RDD2022 크랙 Normal은 `D00/D10/D20` bbox 기준 1.5~6×, RDD2022 일반 노면은 **`train` split 포트홀 크기 분포**에서 샘플링해 도로 하단(`y: 0.35~0.95`)을 1.5~6× 크롭.
  - **비교군 (`E1`, 2군 비교)**: `Without BBox Crop` (`A1`만) vs `With Symmetric BBox Crop` (`p=0.5` + `A1`). 누수 방지를 위해 통계 계산과 크롭 모두 `train` split 전용이며, `val`/`test`는 100% 원본 전체 프레임으로 평가.
- **손실 & 임계값**: 표준 `CrossEntropyLoss()` (`L1`) + 학습 후 `val`에서 포트홀 F1 최대 임계값 `t*` 탐색 (`test`에서 `t=0.5` 및 `t*` 동시 평가).
- **Optimizer · 안정성**: `AdamW(weight_decay=0.01)`, `Gradient Clipping (max_norm=1.0)`, `Label Smoothing = 0.0`, `AMP = bf16`.
- **에폭 · 체크포인트 · 배치**:
  - 기본 에폭 **`15 epochs`**, **Early Stopping 미사용** (매 에폭 `val_f1` 기준 `best.pth` 저장 + 10분 간격 `last.pth` 저장).
  - 유효 배치 크기 **`32` 고정** (224px는 `bs=32`; 384px에서 12GB VRAM OOM 시에만 `bs=16 × grad_accum=2`로 유효 배치 32 유지).

## 4. 평가 지표 및 시각화 설계 (확정 — [D06](DECISIONS.md))

### 평가 기준 (Model Selection vs Auxiliary)

- **유일한 평가·모델 선정 기준**: **전체 이미지(AIHub + RDD2022 통합) 기준 포트홀 `F1`**
  - 학습 중 `best.pth` 선정: `val` 전체 F1 최대 (동점 시 `val_loss` 최소)
  - 최종 모델 성능 비교: 독립 `test`(9,443장) 전체 F1
- **보조 지표 (전부 측정·저장·시각화하되, 모델 선정·우열 평가에는 미사용)**:
  - 기본·분리 지표: `Accuracy`, `Precision`, `Recall`, `Normal FPR`, 혼동 행렬 (전체 + `AIHub` / `RDD2022` 분리), `val` 최적화 임계값 `t*` 참고치
  - 임계값 독립 지표: `PR-AUC (Average Precision)`, `ROC-AUC` (전체 + 출처별)
  - 세부 슬라이스: AIHub `Manhole` / `Filled pothole` / `Crack` 오탐률, 포트홀 면적 구간별 Recall (`<0.001` / `0.001~0.005` / `>=0.005`), RDD2022 7개국별 F1
  - 효율성 지표: 학습 가능/전체 파라미터 수, 에폭당 학습 시간, 추론 속도 (`ms/img`)
  - 통계적 신뢰도: Test 예측값 저장 기반 1,000회 부트스트랩 95% 신뢰구간(CI) 및 McNemar 검정

### 시각화 및 XAI 설계 (확정 — [D08](DECISIONS.md), 총 11개 주제별 통합 Subplot 저장)

모든 시각화는 발표·보고서 삽입용으로 **주제별 다중 Subplot Figure**로 묶어 고해상도 이미지로 저장한다. (추가 학습 비용 0원: `manifest.csv`, `history.csv`, `best.pth`, 저장된 Test 예측 확률·특징 벡터 활용)

| 세트 | 주제별 통합 Subplot | 포함 패널 |
| :---: | --- | --- |
| **1** | **학습 곡선 & 평가지표 종합** | Epoch별 train/val loss·acc·F1 + 전 모델 전체 F1(메인) + PR-AUC/ROC-AUC + 출처별 F1/FPR + 95% CI 에러바 + 성능 vs 파라미터/추론속도 파레토 |
| **2** | **세부 슬라이스 & 혼동행렬** | 모델별 혼동 행렬, PR 커브, AIHub `Manhole`/`Filled`/`Crack` FPR, 포트홀 면적 구간별 Recall, RDD2022 7개국 F1, `t=0.5` vs `t*` |
| **3** | **오분류 정성 분석** | 고신뢰 FP(맨홀·보수 포트홀) / FN(소형·원거리 포트홀) 상위 사례 그리드 |
| **4** | **모델 내부 해석 (개별 XAI)** | 백본별 공간 시선 + 내부 필터/어텐션/가중치 심층 패널 (아래 6모델 XAI 표 참조) |
| **5** | **BBox 크롭 검수** | `extract_bboxes.py --preview` (Pothole 1.5~6× 8장 + Normal 대칭 1.5~6× 8장) |
| **6** | **데이터셋 EDA & 편향 진단** | 출처×분할×클래스 분포, RDD 7개국 양성비, AIHub 날씨/시간대/도로/맨홀·보수·크랙 구성, 포트홀 면적 로그 분포, 유형별 표본 몽타주 |
| **7** | **확률 보정 · 예측 분포 · 임계값 민감도** | Reliability Diagram + ECE, 예측 확률(`p_pothole`) 분포(`Normal`/`Pothole`/`AIHub 맨홀·보수` 분리), Threshold 스윕 곡선, 전 모델 ROC+PR 오버레이 |
| **8** | **특징 공간 표현력 (`t-SNE / UMAP`)** | 6개 백본의 공통 헤드 직전 특징 벡터(`D`) 2×3 투영 (① 클래스+맨홀·보수 Hard Negative 색칠, ② `AIHub` vs `RDD2022` 도메인 색칠) |
| **9** | **모델 간 예측 일치도 · 상호 보완성** | Pairwise 오답 겹침 & McNemar p-value 히트맵, "ViT만 정답 vs CNN만 정답" 샘플 그리드, 난이도 스펙트럼(0/10~10/10) + 전원 오답 최난도 샘플 |
| **10** | **환경 조건 · 포트홀 크기 민감도** | AIHub 날씨×시간대×도로유형 F1/FPR 히트맵, 포트홀 면적 5분위 Recall 곡선(`224px` vs `384px` vs `BBox 크롭`), 포트홀 개수별 Recall, AIHub↔RDD 도메인 갭 덤벨 차트 |
| **11** | **동일 이미지 6모델 XAI 한 줄 비교 + 학습 동역학** | 동일 포트홀 1장 + 동일 맨홀 1장에 대한 6모델 공간 시선 나란히 비교 + LR 스케줄(`Warmup+Cosine`) & Train–Val 과적합 갭 곡선 |

#### 6개 모델 통합 XAI 매핑 (CNN 2종 + 비-CNN 4종 전체 적용)

| 모델 | ① 공간 시선 (Saliency) | ② 내부 필터 · 가중치 · 어텐션 |
| --- | --- | --- |
| **VGG16-BN** | Grad-CAM (마지막 Conv) | 초기 `3×3` RGB 커널 필터 + Stage별 Activation Filter Map |
| **ResNet-50** | Grad-CAM (`layer4`) | 초기 `7×7` RGB 커널 필터 + Stage 1~4 Activation Filter Map |
| **MLP-Mixer-B/16** | Patch Grad-CAM (`14×14`) | `16×16` Patch Embedding RGB 필터 + **Token-Mixing MLP 공간 가중치 맵** + 블록별 패치 활성화 맵 |
| **ViT-B/16** | Attention Rollout + Token Grad-CAM (`14×14`) | `16×16` Patch Embedding RGB 필터 + **Attention Weight (12 heads)** + **Mean Attention Distance** |
| **Swin-B** | Window Attention Map + Stage-4 Token Grad-CAM (`7×7`) | `4×4` Patch Embedding RGB 필터 + Window Attention Weight + Stage 1~4 Activation Map |
| **DINOv2-B/14** | Last-layer CLS Attention + Rollout + Token Grad-CAM (`16×16`) | `14×14` Patch Embedding RGB 필터 + **Attention Weight (12 heads)** + **Mean Attention Distance** |

## 5. PC 3대 실행 배치 (15 epochs 기준)

본 실행 전 1대 PC에서 10개 백본 pretrained 1-step VRAM 피크 확인 및 1-epoch 격리(`runs_smoke/`) E2E 스모크를 1회 수행한 뒤 3대에 병렬 투입한다.

- **CVMAIN**: `3 ViT-Full` → `9 ViT-384` (공통 기준선 즉시 확보 + 최장시간 `384px` 전담)
- **CVSUB1**: `4 VGG16-BN` → `5 ResNet-50` → `6 MLP-Mixer` → `7 Swin-B` (Part 1 비-ViT 3종 + `Swin-B`)
- **CVSUB2**: `1 ViT-Linear` → `2 ViT-Last4` → `8 DINOv2-B/14` → `10 BBox-Crop 아블레이션` (`data/bboxes.json` 포함; CLI `--bbox-crop-prob 0.5`로 Part 1·2 1위 모델 추가 적용 가능)
- **Part 5 추가 큐 (15 epochs)**: **CVSUB1** `11` (`unet_resnet50_full`) · **CVSUB2** `12` (`deeplabv3_resnet50_full`) · **CVMAIN** `13` (`yolo11m_seg_full`, `pip install ultralytics` 필요)

---

## 6. 2차 실험 계획 (Phase 2: 실환경 OOD 일반화 개선, [D12](DECISIONS.md))

1차 13모델 탐색 및 외부 현장 OOD(`images/`, n=93) 평가에서 규명된 3대 실패 원인(① 15에폭 과신/캘리브레이션 시프트, ② 원거리–근접 스케일 시프트, ③ 카메라·우천 질감 과적합)을 해결하기 위해 **상위 3백본(`Swin-B`, `ViT-B/16 384px`, `YOLO11m-seg`)**으로 압축해 **Stage 2A + Stage 2B**를 진행한다. **Stage 2C(외부 근접 데이터 추가·현장 적응)는 기각**하고 `images/` 93장은 완전 미노출 OOD 평가셋으로 동결한다.

### Stage 2A — 무학습 보정 · 추론 최적화 (`scripts/eval_phase2a.py`, 기존 1차 `best.pth`)
1. **Post-hoc Temperature Scaling**: **DS-02 `val` 로짓만**으로 스칼라 온도 `T` 적합(OOD 누수 0%) → DS-02 Test 및 OOD 93장 `F1`/`ECE` 평가.
2. **4-View Multi-Scale TTA**: EXIF 보정 후 `원본 + 좌우반전 + 하단 도로 정사각 크롭 + 중앙 0.7× 크롭` 4뷰 추론(`tta_mean` / `tta_hybrid`).
3. **상보 이종 앙상블**: `Swin-B + ViT-B/16 384px`, `Swin-B + YOLO11m-seg`, `3-Model Ensemble` (Temperature 보정 로짓 평균 & TTA 결합) → `docs/research/phase2a/` 및 `fig13_phase2a_calibration_tta_ensemble.png`.

### Stage 2B — Zero-Shot OOD 강건 재학습 + WiSE-FT (DS-02만 학습, `Exp 14~17`)
- **공통 레시피 (`A2_ood` + 정규화)**: `RandomResizedCrop(scale=(0.55,1.0), ratio=(0.65,1.5))` + HFlip + Rotation(±10°) + Perspective(0.15) + 강화 ColorJitter(0.35/0.35/0.30/0.05) + Grayscale(0.1) + Autocontrast(0.2) + GaussianBlur(0.25) + RandomErasing(0.2); **`Label Smoothing=0.1`**, **`weight_decay=0.05`**, **`head_dropout=0.2`**, `15 epochs`, `lr=3e-5`, `1ep Warmup + Cosine`, `best.pth`(최고 `val_f1`) + **`best_valloss.pth`(최저 비스무딩 `val_loss`)** 이중 저장.

| Exp | Key | 백본 | 해상도 / 배치 | BBox 혼합 크롭 | PC 배치 |
| :---: | --- | --- | :---: | --- | :---: |
| **14** | `swin_base_ood_aug` | `Swin-B` | `224` / `32` | 없음 (`p=0.0`, 순수 `A2_ood`+정규화 대조군) | `CVSUB1` |
| **15** | `swin_base_ood_full` | `Swin-B` | `224` / `32` | `p=0.25`, `scale=(2.0, 6.0)` | `CVMAIN` |
| **16** | `vit_b16_384_ood_full` | `ViT-B/16` | `384` / `16×2` | `p=0.25`, `scale=(2.0, 6.0)` | `CVMAIN` |
| **17** | `yolo11m_seg_ood_full` | `YOLO11m-seg` | `224` / `32` | `p=0.25`, `scale=(2.0, 6.0)` | `CVSUB2` |

- **사후 WiSE-FT (`scripts/eval_wise_ft.py`)**: 사전학습 백본과 파인튜닝 백본 선형 보간 `α ∈ {0.3, 0.5, 0.7, 0.85, 1.0}` (`CommonHead`는 파인튜닝 가중치 유지) + `best_valloss.pth` 동시 평가 → `docs/research/phase2b/` 및 `fig14_wise_ft_pareto.png`.
