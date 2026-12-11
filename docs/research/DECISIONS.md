<!-- knowledge: {"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","status":"확정","checked":"2026-12-10","sources":["DATASETS.md","EXPERIMENT_LOG.md","../../PROJECT_PLAN.md","../../SPEC.md"],"aliases":["의사결정 로그","decisions","ADR"],"supersedes":[],"references":[{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"based_on"},{"id":"doc_2f9542a5-00fa-4de7-aaa3-3cc389e5ea35","relation":"based_on"},{"id":"doc_9ccc7230-ce97-48c8-959f-00dc712fde47","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"links_to"},{"id":"doc_359f8cbc-5edd-4f4e-801c-582fc00013b2","relation":"links_to"},{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"links_to"}]} -->
# 연구·설계 의사결정 로그 (Decisions)

확인일: 2026-12-10

보고서·발표 근거로 재사용할 주요 결정을 시간순으로 기록합니다.

## D01 (2026-12-08): 본 실험 기준 데이터셋으로 AIHub Stage 2 + RDD2022(DS-02) 채택

- **배경**: 파일럿(DS-01)은 AIHub 3.0%(양성비 71.4%) vs RDD2022 97.0%(양성비 19.1%)로 도메인·라벨 편향이 컸고, 1에폭 Linear Probe에서 AIHub 정상(맨홀·보수 포트홀) 오탐률이 76.1%로 관측됨.
- **결정**: AIHub Stage 2(30 ZIP, 28,242장, 양성비 37.13%) + RDD2022(34,709장, 양성비 19.15%) = 총 62,951장을 기준 데이터셋(DS-02)으로 확정. `max_per_drive`는 기준 번들에 적용하지 않고 원본 전체를 보존하여 학습 단계 활용 여지를 유지.
- **근거**: AIHub:RDD2022 ≈ 44.9%:55.1%로 균형이 맞고, AIHub 정상(맨홀·보수 포트홀) 17,755장 및 AIHub Test 4,236장을 확보. 번들 크기도 5.45 GB(`.tar`, 비압축)로 Drive 배포에 적합.

## D02 (2026-12-10): Doc Memory CLI 기반 연구 문서·결과 관리 체계 도입

- **배경**: `runs/`는 `.pth` 가중치 때문에 Git 제외되어 있어 여러 연구 PC에서 실험 결과를 취합하고 가설·결정 맥락을 추적할 공유 체계가 필요했음.
- **결정**: `context_management` 기반 로컬 문서 메모리(`scripts/*.cjs`, `doc-memory.config.json`, `docs/`)와 경량 실험 적재 도구(`scripts/record_run.py` -> `docs/research/runs/`, `docs/research/results.csv`)를 도입. 가중치(`.pth`)와 원본 데이터(`data/`)는 Git 제외를 유지.

## D03 (2026-12-10): 9개 Pretrained 모델 비교 구조 확정 (4대 아키텍처 + Swin/DINOv2 + ViT 심화)

- **배경**: 최종 발표·보고서 핵심 질문("포트홀 vs 일반 도로 이진 분류에서 어떤 모델이 가장 좋은 성능을 내는가?")을 ViT 중심으로 검증하며, RTX 3060 연구 PC 2대 가용 자원에 맞춰 체계적 비교가 필요함.
- **결정**:
  1. **모든 비교 모델은 사전학습(pretrained) 가중치를 전제로 함**(`pretrained=True` 고정).
  2. 공통 출력 헤드(`LayerNorm -> Dropout -> Linear(D, 2)`) 위에서 3단계 9개 실험 구성([EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)):
     - Part 1 (4대 아키텍처): `VGG16-BN`, `ResNet-50`, `MLP-Mixer-B/16`, `ViT-B/16`
     - Part 2 (ViT 3대 변형, ~86M Base급): `ViT-B/16`, `Swin-B`, `DINOv2-B/14`
     - Part 3 (ViT 심화): `Linear Probe(0)` / `Last-4` / `Full FT` + `384px` 고해상도
- **후속 결정 필요**: 공통 학습 전략(스케줄러·차등 LR·증강·손실·Early Stopping) 확정 예정.

## D04 (2026-12-10): 학습 전략 및 Part 4 (BBox 1.5~6× 대칭 크롭 아블레이션) 확정

- **결정**:
  1. **고정 LR** (스케줄러 없음), **`AdamW(wd=0.01)`**, **`GradClip(1.0)`**, **`Label Smoothing=0.0`**, **`AMP=bf16`**.
  2. **표준 `CrossEntropyLoss()` (`L1`)** + `val` 기반 최적 임계값 `t*` 탐색.
  3. **기본 `15 epochs`**, **Early Stopping 폐기** (매 에폭 `best.pth` + 10분 간격 `last.pth`), **유효 배치 크기 `32` 고정** (`384px` OOM 시에만 `bs=16 × grad_accum=2`).
  4. Part 1~3(Exp 1~9)은 `roadcls_stage2.tar` 그대로 일반 안전 증강(`0.85~1.0` 크롭 + Flip + ColorJitter)으로 공정 비교하고, **Part 4 (Exp 10)**를 별도 단계로 추가하여 **BBox 1.5~6× 대칭 크롭(train 전용, `data/bboxes.json`) 유무의 순효과**를 동일 `val`/`test`에서 직접 검증.

## D05 (2026-12-10): Part 4 BBox 1.5~6× 대칭 크롭 상세 설계 확정 (`M1` + `E1`)

- **결정**:
  1. **적용 방식 (`M1`)**: `data/bboxes.json` 추출 + `train` 로딩 시 온라인 확률 `p=0.5` 적용 (`roadcls_stage2.tar` 및 `dataset_id` 불변).
  2. **기하학 규칙**: `scale=(1.5, 6.0)`, 선택 bbox 100% 포함 보장, `min_crop_px=64`, `aspect_ratio=(0.85, 1.18)`, 다중 포트홀 무작위 1개 선택.
  3. **Normal 대칭 크롭**: AIHub `Manhole`/`Filled pothole` bbox 1.5~6×, RDD2022 `D00/D10/D20` bbox 1.5~6×, RDD2022 일반 노면은 `train` 포트홀 크기 분포 + 도로 하단(`y: 0.35~0.95`) 1.5~6×. `val`/`test`는 100% 원본 전체 프레임.
  4. **비교군 (`E1`)**: `Without BBox Crop` (`A1`) vs `With Symmetric BBox Crop` (`p=0.5` + `A1`) 2군 비교.

## D06 (2026-12-10): 평가 기준(전체 통합 F1 단일 기준) 및 주제별 Subplot·XAI 시각화 확정

- **결정**:
  1. **유일한 평가·모델 선정 기준**: AIHub + RDD2022 **전체 통합 F1 (`positive=pothole`)**. `best.pth`는 `val` 전체 F1 최대(동점 시 `val_loss` 최소)로 선택.
  2. **보조 지표 역할 분리**: PR-AUC, ROC-AUC, 출처별 지표, 맨홀/보수/크랙·면적구간·7개국 슬라이스, 효율성(`ms/img`, 파라미터), 통계적 신뢰도(부트스트랩 95% CI, McNemar 검정)는 **모두 측정·저장하여 그래프 시각화에만 활용**하고 모델 선정 평가 기준으로는 사용하지 않음.
  3. **시각화 방식**: 모든 그래프는 **주제별 다중 Subplot Figure로 묶어 이미지 파일로 저장**.
  4. **XAI 범위 확장**: ViT 계열은 **Attention Map + Attention Weight**, CNN 계열은 **Grad-CAM + Kernel Filter Map**(커널 가중치 및 레이어 필터/활성화 맵)을 시각화.
  5. **증강·Part 4 최종 확인**: Part 1~3 공통 일반 증강은 `A1`(`RandomResizedCrop 0.85~1.0` + HFlip + ColorJitter), Part 4(`Exp 10`)는 `M1`+`E1` 제안안 확정.

## D07 (2026-12-10): LR 스케줄러 도입 및 파인튜닝 공통 초기 LR 통일 (`D04`의 LR 정책 개정)

- **배경**: `D04`의 "스케줄러 없는 모델별 차등 고정 LR"은 모델별 적정 대역 선택에 대한 공정성 질문이 나올 수 있고, Warmup 없이 고정 LR로 DINOv2·Swin을 학습할 때 초반 불안정 위험이 있음.
- **결정**:
  1. 전 실험에 **`Linear Warmup (1 epoch) + Cosine Annealing (eta_min=1e-6)`** 스케줄러를 공통 적용.
  2. **모든 파인튜닝 실험(`Exp 2~10`: VGG16-BN, ResNet-50, MLP-Mixer-B/16, ViT-B/16 Last-4/Full/384/BBox, Swin-B, DINOv2-B/14)**의 초기 LR을 **`3e-5`로 완전 통일**.
  3. 백본이 완전 동결되어 선형 헤드(1.5K)만 학습하는 **`Exp 1 (Linear Probe)`만 예외적으로 `1e-3`** 적용 (동일 Warmup + Cosine).
- **근거**: 6개 백본 비교 시 아키텍처 간 LR 편향을 제거해 공정성을 극대화하면서, 1-epoch Warmup으로 DINOv2·ViT·Swin 초반 붕괴를 방지하고 15 epochs(약 2만 step) 동안 CNN까지 안정적으로 수렴 가능.

## D08 (2026-12-10): 11개 주제별 통합 Subplot 시각화 및 6모델 통합 XAI 확정

- **결정**:
  1. 기존 5개 시각화 세트에 **데이터셋 EDA(세트 6), 확률 보정·예측 분포(세트 7), 6백본 특징 공간 `t-SNE/UMAP`(세트 8), 모델 간 오답 겹침·McNemar·상호 보완성(세트 9), 환경·포트홀 크기 민감도(세트 10), 동일 이미지 6모델 XAI 한 줄 비교 + 학습 동역학(세트 11)**을 추가하여 총 11개 주제별 통합 Subplot으로 저장.
  2. XAI는 CNN 2종(`VGG16-BN`, `ResNet-50`)뿐 아니라 **비-CNN 4종(`MLP-Mixer-B/16`, `ViT-B/16`, `Swin-B`, `DINOv2-B/14`) 전체**에 공간 시선(Grad-CAM / Patch·Token Grad-CAM / Attention Rollout / Window·CLS Attention)과 내부 가중치·필터(초기 Conv·Patch Embedding RGB 필터, Kernel/Activation Filter Map, Token-Mixing MLP 가중치, Attention Weight 12 heads, Mean Attention Distance)를 적용.
  3. 모든 추가 지표·통계 검정은 **시각화·해석 전용**이며, 모델 선정 평가 기준은 `D06`의 **전체 통합 F1 단일 기준**을 유지.

## D09 (2026-12-10): 3계층 Dataset 구조(`CombinedRoadDataset`) 및 XAI 고정 앵커 샘플 채택

- **배경**: 학습 시에는 AIHub + RDD2022를 단일 로더로 일괄 추출하면서도, 시각화·오분류·XAI 분석 시에는 출처별 개별 접근 및 6개 모델 간 완전히 동일한 테스트 이미지 비교가 필요함.
- **결정**:
  1. `CombinedRoadDataset`이 내부에 출처별 `ManifestDataset`(`.aihub`, `.rdd`, 확장 가능한 `.datasets[source]`)을 보유하고, 학습 시 통합 `Dataset`/`EpochSampler` 인터페이스를 유지하며, 분석 시 `.make_loader(source=...)`·`.get_by_path()`·`.subset_by_paths()`를 제공([IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)).
  2. XAI 및 6모델 한 줄 비교(세트 4·11)는 `test` split에서 결정론적으로 선정해 저장한 `viz_anchors.json` 경로 목록을 `subset_by_paths()`로 로드해 모든 모델이 동일 이미지에 가중치를 중첩하도록 고정.
  3. 직접 촬영 사진(~700장) 통합은 구현 범위에서 보류([U04](../state/open-items.md))하고, `CombinedRoadDataset`이 추후 신규 출처를 자연스럽게 수용하도록 확장 구조만 유지.

## D10 (2026-12-11): DS-02 `bboxes.json` 번들 편입 및 직접 촬영 사진 외부 OOD 평가 채택

- **배경**:
  1. `roadcls_stage2.tar`를 복원한 타 연구 PC에는 원본 AIHub/RDD 라벨 아카이브가 없으므로, `bboxes.json`을 번들에 함께 포함하면 `--import-dataset` 한 번으로 Part 4(`Exp 10`)까지 바로 실행 가능함.
  2. 직접 촬영·추가 데이터(`학교.zip` 64장 스마트폰 세로 우천 노면 + `data.zip` 381장 한국 블랙박스 도심 도로)는 `학교.zip`의 종횡비(`3:4` EXIF 회전 6)·보행자 시점·우천 반사로 인해 DS-02와 도메인 차이가 크며, 62,951장에 단순 합산(0.1%) 시 가중치 희석 및 기존 벤치마크 오염 우려가 있음.
- **결정**:
  1. **번들 편입**: `scripts/extract_bboxes.py`가 `data/bboxes.json` 생성 시 `checksums.sha256`을 자동 갱신하고, `roadcls/bundle.py`(`export_bundle`/`import_bundle`)가 `bboxes.json`을 `roadcls_stage2.tar`에 자동 포함·SHA-256 검증·복원하도록 확장 (`dataset_id` 불변).
  2. **직접 촬영 데이터 활용 (`U04` 방향 확정)**: 본 실험 10종은 DS-02(`62,951장`) 그대로 학습하고, 직접 촬영 사진은 라벨을 부여한 **외부 현장 OOD 테스트셋**으로 10개 모델을 일괄 평가한다. DS-02 전체 통합 F1과 현장 OOD 평가 점수를 비교한 뒤, 도메인 갭이 확인되면 후속 실험(세로 사진 크롭 추론 보정 또는 소량 도메인 적응 파인튜닝) 진행 여부를 결정한다.

## D11 (2026-12-11): Part 5 추가 실험 — Segmentation/Detection 백본 → 이진 분류기 전이 (Exp 11~13)

- **배경**: EDA(`fig06`)에서 AIHub 포트홀 면적 중앙값이 `0.0039`(이미지 0.4%)로 매우 작음을 확인. 국소 경계·다중 스케일 특징에 특화된 Segmentation/Detection 아키텍처의 세그멘테이션 헤드를 `CommonHead`로 교체해 파인튜닝할 때 일반 분류 백본 대비 성능 이점이 있는지 검증할 필요가 있음.
- **결정**: 기존 `D03`~`D08` 동일 조건(DS-02, `CommonHead`, `15 epochs`, `1ep Warmup + Cosine (min 1e-6)`, `lr=3e-5`, `bs=32`, `A1` 증강, 전체 통합 F1 단일 기준) 아래 3개 실험 추가:
  1. **`Exp 11` (`unet_resnet50_full`)**: `ResNet-50(IMAGENET1K_V2)` Encoder + 4-stage Skip Decoder → 세그멘테이션 `1×1 Conv` 제거 → `GAP(128)` → `CommonHead` (`Exp 5 ResNet-50`과 동일 사전학습 가중치로 순수 U-Net 디코더·스킵 연결 효과 통제 비교).
  2. **`Exp 12` (`deeplabv3_resnet50_full`)**: `torchvision` COCO-Seg 사전학습 `DeepLabV3-ResNet50` Backbone + ASPP → `1×1 Conv` 제거 → `GAP(256)` → `CommonHead` (`44,065 % 32 == 1` 말미 배치용 `ASPPPooling` BN eval 가드 포함).
  3. **`Exp 13` (`yolo11m_seg_full`)**: `ultralytics` COCO Instance Segmentation 사전학습 `yolo11m-seg.pt` Backbone + FPN/PANet Neck → `Segment` 헤드 제거 → `P3/P4/P5` 3스케일 `GAP` 결합 → `CommonHead` (`[0, 1]` 정규화 매칭).

## D12 (2026-12-12): 2차 실험(Phase 2: 실환경 OOD 일반화 개선) 범위 확정 — 상위 3백본 · Stage 2A + 2B

- **배경**: 1차 13모델 탐색 및 외부 현장 OOD 평가(`images/`, n=93) 결과, 내부분포(DS-02) 최고 `0.8527` 대비 고정 `t=0.5` OOD 최고 `0.6747`(캠퍼스 우천 도로 최고 `0.500`)로 유의미한 도메인 갭이 확인되었으며, 원인이 ① 15에폭 과신/캘리브레이션 시프트, ② 원거리–근접 스케일 시프트, ③ 카메라·우천 질감 과적합 3축으로 규명됨([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)).
- **결정**:
  1. **대상 백본 3종 압축**: 1차 탐색 상위 3종 — **`Swin-B`**(DS-02 1위·OOD ROC-AUC 1위), **`ViT-B/16 384px`**(고정 `t=0.5` OOD 1위·DS-02 2위), **`YOLO11m-seg`**(효율 파레토 1위·캠퍼스 F1 1위)만 2차 실험 대상으로 선별.
  2. **Stage 2A (무학습 보정·추론 최적화)**: DS-02 Val 기반 **Temperature Scaling**, **Multi-Scale TTA**, **상보 앙상블**(`Swin-B + ViT-384` / `Swin-B + YOLO11m-seg`)을 먼저 검증.
  3. **Stage 2B (Zero-Shot OOD 강건 학습 + WiSE-FT)**: **DS-02만 사용해 학습**하며 ① 혼합 멀티스케일 크롭(`p_bbox_crop` + 다양한 종횡비 `RandomResizedCrop`), ② 도메인 무작위화 증강(`ColorJitter`/블러/기울기·원근/`RandomErasing`) + `Label Smoothing`, ③ 사전학습 보존(`WiSE-FT` 가중치 보간 / LLRD)을 검증.
  4. **Stage 2C 기각 및 평가셋 동결**: 외부 근접 데이터 추가·현장 소량 적응(Stage 2C)은 기각하고, `images/` 93장은 2차에서도 학습에 일절 사용하지 않는 **완전 미노출 Zero-Shot OOD 벤치마크**로 동결.
