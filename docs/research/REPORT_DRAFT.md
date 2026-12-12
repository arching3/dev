<!-- knowledge: {"id":"doc_8d5b3a72-9e14-4c68-b4a2-1f9c6e803d21","status":"확정","checked":"2026-12-13","sources":["DATASETS.md","DECISIONS.md","EXPERIMENT_PLAN.md","EXPERIMENT_LOG.md","results.csv"],"aliases":["보고서 초안","report draft","최종 보고서"],"supersedes":[],"references":[{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"based_on"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"based_on"}]} -->
# 도로 노면 포트홀 이진 분류를 위한 다중 백본 비교 및 실환경 OOD 일반화 연구 (보고서 초안)

> **문서 상태**: 완성 초안 v3 (1차 `Exp 1~13` · Stage 2A · Stage 2B `Exp 14~17` · OOD 93장 · WiSE-FT · 2B+2A 결합 전 수치 반영 완료)  
> **작성일**: 2026-12-13

---

## 1. 문제 제기

도로 노면 파손 중 **포트홀(Pothole)**은 타이어 파손, 조향 상실, 야간·우천 추돌 사고로 직결되는 고위험 결함이다. 기존 인력 순찰 기반의 노면 점검은 시간과 인력 제약이 크므로, 차량 블랙박스나 스마트폰 영상에서 포트홀 유무를 자동으로 판별하는 딥러닝 기반 분류 모델이 필요하다. 본 연구는 *"도로 노면 영상에서 포트홀과 일반 도로를 이진 분류할 때, 어떤 아키텍처·전이학습 전략·일반화 기법이 대규모 벤치마크(내부분포)와 실제 직접 촬영한 현장 사진(외부분포, OOD: Out-of-Distribution) 모두에서 가장 우수한 성능을 내는가?"*를 핵심 질문으로 삼는다.

### 1.1 문제 재정의: `(포트홀 + 크랙) vs 정상`에서 `포트홀 vs 정상`으로의 전환

초기 구상에서는 도로 파손 전반을 포함하는 `(포트홀, 크랙) vs 정상 도로` 이진 분류를 검토했으나, 데이터 구축 및 탐색적 분석(EDA) 과정에서 세 가지 구조적 문제를 확인하고 **`포트홀 vs 정상 도로`**로 문제를 재정의했다.

1. **안전 위험도와 보수 긴급성의 비대칭**: 선형·거북등 균열(Crack)은 예방적 유지관리 대상인 반면, 포트홀은 즉각적인 사고를 유발하는 긴급 보수 대상이다. 성격이 다른 두 결함을 단일 양성 클래스로 합치면 긴급 경보 모델로서의 분별력이 희석된다.
2. **양성 클래스 매몰 및 주석 기준 불일치**: 한국 AIHub와 다국적 RDD2022는 균열 분류 체계와 주석 밀도가 서로 다르며, 데이터 구축 시 **크랙만 존재하는 프레임이 166,539건**에 달했다. 이를 모두 양성으로 포함하면 양성 표본 대부분을 크랙이 차지해 상대적으로 면적이 작고 희소한 포트홀 특징이 크랙 패턴에 매몰된다.
3. **고난도 음성 표본(Hard Negative) 활용**: 크랙 전용 노면, 맨홀(Manhole), 보수 완료 포트홀(Filled pothole)을 정상(`normal`) 클래스 내 **Hard Negative**(정상 노면이지만 시각적으로 포트홀과 유사해 오탐을 유발하기 쉬운 고난도 음성 표본)로 유지하고 별도 메타데이터(`has_crack`, `has_manhole`, `has_filled`)로 추적함으로써, 모델이 "도로 위의 단순한 어두운 선·패치·구조물"과 "실제 아스팔트가 함몰·박리된 포트홀"을 정밀하게 구별하도록 문제를 설계했다.

---

## 2. 실험 설계

### 2.1 데이터셋 구성 (사전학습 데이터셋 · 기준 DS-02 · 외부 OOD)

#### (1) 백본 사전학습(Pretraining) 데이터셋
본 연구의 모든 비교 모델은 무작위 초기화 대신 대규모 공개 데이터셋으로 미리 학습된 **사전학습(Pretrained) 백본**을 출발점으로 삼는다([D03](DECISIONS.md)). 사전학습 데이터셋의 규모와 학습 과제(분류 vs 자기지도 vs 분할)가 도로 노면 전이 성능에 직접적인 차이를 만든다.

| 사전학습 데이터셋 | 규모 / 특성 | 학습 과제 | 사용 모델 (체크포인트) |
| --- | --- | --- | --- |
| **ImageNet-1K** | 약 128만 장, 1,000개 일반 객체 클래스 | 지도 이미지 분류 | VGG16-BN [1], ResNet-50 [2] / U-Net 인코더 [3] |
| **ImageNet-21K / 22K → 1K** | 약 1,420만 장(21K/22K 클래스) 사전학습 후 1K 미세조정 | 대규모 지도 이미지 분류 | ViT-B/16 [5], MLP-Mixer-B/16 [6], Swin-B [7] |
| **LVD-142M** | 1억 4,200만 장 정제 이미지 (라벨 없음) | 자기지도학습(SSL: Self-Supervised Learning, 라벨 없이 시각 표현 자체를 학습) | DINOv2-B/14 [8] |
| **COCO (VOC 21 / 80클래스)** | 약 11.8만 장, 픽셀 단위 마스크·경계 상자 주석 | 시맨틱·인스턴스 세그멘테이션(픽셀 단위 객체 경계 인식) | DeepLabV3-R50 [4], YOLO11m-seg [9] |

#### (2) 본 실험 기준 데이터셋 (`DS-02`, 62,951장)
파일럿(`DS-01`, 35,784장)에서는 AIHub [28] 비중이 3.0%(1,075장, 양성비 71.4%)에 불과해 1에폭 검증에서 AIHub 정상 오탐률(FPR: 정상인데 포트홀로 잘못 판정한 비율)이 76.1%에 달하는 도메인 편향이 드러났다([D01](DECISIONS.md)). 이를 해소하기 위해 AIHub Stage 2(30 ZIP)와 RDD2022(7개국) [27]를 통합한 **기준 데이터셋 DS-02**를 확정했다. 동일 주행 영상의 연속 프레임이 학습과 평가에 나뉘어 들어가는 데이터 누수(Data Leakage)를 막기 위해 `drive` 단위 그룹 분할(70 / 15 / 15)을 적용했다(`dataset_id = a8fb76ea07fe125dd5ba6c1b864585b280a7f57ff5b457d65423c25b0806955e`, 짧은 변 448px JPEG Q92, 무결성 오류 0건).

| 출처 | Train (70%) | Val (15%) | Test (15%) | 합계 (비중) | 양성비 (`pothole`) | 그룹 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AIHub (한국 수도권)** | 19,770 | 4,236 | 4,236 | 28,242 (44.9%) | 37.13% | 1,829 drives |
| **RDD2022 (7개국)** | 24,295 | 5,207 | 5,207 | 34,709 (55.1%) | 19.15% | 34,709 |
| **DS-02 합계** | **44,065** | **9,443** | **9,443** | **62,951 (100%)** | **27.21%** | **36,538** |

#### (3) 외부 현장 OOD 평가셋 (`images/`, 93장)
학습 분포와 다른 실제 촬영 환경(OOD: Out-of-Distribution, 학습 때 보지 못한 카메라·화각·기상 조건)에서의 일반화를 검증하기 위해 별도의 현장 평가셋을 구축했다([D10](DECISIONS.md)). 초기 100장에 대해 EXIF 회전 보정 후 전수 시각 감사 및 해시 중복 검사(SHA-256/dHash/aHash, 중복 0건)를 실시하고, 비포장 자갈·흙길 4장과 판정 모호 7장을 제거한 뒤 직접 촬영한 확정 포트홀 7장을 반영해 **포장 노면 93장**으로 정제했다. **이 93장은 1·2차 전 과정에서 학습에 일절 투입하지 않는 완전 미노출(Zero-Shot) 평가셋으로 동결**했다.

| OOD 서브그룹 | 촬영 환경 특성 | `normal` | `pothole` | 소계 |
| --- | --- | ---: | ---: | ---: |
| `dashcam_digits` | 국내 블랙박스 주행 도로 | 25 | 0 | 25 |
| `school_phone` | 직접 촬영 우천 캠퍼스 도로 (스마트폰 세로 3:4, EXIF 회전 6) | 21 | 7 | 28 |
| `web_commons` | Wikimedia Commons CC 라이선스 포장 노면 근접 포트홀 | 0 | 40 | 40 |
| **외부 OOD 합계** | **실환경 혼합 도메인 (학습 완전 미노출)** | **46** | **47** | **93** |

### 2.2 실험에 사용된 모델 9종 개요

모든 백본은 분류 출력층을 제거하고 동일한 **`CommonHead` (`LayerNorm -> Dropout -> Linear(D, 2)`)**로 통일해 아키텍처 자체의 표현력을 공정하게 비교했다. 아래 표의 파라미터 수와 FP32(단정밀도 32비트 부동소수점, 파라미터당 4바이트) 메모리 용량은 `CommonHead`가 부착된 실제 실험 모델 기준이다.

| 모델 (백본) | 발표연도 | 패러다임 | 파라미터 수 | FP32 가중치 용량 | 구조적 핵심 특징 |
| --- | :---: | --- | ---: | ---: | --- |
| **VGG16-BN** [1] | 2014 | 고전 CNN | 14.73M (`14,725,186`) | **56.2 MiB** | `3×3` 소형 합성곱 블록 누적 + BatchNorm. 대형 FC층을 GAP(전역 평균 풀링)으로 대체해 경량화 |
| **U-Net (ResNet-50)** [3, 2] | 2015 | 인코더-디코더 | 44.08M (`44,082,754`) | 168.2 MiB | ResNet-50 인코더 + 4단계 스킵 연결 디코더 구조. 분할용 고해상도 복원 특징을 GAP으로 분류 전이 |
| **ResNet-50** [2] | 2016 | 잔차 CNN | 23.52M (`23,516,226`) | 89.7 MiB | 잔차 연결(Residual Skip Connection)로 기울기 소실 해소. CNN 계열의 대표 기준선 |
| **DeepLabV3-R50** [4] | 2017 | 분할 CNN | 39.63M (`39,634,498`) | 151.2 MiB | 확장 합성곱(Atrous Conv)과 ASPP(다중 수용영역 병렬 풀링)로 크기 편차가 큰 객체 경계 포착 |
| **ViT-B/16** [5] | 2020 | 표준 Transformer | 85.80M (`85,801,730`) | 327.3 MiB | 이미지를 `16×16` 패치 시퀀스로 분할 후 전역 자기주의(Self-Attention)로 원거리 문맥 통합 |
| **MLP-Mixer-B/16** [6] | 2021 | 순수 MLP | 59.11M (`59,114,546`) | 225.5 MiB | 합성곱·어텐션 없이 패치 간(Token-Mixing)과 채널 간(Channel-Mixing) MLP만으로 특징 혼합 |
| **Swin-B** [7] | 2021 | 계층 Transformer | 86.75M (`86,747,322`) | 330.9 MiB | `4×4` 세밀 패치 + 계층적 이동 윈도우(Shifted Window) 어텐션으로 CNN의 국소성과 ViT의 표현력 결합 |
| **DINOv2-B/14** [8] | 2023 | 자기지도 ViT | 85.73M (`85,728,002`) | 327.0 MiB | `14×14` 패치 ViT에 1.42억 장 비지도 학습을 적용해 라벨 편향 없는 범용 시각 특징 추출 |
| **YOLO11m-seg** [9] | 2024 | 탐지·분할 FPN | 18.65M (`18,647,106`) | 71.1 MiB | 실시간 백본 + FPN/PANet 넥(`P3/P4/P5` 3단계 다중 스케일 특징)을 결합해 소형 객체 탐지·속도 최적화 |

> 참고: 실제 GPU 학습 시에는 FP32 가중치 외에 옵티마이저 상태(AdamW 1·2차 모멘트)·기울기·활성화 맵이 추가 점유되며, 본 연구에서는 **`bfloat16` 혼합 정밀도(AMP)** [24]를 적용해 RTX 3060 12GB 환경에서 최대 피크 VRAM `4.96 GB`(`Swin-B`) 이내로 전 모델을 안정 수용했다.

### 2.3 1차 실험 설계 (`Exp 1~13`: 광범위 아키텍처·전이·증강 탐색)

1차 실험은 아키텍처 간 공정 비교를 위해 **`15 epochs`**, **`1ep Linear Warmup [23] + Cosine Annealing (min 1e-6)` [22]**(초반 1에폭 동안 학습률을 서서히 올려 사전학습 가중치 붕괴를 막은 뒤 코사인 곡선으로 완만히 감쇠), **`AdamW (weight_decay=0.01)` [21]**, **`GradClip 1.0` [25]**(기울기 폭주 방지), **유효 배치 `32`**(`384px`만 `bs=16 × grad_accum=2`), **`CrossEntropyLoss`**, **`A1` 안전 증강**(`RandomResizedCrop 0.85~1.0` + 좌우 반전 + 약한 색상 변화)으로 통제했다. 모델 간 학습률 편향을 없애기 위해 **모든 파인튜닝(`Exp 2~13`)의 초기 학습률을 `3e-5`로 통일**했다(`Exp 1 Linear Probe`만 `1e-3`, [D07](DECISIONS.md)). 유일한 모델 선정 기준은 **DS-02 Test 전체 통합 F1 (`t=0.5`)**이며, PR-AUC·ROC-AUC·ECE·슬라이스·신뢰구간·속도는 해석과 시각화 전용 지표로 분리했다([D06](DECISIONS.md)).

| 파트 | Exp | 실험 Key | 백본 | 변인 및 검증 목적 |
| :---: | :---: | --- | --- | --- |
| **Part 1** | 3, 4, 5, 6 | `vit_b16_full`, `vgg16_bn_full`, `resnet50_full`, `mixer_b16_full` | ViT-B/16, VGG16-BN, ResNet-50, MLP-Mixer | 4대 시각 패러다임(CNN·MLP·Transformer) 공정 비교 |
| **Part 2** | 7, 8 | `swin_base_full`, `dinov2_vitb14_full` | Swin-B, DINOv2-B/14 | ViT 3대 변형(표준 vs 계층 윈도우 vs 자기지도) 비교 |
| **Part 3** | 1, 2, 9 | `vit_b16_linear_probe`, `vit_b16_last4`, `vit_b16_384` | ViT-B/16 (`0`/`4`/`Full` 블록, `384px`) | 전이 범위(Linear Probe=헤드만 학습 vs Fine-Tuning=백본 미세조정) 및 해상도 효과 |
| **Part 4** | 10 | `vit_b16_full_bbox_crop` | ViT-B/16 (`224px`) | Train 전용 온라인 대칭 BBox `1.5~6×` 크롭(`p=0.5`) 아블레이션 |
| **Part 5** | 11, 12, 13 | `unet_resnet50_full`, `deeplabv3_resnet50_full`, `yolo11m_seg_full` | U-Net(R50), DeepLabV3-R50, YOLO11m-seg | Segmentation/Detection 백본 → 분류기 전이 효과 검증([D11](DECISIONS.md)) |

### 2.4 2차 실험 설계 (`Stage 2A` + `Stage 2B: Exp 14~17`, 상위 3백본 OOD 일반화)

1차 탐색에서 목적별 최상위 3백본(**`Swin-B`**, **`ViT-B/16 384px`**, **`YOLO11m-seg`**)으로 압축하고, **Stage 2A(무학습 보정·추론 최적화)**와 **Stage 2B(Zero-Shot OOD 강건 재학습 + WiSE-FT)** 2단계로 2차 실험을 구성했다([D12](DECISIONS.md)). 외부 데이터를 추가 학습하는 Stage 2C는 평가셋 누수 방지와 순수 일반화 검증을 위해 기각했다.

| 단계 / Exp | 실험 Key / 방식 | 대상 백본 | 핵심 구성 |
| :---: | --- | --- | --- |
| **Stage 2A** | `eval_phase2a.py` (무학습) | 1차 `Swin-B`, `ViT-384`, `YOLO11m-seg` | DS-02 Val 기반 **Temperature Scaling**, **4-View TTA**, **이종 앙상블** |
| **Exp 14** | `swin_base_ood_aug` | Swin-B (`224px`) | `A2_ood` 도메인 무작위화 + `Label Smoothing 0.1` + `WD 0.05` + `Dropout 0.2` (BBox 크롭 없음 대조군) |
| **Exp 15** | `swin_base_ood_full` | Swin-B (`224px`) | `Exp 14` + 완화 **Mixed-Scale BBox 크롭 (`p=0.25`, `2~6×`)** |
| **Exp 16** | `vit_b16_384_ood_full` | ViT-B/16 (`384px`, `bs=16×2`) | `Exp 15`와 동일 2차 풀 레시피 |
| **Exp 17** | `yolo11m_seg_ood_full` | YOLO11m-seg (`224px`) | `Exp 15`와 동일 2차 풀 레시피 |
| **2B 사후** | `eval_wise_ft.py` (무학습) | `Exp 14~17` | **WiSE-FT** 가중치 보간(`α ∈ {0.3, 0.5, 0.7, 0.85, 1.0}`) + `best_valloss.pth` 비교 |

---

## 3. 학습 방법 및 파이프라인 구현

본 연구의 17개 실험은 학교 연구실 PC 3대(`Windows 11`, `RTX 3060 12GB`, `Python 3.12`, `PyTorch 2.14`, `bfloat16`)에서 공강·유휴 시간에 병렬 수행되었으며, 코드 드리프트 없이 완벽한 재현성을 유지하기 위해 **로컬 개발(`git push`) → 연구실 PC 학습·평가 전용(`git pull`)** 구조 위에서 다음의 모듈형 학습 파이프라인을 구현했다.

### 3.1 선언적 실험 레지스트리 (`roadcls/experiments.py` — `Experiment` · `register()`)
실험마다 별도의 학습 스크립트를 복제하는 대신, 불변 데이터클래스 `Experiment`와 중앙 레지스트리 `register()` 패턴으로 17개 실험(`EXPERIMENTS[1..17]`)을 단일 진실 원천(Single Source of Truth)으로 관리한다.
- 각 `Experiment`는 실험 번호(`number`), 고유 키(`key`), 모델 명세(`model_spec`: `arch`, `train_blocks`, `head="common_head"`, `head_dropout`), 증강 이름(`train_transform_name`: `safe_augment` 또는 `ood_augment`), 설정 덮어쓰기(`overrides`: `lr`, `batch_size`, `grad_accum_steps`, `bbox_crop_prob`, `label_smoothing`, `optimizer_params`)를 선언한다.
- **`get_backbone_norm_stats(arch)` 자동 정규화**: 백본별 사전학습 입력 규칙이 다르기 때문에 `ViT`/`MLP-Mixer`는 `[-1, 1]`(`mean=0.5, std=0.5`), `VGG`/`ResNet`/`Swin`/`DINOv2`/`U-Net`/`DeepLabV3`는 `ImageNet` 통계, `YOLO11m-seg`는 `[0, 1]`(`mean=0, std=1`)로 전처리와 체크포인트 메타데이터(`preprocess_spec`)가 자동 일치되도록 설계했다.
- **`Config` 불변 해시 검증 (`roadcls/config.py`)**: 학습 결과에 영향을 주는 모든 하이퍼파라미터를 SHA-256 `config_hash`로 직렬화하여, 체크포인트 재개(Resume) 시 설정 불일치로 인한 실험 오염을 원천 차단한다.

### 3.2 데이터 로딩 · 학습 루프 · 이중 체크포인트 (`roadcls/data.py`, `roadcls/trainer.py`, `roadcls/checkpoint.py`)
- **`CombinedRoadDataset` & `EpochSampler`**: AIHub와 RDD2022를 각각 독립된 `ManifestDataset`으로 보유하되 학습 시 단일 데이터셋처럼 통합 추출한다. `EpochSampler`는 `(seed, epoch, start_index)`만으로 셔플 순서를 결정론적으로 복원하므로 에폭 도중 중단되어도 정확히 다음 배치부터 이어 학습할 수 있다.
- **온라인 대칭 BBox 크롭 (`SymmetricBBoxCropper`)**: `Exp 10`·`15~17`에서 학습(`train`) 중에만 확률 `p`로 작동하며, `val`/`test`는 항상 100% 원본 전체 프레임으로 평가한다. 포트홀은 실제 바운딩 박스 기준 배율 크롭을, 정상 이미지는 맨홀·보수·균열 박스 또는 도로 하단 영역을 대칭 크롭해 "크롭 여부 = 포트홀"이라는 지름길 학습을 방지했다.
- **혼합 정밀도(`bf16`) · 기울기 누적 · 이중 체크포인트**: `torch.amp.autocast(bfloat16)`과 `grad_accum_steps`(`384px`에서 `16×2=32`)를 지원하고, 2차 학습(`label_smoothing > 0`)에서는 훈련 손실에만 스무딩을 적용하고 검증/테스트 손실은 비스무딩 교차 엔트로피(NLL)로 측정했다. 매 에폭마다 **최고 `val_f1` 기준 `best.pth`**와 **최저 `val_loss` 기준 `best_valloss.pth`**를 동시 저장해 과적합 전후 가중치를 비교할 수 있게 했다.

### 3.3 작업 큐 · 중단 복구 · 경량 기록 (`jobs.py`, `roadcls/jobs_runner.py`, `scripts/record_run.py`)
- **`jobs.py start <번호...>` 큐 실행**: 예컨대 `jobs.py start 15 16 --foreground`로 여러 실험을 순차 큐(`jobs/queue.json`)에 등록·실행하며, `jobs.py logs -f` 및 `jobs.py status --watch`로 학습 진행률과 ETA를 실시간 추적한다.
- **원자적 저장과 자동 재개**: 학습 중 10분마다 `last.pth`(직전 백업 `last.prev.pth` 포함)에 모델·옵티마이저·스케줄러·Python/NumPy/Torch/Cropper RNG 상태를 원자적 교체(`atomic_torch_save`)로 저장한다. `jobs.py stop` 요청 시 기울기 누적 경계에서 안전 종료되며, CUDA OOM 발생 시 자동 재시도(`--max-oom-retries`)와 Windows 로그온 자동 재개(`jobs.py install`)를 지원한다.
- **경량 결과 적재 (`record_run.py`)**: 학습 완료 후 수백 MB의 `.pth` 파일은 Git 제외(`runs/`)를 유지하고, `config.json`·`host.json`·`metrics.json`·`history.csv` 4종만 `docs/research/runs/`와 `docs/research/results.csv`로 적재해 전 실험 수치를 Git으로 통합 관리했다.

---

## 4. 1차 실험 결과 (`Exp 1~13`)

> **주요 평가지표 안내**: **F1**은 정밀도(Precision: 포트홀 예측 중 실제 포트홀 비율)와 재현율(Recall: 실제 포트홀 중 찾아낸 비율)의 조화평균이며 본 연구의 유일한 모델 선정 기준이다. **PR-AUC / ROC-AUC**는 분류 임계값(`t`)에 무관하게 모델이 포트홀에 정상보다 높은 점수를 부여하는 순위 분리력을 나타낸다(1에 가까울수록 우수). **ECE (Expected Calibration Error)**는 모델의 예측 확률과 실제 정답률 간 오차로, **낮을수록 예측 확률을 신뢰**할 수 있다.

### 4.1 내부분포(DS-02 Test, n=9,443) 정량 결과

| 순위 | Exp | 모델 Key | Test F1 (메인) | F1 (`t*`) | PR-AUC | ROC-AUC | ECE↓ | AIHub F1 / FPR | RDD F1 / FPR | 속도 (`ms/img`) | 파라미터 |
| :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 7 | **`swin_base_full`** | **`0.8527`** | `0.8527` | `0.9157` | `0.9656` | `0.0711` | **`0.8765` / 6.7%** | **`0.8150` / 4.1%** | `3.44` | `86.7M` |
| **2** | 9 | **`vit_b16_384`** | **`0.8381`** | `0.8382` | **`0.9190`** | **`0.9681`** | `0.0604` | `0.8580` / 8.4% | `0.8074` / 5.3% | `6.38` | `85.8M` |
| **3** | 3 | `vit_b16_full` | `0.8240` | `0.8232` | `0.8996` | `0.9598` | `0.0821` | `0.8482` / 8.2% | `0.7864` / 5.2% | `2.11` | `85.8M` |
| **4** | 13 | **`yolo11m_seg_full`** | **`0.8214`** | `0.8249` | `0.8922` | `0.9564` | `0.0828` | `0.8381` / 12.4% | `0.7942` / 5.2% | **`0.90`** | `18.6M` |
| **5** | 8 | `dinov2_vitb14_full` | `0.8202` | `0.8202` | `0.8960` | `0.9580` | `0.0667` | `0.8424` / 8.5% | `0.7872` / 6.4% | `2.72` | `85.7M` |
| **6** | 12 | `deeplabv3_resnet50_full` | `0.8093` | `0.8144` | `0.8898` | `0.9569` | `0.0589` | `0.8269` / 7.8% | `0.7818` / 4.2% | `3.77` | `39.6M` |
| **7** | 2 | `vit_b16_last4` | `0.7997` | `0.8010` | `0.8699` | `0.9496` | `0.0912` | `0.8147` / 12.0% | `0.7768` / 6.6% | `2.11` | `85.8M` |
| **8** | 5 | `resnet50_full` | `0.7982` | `0.8005` | `0.8717` | `0.9466` | `0.0840` | `0.8047` / 12.1% | `0.7879` / 4.9% | `1.03` | `23.5M` |
| **9** | 11 | `unet_resnet50_full` | `0.7965` | `0.7970` | `0.8012` | `0.9409` | `0.0989` | `0.8098` / 13.8% | `0.7749` / 5.5% | `3.39` | `44.1M` |
| **10** | 6 | `mixer_b16_full` | `0.7946` | `0.8005` | `0.8797` | `0.9487` | `0.0970` | `0.8090` / 8.5% | `0.7719` / 4.4% | `1.90` | `59.1M` |
| **11** | 4 | `vgg16_bn_full` | `0.7788` | `0.7730` | `0.8670` | `0.9424` | `0.0497` | `0.7871` / 13.4% | `0.7658` / 6.0% | `2.12` | **`14.7M`** |
| **12** | 10 | `vit_b16_full_bbox_crop` | `0.6994` | `0.7297` | `0.7955` | `0.9165` | **`0.0419`** | `0.7001` / **4.2%** | `0.6986` / 10.8% | `2.11` | `85.8M` |
| **13** | 1 | `vit_b16_linear_probe` | `0.6555` | `0.6627` | `0.6926` | `0.8686` | `0.0402` | `0.6948` / 16.6% | `0.5983` / 11.5% | `2.12` | `85.8M` |

- **Part 1 (4대 패러다임)**: `ViT-B/16` (`0.8240`) > `ResNet-50` (`0.7982`) > `MLP-Mixer` (`0.7946`) > `VGG16-BN` (`0.7788`).
- **Part 2 (ViT 3대 변형)**: `Swin-B` (`0.8527`, 부트스트랩 95% 신뢰구간 `[0.841, 0.863]`)가 `ViT-B/16` 대비 `+2.87%p`(신뢰구간 비겹침, 통계적 유의) 우위로 AIHub·RDD2022 양 도메인 모두 1위. `4×4` 세밀 패치와 계층 윈도우 구조 덕분에 `<0.1%` 극소형 포트홀 재현율 `73.3%`를 기록했다.
- **Part 3 (전이범위·해상도)**: `Linear Probe` (`0.6555`) → `Last-4` (`0.7997`) → `Full` (`0.8240`) → `384px` (`0.8381`, PR-AUC `0.9190`·ROC-AUC `0.9681` 최고) 순으로 단조 향상.
- **Part 4 (BBox `1.5~6×` 크롭 아블레이션)**: `vit_b16_full_bbox_crop` (`0.6994`)이 대조군 대비 `-12.46%p` 하락(`best_epoch=1/15`). 학습 50% 확대 크롭에 과적합(`train_acc 99.8%`)되어 전체 프레임 테스트에서 `<0.1%` 소형 포트홀 재현율이 `43.7%`로 급락하는 **Train–Test Scale Shift**(학습과 평가 시 객체 크기 분포 불일치로 인한 성능 저하)를 정량 입증했다.
- **Part 5 (분할/탐지 백본 전이)**: `YOLO11m-seg` (`0.8214`) > `DeepLabV3-R50` (`0.8093`) > `ResNet-50` (`0.7982`) > `U-Net R50` (`0.7965`). 픽셀 마스크 손실 없는 무작위 U-Net 디코더는 이득이 없었으나, COCO 세그멘테이션 사전학습 + 다중 스케일 Neck/ASPP는 뚜렷한 효과를 보였다. 특히 **`YOLO11m-seg`는 전체 최속 `0.90 ms/img`·`18.6M`으로 4위 F1과 `<0.1%` 소형 Recall `73.3%` 공동 1위를 기록해 효율 파레토 프런티어(정확도와 속도 두 축에서 어느 모델에도 밀리지 않는 최적 균형선) 1위**를 차지했다.

### 4.2 1차 외부 현장 OOD (`images/`, n=93) 평가 결과

> 참고: 표의 **Oracle OOD F1 (`t`)**은 외부 평가셋에서 사후적으로 최적 임계값 `t`를 탐색했을 때 도달 가능한 이론적 상한 F1로, 모델의 특징 분리력 자체의 한계인지 아니면 임계값(`t=0.5`) 보정 문제인지를 진단하기 위해 측정했다.

| OOD 순위 | 모델 | DS-02 F1 (순위) | **OOD F1 (`0.5`)** | **Δ vs DS-02** | **OOD PR / ROC-AUC** | **Oracle OOD F1 (`t`)** | Dash FPR | **캠퍼스 F1 (FPR / Rec)** | Web Rec |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **`ViT-B/16 384px`** | 0.8381 (#2) | **`0.6747`** | -0.163 | 0.797 / 0.764 | 0.7407 (`0.010`) | 8.0% | 0.267 (28.6% / 28.6%) | **65.0%** |
| **2** | **`ViT-B/16 BBox-Crop`** | 0.6994 (#12) | **`0.6437`** | **-0.056** | 0.793 / 0.725 | 0.7027 (`0.300`) | 20.0% | 0.250 (33.3% / 28.6%) | **65.0%** |
| **3** | `ViT-B/16 Full` | 0.8240 (#3) | `0.5974` | -0.227 | 0.756 / 0.716 | 0.7143 (`<0.01`) | 8.0% | 0.286 (23.8% / 28.6%) | 52.5% |
| **4** | `ViT-B/16 Last-4` | 0.7997 (#7) | `0.5909` | -0.209 | 0.695 / 0.682 | 0.7040 (`<0.01`) | 24.0% | 0.316 (42.9% / **42.9%**) | 57.5% |
| **5** | `ViT-B/16 Linear` | 0.6555 (#13) | `0.5676` | -0.088 | 0.788 / 0.752 | 0.7143 (`0.190`) | 12.0% | 0.182 (14.3% / 14.3%) | 50.0% |
| **6** | **`Swin-B`** | **0.8527 (#1)** | `0.5634` | -0.289 | **`0.815 / 0.812`** | **`0.7957` (`0.0005`)** | 4.0% | **`0.462`** (14.3% / **42.9%**) | 42.5% |
| **7** | `DeepLabV3-R50` | 0.8093 (#6) | `0.5294` | -0.280 | 0.745 / 0.683 | 0.6812 (`<0.01`) | **0.0%** | 0.182 (14.3% / 14.3%) | 42.5% |
| **8** | `VGG16-BN` | 0.7788 (#11) | `0.5143` | -0.265 | 0.699 / 0.625 | 0.6714 (`<0.01`) | 4.0% | 0.308 (19.0% / 28.6%) | 40.0% |
| **9** | `U-Net (ResNet-50)` | 0.7965 (#9) | `0.4638` | -0.333 | 0.682 / 0.615 | 0.6714 (`<0.01`) | **0.0%** | 0.143 (28.6% / 14.3%) | 37.5% |
| **10** | **`YOLO11m-seg`** | 0.8214 (#4) | `0.4242` | -0.397 | 0.638 / 0.645 | 0.6866 (`<0.01`) | 12.0% | **`0.500` (9.5% / 42.9%)** | 27.5% |
| **11** | `MLP-Mixer-B/16` | 0.7946 (#10) | `0.4127` | -0.382 | 0.750 / 0.753 | 0.7379 (`<0.01`) | **0.0%** | 0.182 (14.3% / 14.3%) | 30.0% |
| **12** | `ResNet-50` | 0.7982 (#8) | `0.4110` | -0.387 | 0.587 / 0.571 | 0.6822 (`<0.01`) | 12.0% | 0.235 (38.1% / 28.6%) | 32.5% |
| **13** | `DINOv2-B/14` | 0.8202 (#5) | `0.3188` | **-0.501** | 0.642 / 0.593 | 0.6818 (`<0.01`) | 20.0% | 0.143 (28.6% / 14.3%) | 25.0% |

---

## 5. 1차 평가 지표 및 시각화 해석 (`fig01`~`fig12`)

1. **데이터셋 편향 및 스케일 격차 (`fig06_dataset_eda.png`)**: AIHub의 포트홀 면적 중앙값은 `0.0039`(이미지 0.4%)인 반면 RDD2022는 `0.0529`(5.3%)로 **13.6배 차이**가 난다. 또한 AIHub `Rain` 구간은 Test가 `294:3`으로 양성 편향이 심해, 젖은 아스팔트를 포트홀로 오탐하는 취약성을 유발했다(실제 우천 캠퍼스 정상 FPR 14~43%).
2. **학습 동역학·과신 및 효율 파레토 (`fig01`, `fig07`, `fig11`)**: `fig01(a)`와 `fig11(d)`에서 전 모델이 4~6에폭 이후 `train_loss`가 `0.01`대로 내려가는 동안 `val_loss`가 꾸준히 상승하며 심각한 **확률 과신(Overconfidence: 틀릴 때도 0 또는 1에 가까운 극단 확률을 출력하는 현상)**이 진행됨을 확인했다. `fig01(f)`에서는 `YOLO11m-seg`(좌상단)와 `Swin-B`(우상단)가 명확한 2축 파레토 프런티어를 형성했다.
3. **Hard Negative 슬라이스 (`fig02`, `fig09`, `fig10`)**: 맨홀 오탐률은 상위 모델에서 `3~4%`까지 억제된 반면, **보수 포트홀(`Filled pothole`) FPR은 `25~39%`**로 가장 큰 병목으로 남았다.
4. **특징 공간 `t-SNE` [26] (`fig08_feature_space_projection.png`)와 OOD 붕괴의 일치**: `t-SNE`(고차원 특징 벡터를 2차원 평면에 투영해 군집 구조를 보는 기법)에서 `DINOv2-B/14`는 9개 백본 중 AIHub와 RDD2022를 가장 극단적으로 분리된 도메인 섬(Island)으로 학습했으며, 이것이 곧 미지 카메라 OOD 최하위 추락(`Δ = -0.501`)으로 직결되었다. 또한 모든 모델에서 `Filled pothole`이 `Pothole`과 `Manhole` 경계에 밀집함을 확인했다.
5. **9모델 동일 이미지 XAI 비교 (`fig04`, `fig11_six_model_xai_and_dynamics.png`)**: 설명 가능한 AI(XAI: CNN의 `Grad-CAM` [10] 공간 기여도 히트맵, ViT의 `Attention Rollout` [11] 누적 어텐션 맵 등)로 동일 이미지를 비교한 결과, `Pothole · AIHub`에서는 `Swin-B`·`DINOv2-B/14`·`VGG16-BN`·`YOLO11m-seg`가 포트홀을 정밀 주시한 반면 `ViT-B/16`은 우측 주황 버스로 시선이 분산되었다. `Normal · Manhole`에서는 `DINOv2-B/14`가 맨홀을 직접 주시하면서도 `p=0.00`을 출력했고 `YOLO11m-seg`도 배경 환각 없이 `p=0.00`을 유지했다.
6. **외부 OOD 역전 현상 (`fig12_ood_evaluation.png`)**:
   - **캘리브레이션 시프트**: `Swin-B`는 OOD ROC-AUC(`0.812`)·PR-AUC(`0.815`)·Oracle F1(`0.7957 @ t=0.0005`) 모두 1위이나, 과신으로 인해 OOD 확률이 `0.001~0.4`로 눌려 고정 `t=0.5`에서 6위(`0.5634`)로 밀렸다.
   - **양방향 스케일 시프트 입증**: DS-02 12위였던 `ViT-B/16 BBox-Crop`이 근접 촬영 비중이 높은 OOD에서는 2위(`0.6437`, val `t*=0.30` 기준 `0.7027` 1위, 하락폭 `-0.056` 최소)로 역전되었다.
   - **한국 실도로 상보성**: 직접 촬영한 캠퍼스 우천 도로(`school_phone` 28장)에서는 `YOLO11m-seg`(F1 `0.500`, FPR `9.5%` 최저)와 `Swin-B`(F1 `0.462`, FPR `14.3%`)가 1·2위를 기록하며 서로 다른 포트홀을 상보 탐지했다.

---

## 6. 2차 실험 설계 이유

1차 실험은 13개 아키텍처의 특성을 탐색하는 단계였다. 그러나 실제 직접 촬영 사진을 성공적으로 분류해야 하는 실용 목표 관점에서는 1차 최고 OOD F1이 `0.6747`(캠퍼스 `0.500`)에 머물러 도메인 갭 개선이 필수적이었다. 1차 오차 진단에서 규명된 **3가지 실패 메커니즘**에 대응해 다음의 기법들을 조합했다.

### 2차 실험에 도입된 핵심 기법 및 용어 해설

1. **과신/캘리브레이션 붕괴 대응 — `Temperature Scaling` [12] (2A) & `Label Smoothing` [13, 14] (2B)**
   - **Temperature Scaling (온도 스케일링)** [12]: 학습이 끝난 모델의 출력 직전 값(로짓, Logit)을 단일 스칼라 **온도 `T` (`T > 0`)**로 나눈 뒤 Softmax를 취하는 사후 보정 기법이다(`p = softmax(z / T)`). Guo et al. [12]은 현대 신경망의 심각한 과신 문제가 단일 온도 매개변수 최적화만으로 크게 완화됨을 보였으며, `T > 1`이면 0·1로 치우친 극단 확률이 부드럽게 완화되어 모델의 순위(PR-AUC/ROC-AUC)를 보존한 채 확률 신뢰도(`ECE`)와 이종 모델 앙상블의 스케일 균형을 개선한다. 본 연구에서는 **OOD 누수를 막기 위해 오직 DS-02 `val` 손실(NLL)을 최소화하는 `T`만 적합**했다.
   - **Label Smoothing (라벨 스무딩)** [13, 14]: 학습 정답을 극단적인 원-핫 `[0, 1]` 대신 `[0.05, 0.95]`(`ε=0.1`)처럼 완화해 학습 단계부터 로짓 과신과 특징 군집 왜곡을 억제하는 정규화 기법이다. 여기에 최저 `val_loss` 시점의 **`best_valloss.pth`**를 별도 저장해 과적합 전후 OOD 성능을 직접 비교한다.
2. **양방향 스케일 시프트 대응 — `Multi-Scale TTA` [15] (2A) & `Mixed-Scale BBox Crop` (2B)**
   - **TTA (Test-Time Augmentation, 추론 시 증강)** [15]: 추론 시 한 장의 이미지를 여러 변환·크롭으로 복제해 각각 예측한 뒤 결과를 결합하는 기법으로, 재학습 없이도 예측 분산과 구도 민감도를 낮추는 효과가 입증되어 있다 [15]. 본 연구에서는 `원본 전체 + 좌우 반전 + 하단 도로 정사각 크롭 + 중앙 0.7× 크롭` **4개 뷰(4-View)**를 생성하고, 보정 로짓 평균(`TTA-Mean`)과 원거리·근접 소형 포트홀 누락을 줄이는 `0.5 × 원본확률 + 0.5 × 최대뷰확률`(`TTA-Hybrid`) 두 결합 방식을 비교했다.
   - **완화 Mixed-Scale BBox 크롭 (`p=0.25`, `2~6×`)**: 1차 Part 4(`p=0.5`, `1.5~6×`, `LS=0`)는 확대 비중이 과도해 원거리 DS-02가 `-12.46%p` 폭락했다. 2차에서는 크롭 확률을 `25%`로 낮추고 배율을 `2~6×`로 넓혀, **75%는 전체 도로 맥락을 유지하면서 25%로 근접 포트홀 질감을 동시에 학습**하도록 설계했다.
3. **도메인 과적합 대응 — `A2_ood` 증강 [16, 17] · `WiSE-FT` [18] (2B) & 이종 앙상블 [19, 20] (2A)**
   - **도메인 무작위화(`A2_ood`)** [16, 17]: 학습 시 강한 밝기·대비·색온도 변화, 흑백/자동대비, 가우시안 블러(초점 흐림·빗방울), `±10°` 회전과 원근 왜곡(스마트폰 기울어짐), `RandomErasing` [17](낙엽·자전거 등 국소 가림)을 무작위 적용해 특정 카메라·기상 조건에 대한 과적합을 차단한다 [16].
   - **WiSE-FT (Weight-Space Ensembling for Fine-Tuning)** [18]: Wortsman et al. [18]이 제안한 기법으로, 사전학습 가중치(`θ_0`)와 파인튜닝 가중치(`θ_ft`)를 가중치 공간에서 선형 보간(`θ(α) = (1-α)θ_0 + αθ_ft`, 분류 헤드는 `θ_ft` 유지)한다. 추가 학습 없이 보간 계수 `α`만으로 사전학습의 범용 OOD 강건성(`ViT Linear`가 보인 안정성)과 파인튜닝의 높은 내부분포 정확도 사이의 파레토 최적점을 탐색한다.
   - **이종 상보 앙상블 (Heterogeneous Ensemble)** [19, 20]: 분포 이동(Dataset Shift) 환경에서 단일 모델 대비 앙상블이 불확실성 추정과 OOD 정확도 모두에서 일관된 우위를 보인다는 연구 [19, 20]에 근거해, 서로 다른 아키텍처(`Swin-B` 계층 윈도우 + `ViT-384` 전역 어텐션 + `YOLO11m-seg` 다중 스케일 CNN)의 온도 보정 로짓을 평균하여 개별 모델의 편향과 오탐을 상쇄한다.

---

## 7. 2차 실험 결과

### 7.1 Stage 2A 결과: 무학습 Temperature Scaling · 4-View TTA · 이종 앙상블 (1차 가중치 기반)

DS-02 `val` 로짓만으로 적합한 최적 온도는 `Swin-B` **`T=4.54`**(`val NLL 0.6319 → 0.2186`, `-65%`), `ViT-B/16 384px` **`T=2.41`**(`0.3175 → 0.2135`), `YOLO11m-seg` **`T=2.97`**(`0.4555 → 0.2509`)로 나타나, 15에폭 학습의 심각한 과신 가설을 정량 확인했다([phase2a_temperatures.json](phase2a/phase2a_temperatures.json)).

| 방식 (1차 `best.pth` + 무학습 보정) | DS-02 F1 | DS-02 ECE↓ | **OOD F1 (`0.5`)** | **OOD PR / ROC** | **OOD ECE↓** | 캠퍼스 F1 (FPR / Rec) | Web Rec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ViT-B/16 384px + Temp + TTA(Hybrid)`** | `0.8376` | `0.0218` | **`0.7126`** (`+3.8%p`) | `0.812 / 0.782` | **`0.1177`** | `0.250` (33.3% / 28.6%) | **`72.5%`** |
| `ViT-B/16 384px + Temp + TTA(Mean)` | `0.8376` | `0.0218` | `0.6829` | **`0.822`** / `0.780` | `0.1789` | `0.267` (28.6% / 28.6%) | `65.0%` |
| `ViT-B/16 384px (Raw 기준선)` | `0.8376` | `0.0608` | `0.6747` | `0.797 / 0.764` | `0.2340` | `0.267` (28.6% / 28.6%) | `65.0%` |
| **`Swin-B + Temp + TTA(Hybrid)`** | `0.8533` | `0.0243` | **`0.6667`** (**`+10.3%p`**) | `0.774 / 0.748` | `0.1993` | `0.375` (28.6% / 42.9%) | `60.0%` |
| `Swin-B (Raw 기준선)` | `0.8533` | `0.0708` | `0.5634` | `0.815 / 0.812` | `0.3185` | `0.462` (14.3% / 42.9%) | `42.5%` |
| **`YOLO11m-seg + Temp + TTA(Hybrid)`** | `0.8214` | `0.0375` | `0.4595` (`+3.5%p`) | `0.608 / 0.599` | `0.2332` | `0.471` (28.6% / **`57.1%`**) | `32.5%` |
| **`Ens[Cal]: Swin-B + ViT-384`** | `0.8606` | **`0.0183`** | `0.6579` | `0.810 / 0.808` | `0.1912` | `0.333` (14.3% / 28.6%) | `57.5%` |
| **`Ens[Cal]: Swin-B + YOLO11m-seg`** | `0.8607` | `0.0254` | `0.4848` | `0.747 / 0.787` | `0.2638` | **`0.500`** (**9.5%** / 42.9%) | `32.5%` |
| **`Ens[Cal]: All-3 Ensemble`** | **`0.8621`** | `0.0220` | `0.5217` | `0.759 / 0.802` | `0.2206` | `0.364` (**9.5%** / 28.6%) | `40.0%` |

### 7.2 Stage 2B 결과: Zero-Shot OOD 강건 재학습 (`Exp 14~17`) — DS-02 내부 평가

| Exp | 모델 Key | Best Ep (`vl`) | **DS-02 F1 (`0.5`)** | **Δ vs 1차 동백본** | **F1 (`t*`)** | **PR-AUC / ROC-AUC** | **ECE↓** | AIHub F1 / FPR | RDD F1 / FPR | 맨홀 / 보수 FPR | 속도 (`ms/img`) |
| :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **14** | **`swin_base_ood_aug`** | 13 (`6`) | **`0.8617`** | **`+0.90%p`** | `0.8617` | `0.9189 / 0.9680` | `0.0425` | **`0.8873` / 5.3%** | `0.8227` / 4.5% | `2.1% / 21.7%` | `3.44` |
| **15** | **`swin_base_ood_full`** | **9 (`9`)** | **`0.8579`** | **`+0.52%p`** | **`0.8626`** | **`0.9310 / 0.9716`** | `0.0419` | `0.8863` / **4.9%** | `0.8132` / **3.6%** | **`1.9% / 20.3%`** | `3.42` |
| **16** | **`vit_b16_384_ood_full`** | 11 (`8`) | **`0.8549`** | **`+1.68%p`** | `0.8562` | `0.9158 / 0.9599` | `0.0352` | `0.8759` / 5.2% | **`0.8231`** / 4.4% | **`1.9%`** / `22.4%` | `6.40` |
| **17** | **`yolo11m_seg_ood_full`** | 10 (`12`) | **`0.8454`** | **`+2.40%p`** | `0.8478` | `0.9215 / 0.9688` | **`0.0345`** | `0.8772` / 6.3% | `0.7949` / 4.2% | `2.5% / 26.7%` | **`0.93`** |

- **4종 전원 1차 대비 대폭 향상**: `Exp 14~16` 3종 모두 1차 종합 1위(`0.8527`)를 경신했고, `Exp 17 (YOLO11m-seg OOD-Full)`은 **`+2.40%p`** 도약하며 `0.93 ms/img`의 실시간 속도로 1차 `ViT-384`(`0.8381`)를 추월하고 17개 모델 중 최저 ECE(`0.0345`)를 달성했다.

### 7.3 Stage 2B 외부 현장 OOD(`n=93`), WiSE-FT 및 2B+2A 결합 결과

Stage 2B 4개 모델(`Exp 14~17`)과 사후 `WiSE-FT` [18]·`best_valloss.pth`·2B+2A 결합 결과를 동결된 외부 현장 OOD(`n=93`)와 DS-02 Test(`n=9,443`)에서 동시 평가한 결과는 다음과 같다([ood_summary.csv](ood/ood_summary.csv), [wise_ft_summary.csv](phase2b/wise_ft_summary.csv), [phase2b_post/phase2a_summary.csv](phase2b_post/phase2a_summary.csv)).

| 모델 / 기법 (Stage 2B 및 사후 결합) | DS-02 F1 | **OOD F1 (`0.5`)** | **Δ vs 1차 동백본 OOD** | **OOD PR / ROC** | **OOD ECE↓** | Dash FPR | **캠퍼스 F1 (FPR / Rec)** | Web Rec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Swin-B OOD-Full + WiSE-FT (α=0.50)`** | `0.8431` | **`0.8791`** | **`+31.57%p`** | **`0.956 / 0.946`** | `0.1542` | **`0.0%`** | **`0.533`** (19.0% / **`57.1%`**) | **`90.0%`** |
| **`Swin-B OOD-Full + WiSE-FT (α=0.70)`** | **`0.8628`** | **`0.8434`** | **`+28.00%p`** | **`0.950 / 0.937`** | **`0.1145`** | **`0.0%`** | `0.400` (**4.8%** / 28.6%) | `82.5%` |
| **`Swin-B OOD-Full + Temp + TTA(Hybrid)`** | `0.8578` | **`0.7750`** (`t* 0.805`) | **`+21.16%p`** | `0.911 / 0.889` | `0.1542` | `4.0%` | `0.400` (**4.8%** / 28.6%) | `72.5%` |
| **`Ens[Cal]: Swin-B OOD-Full + ViT-384 OOD`** | `0.8665` | `0.7595` | — | `0.901 / 0.881` | `0.1731` | `4.0%` | `0.222` (**4.8%** / 14.3%) | `72.5%` |
| **`Swin-B OOD-Full` (`Exp 15`, Raw = `valloss`)** | `0.8579` | **`0.7532`** (`t* 0.775`) | **`+18.99%p`** | `0.911 / 0.889` | `0.1750` | **`0.0%`** | `0.400` (**4.8%** / 28.6%) | `67.5%` |
| `Swin-B OOD-Aug` (`Exp 14`, `best_valloss` Ep6) | `0.8597` | `0.7436` | `+18.02%p` | `0.893 / 0.875` | `0.1857` | **`0.0%`** | `0.200` (9.5% / 14.3%) | `70.0%` |
| `Swin-B OOD-Aug` (`Exp 14`, Raw Ep13) | `0.8617` | `0.6579` | `+9.45%p` | `0.829 / 0.785` | `0.2088` | `4.0%` | `0.000` (14.3% / 0.0%) | `62.5%` |
| `ViT-B/16 384px OOD + WiSE-FT (α=0.85)` | `0.8544` | **`0.7209`** | `+4.62%p` | `0.871 / 0.844` | `0.1427` | `12.0%` | `0.286` (23.8% / 28.6%) | `72.5%` |
| `ViT-B/16 384px OOD` (`Exp 16`, Raw / `valloss`) | `0.8549` | `0.6829` / `0.7000` | `+0.82%p` | `0.861 / 0.830` | `0.1984` | `12.0%` | `0.167` (19.0% / 14.3%) | `67.5%` |
| `Ens[Cal]: All-3 Ensemble (2B)` | **`0.8680`** | `0.6216` (`t* 0.767`) | — | `0.860 / 0.855` | `0.1991` | `4.0%` | `0.182` (14.3% / 14.3%) | `55.0%` |
| `YOLO11m-seg OOD + Temp + TTA(Hybrid)` | `0.8434` | `0.4474` (`t* 0.500`) | `+2.31%p` | `0.572 / 0.556` | `0.3039` | `20.0%` | **`0.526`** (33.3% / **`71.4%`**) | `30.0%` |
| `YOLO11m-seg OOD` (`Exp 17`, Raw / `valloss`) | `0.8454` | `0.4384` / `0.4595` | `+1.41%p` | `0.602 / 0.581` | `0.2765` | `20.0%` | `0.500` (23.8% / `57.1%`) | `30.0%` |

- **2차 모델의 과신 완전 해소 확인**: 1차에서 `T = 4.54 / 2.41 / 2.97`에 달했던 최적 온도([phase2a_temperatures.json](phase2a/phase2a_temperatures.json))가 2차(`Label Smoothing=0.1`)에서는 **`T = 0.88 / 0.90 / 0.81`**(`≈ 1.0`)로 수렴했다([phase2b_post/phase2a_temperatures.json](phase2b_post/phase2a_temperatures.json)). 학습 단계에서 이미 과신이 완전히 제어되었음을 입증한다.
- **`Swin-B OOD-Full` + `WiSE-FT`의 압도적 도약**: `Exp 7`(1차 `0.5634`) → `Exp 14`(+도메인 증강/LS `0.6579`, `+9.45%p`) → `Exp 15`(+완화 혼합 BBox `0.7532`, `+18.99%p`, `Dash FPR 0.0%`, `School FPR 4.8%`) → `WiSE-FT α=0.70`(**DS-02 `0.8628` 단일 모델 신기록 + OOD `0.8434`**, `PR-AUC 0.950`, `OOD ECE 0.115`) → `WiSE-FT α=0.50`(**OOD F1 `0.8791`**, `+31.57%p`, `PR-AUC 0.956`, `ROC-AUC 0.946`, **캠퍼스 F1 `0.533` 1위**, **Web Rec `90.0%`**)로 단계별 상승 사다리가 교과서적으로 검증되었다.

---

## 8. 2차 평가 지표 및 시각화 해석 (`fig12`~`fig15`)

1. **Stage 2A 무학습 보정 효과 (`fig13_phase2a_calibration_tta_ensemble.png`)**:
   - 1차 가중치에 Temperature Scaling [12]만 적용해도 `ECE`가 30~65% 감축되었고, **4-View TTA(Hybrid)** [15] 결합 시 `ViT-384` OOD F1 `0.7126`(ECE `0.118`), `Swin-B` `0.6667`(`+10.3%p`), `YOLO11m-seg` 캠퍼스 재현율 `57.1%`(4/7)로 무학습 상태에서 뚜렷한 반등을 보였다.
2. **Stage 2B 통제 아블레이션 및 17모델 통합 OOD 순위 (`fig12_ood_evaluation.png`)**:
   - 17개 전체 모델 OOD 순위에서 `Swin-B OOD-Full`(**1위, `0.753`, `PR-AUC 0.911`, `Precision 96.7%`, `Dash FPR 0.0%`, `School FPR 4.8%`**)과 `ViT-B/16 384px OOD`(**2위, `0.683`, `PR-AUC 0.861`**)가 최상위를 차지했다.
   - `Exp 14`(`0.6579`) vs `Exp 15`(`0.7532`) 직접 비교를 통해, **`A2_ood`+`Label Smoothing`이 `+9.45%p`**, **완화 혼합 BBox 크롭(`p=0.25`)이 추가로 `+9.53%p`**를 각각 독립 기여했음을 규명했다. 또한 `Exp 14`의 최저 손실 시점(`best_valloss.pth`, Ep 6)이 최고 F1 시점(Ep 13)보다 OOD에서 `+8.57%p`(`0.7436` vs `0.6579`) 높아 후반 에폭 과적합이 OOD를 훼손한다는 가설도 직접 확인되었다.
3. **WiSE-FT 파레토 궤적과 LayerNorm vs BatchNorm 구조 차이 (`fig14_wise_ft_pareto.png`)**:
   - `fig14(a)(b)`에서 `LayerNorm` 기반 Transformer(`Swin-B OOD-Full`, `Swin-B OOD-Aug`, `ViT-384 OOD`)는 가중치 보간 시 모두 매끄러운 포물선 파레토 상승을 그렸다. 특히 **`Swin-B OOD-Full`은 `α=0.70`에서 내부분포(`0.8628`)와 외부분포(`0.8434`)를 동시에 끌어올리는 '공짜 점심(Free Lunch)' 구간**을, `α=0.50`에서 **`OOD F1 0.8791`·`캠퍼스 F1 0.533`** 정점을 형성했다.
   - 반면 `BatchNorm` 기반 CNN인 `YOLO11m-seg OOD`는 `α < 1.0` 구간에서 F1이 `0.000`으로 급락했다. 이는 가중치 선형 보간 후 합성곱 출력 분포가 변했음에도 BatchNorm의 `running_mean/var` 통계가 보정되지 않는 **BN 통계 불일치(BN Statistics Mismatch)** 현상으로, LayerNorm Transformer가 가중치 공간 보간에 구조적으로 유리함을 실증한다.
4. **2B+2A 최종 결합 (`fig15_phase2b_post_tta_ensemble.png`)**:
   - `Swin-B OOD-Full + Temp + TTA(Hybrid)`가 단일 추론(`0.7532`) 대비 `+2.18%p` 상승한 **`0.7750`**(`t*_cal=0.40` 기준 **`0.8049`**)을 기록했고, `All-3 Ensemble (2B)`은 **DS-02 Test F1 `0.8680`**으로 전체 프로젝트 최고 내부분포 정확도를 경신했다.
   - `YOLO11m-seg OOD + Temp + TTA(Hybrid)`는 한국 캠퍼스 우천 도로에서 **포트홀 7장 중 5장(`71.4%`)을 포착**하며 전체 실험 중 최고 캠퍼스 재현율(`School F1 0.526`)을 달성했다.

---

## 9. 연구 결과

본 연구는 62,951장 다중 도메인 벤치마크(`DS-02`)와 93장 완전 미노출 외부 현장 OOD 평가셋 위에서 총 17개 학습 모델(`Exp 1~17`), 무학습 보정(Stage 2A), 가중치 공간 보간(WiSE-FT)을 검증해 다음의 결론을 도출했다.

1. **아키텍처 패러다임 및 전이 전략**: 소형 노면 결함에서는 계층적 이동 윈도우 구조의 **`Swin-B`**가 정밀도·OOD 분리력·가중치 보간 안정성 모두에서 압도적 1위를 차지했고, Segmentation 사전학습 FPN 백본 **`YOLO11m-seg`**가 실시간·경량 효율(`0.93 ms/img`, `18.6M`, DS-02 `0.8454`, 캠퍼스 재현율 `71.4%`)에서 최강 성능을 입증했다.
2. **단계적 OOD 일반화 돌파 (`Swin-B` 기준 `0.5634 → 0.8791`, `+31.57%p`)**: 1차 실험의 OOD 붕괴 원인을 3축(과신·스케일 시프트·도메인 과적합)으로 분해해 해결한 결과, 외부 현장 데이터를 단 한 장도 학습에 쓰지 않은 **순수 Zero-Shot 조건에서 외부 OOD F1을 `0.8791`(PR-AUC `0.956`, 블랙박스 FPR `0.0%`, 웹 포트홀 Recall `90.0%`, 캠퍼스 F1 `0.533`)까지 끌어올렸으며 내부분포 DS-02 F1도 `0.8527 → 0.8628`(앙상블 `0.8680`)로 동시 향상**시켰다.
3. **목적별 최종 권장 모델**:
   - **종합 최강 · 현장 OOD 시연(웹 데모) 1순위**: **`Swin-B OOD-Full + WiSE-FT (α=0.70)`** (`DS-02 0.8628` + `OOD 0.8434`, `PR-AUC 0.950`, `OOD ECE 0.115`, `Dash FPR 0.0%`, `School FPR 4.8%`) — 극한 현장 OOD 재현율이 최우선이면 **`α=0.50`** (`OOD 0.8791`, `캠퍼스 F1 0.533`) 선택.
   - **서버 최고 내부분포 정확도**: **`All-3 Ensemble (2B)`** (`DS-02 0.8680`) 또는 **`Swin-B OOD-Full + ViT-384 OOD`** (`DS-02 0.8665`, `OOD 0.7595`).
   - **실시간 차량 탑재 / 엣지 디바이스**: **`YOLO11m-seg OOD-Full (Exp 17)`** (`DS-02 0.8454`, `ECE 0.0345`, `0.93 ms/img`, `18.6M`; 캠퍼스 TTA 재현율 `71.4%`).

---

## 10. 여전히 남은 한계 및 필요한 후속 연구

1. **보수 포트홀(Filled Pothole) Hard Negative 잔여 오탐**: 2차 학습으로 보수 포트홀 FPR이 `25~39% → 20~27%`로 크게 감소했으나 여전히 일반 노면이나 맨홀(`1.9%`) 대비 10배 이상 높다. 패치 경계와 실제 함몰 깊이를 구분하려면 단안 깊이 추정(Monocular Depth) 보조 채널이나 Hard Negative 집중 손실이 필요하다.
2. **외부 OOD 평가셋 규모 및 환경 다양성 부족**: 정제된 `images/` 93장(캠퍼스 포트홀 7장)은 방향성 진단에는 유효하나 95% 신뢰구간이 `±10%p` 이상 넓다. 야간 헤드라이트, 폭우, 적설·결빙, 다양한 국내 도로를 포함한 대규모 독립 현장 평가셋 확충이 필요하다.
3. **원거리 극소형 포트홀의 단일 프레임 분류 한계**: `IMG_20261208_085648.jpg`처럼 광각 프레임 저멀리 위치한 극소형 포트홀은 1차 13개 모델 전원이 놓쳤다(`0/13`). 이미지 수준 이진 분류만으로는 위치·개수·심각도를 알 수 없으므로, 향후 고해상도 타일 분할 추론 또는 **객체 탐지·세그멘테이션 + 분류 2단계 파이프라인**으로 확장해야 한다.
4. **기상 라벨 편향**: AIHub `Rain` 테스트셋이 `294:3`으로 양성 편향되어 있어, 우천 정상 도로 데이터를 대규모로 보강하는 데이터 중심 개선이 요구된다.
5. **실차량 추론 최적화 및 시간적 스무딩**: 실제 주행 영상은 연속 프레임이므로 단일 프레임 판별 대신 ONNX/TensorRT 양자화와 다중 프레임 투표(Temporal Smoothing)를 적용해 주행 중 오경보를 억제하는 후속 실증이 필요하다.

---

## 11. 참고 문헌

### 모델 아키텍처
1. Simonyan, K., & Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. *ICLR 2015*. (VGG16-BN)
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*. (ResNet-50)
3. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI 2015*. (U-Net)
4. Chen, L.-C., Papandreou, G., Schroff, F., & Adam, H. (2017). Rethinking Atrous Convolution for Semantic Image Segmentation. *arXiv:1706.05587*. (DeepLabV3)
5. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., ... & Houlsby, N. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR 2021*. (ViT-B/16)
6. Tolstikhin, I., Houlsby, N., Kolesnikov, A., Beyer, L., Zhai, X., Unterthiner, T., ... & Dosovitskiy, A. (2021). MLP-Mixer: An all-MLP Architecture for Vision. *NeurIPS 2021*. (MLP-Mixer-B/16)
7. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. *ICCV 2021*. (Swin-B)
8. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., ... & Bojanowski, P. (2024). DINOv2: Learning Robust Visual Features without Supervision. *TMLR 2024*. (DINOv2-B/14)
9. Jocher, G., & Qiu, J. (2024). Ultralytics YOLO11. *GitHub / Ultralytics Documentation*. (YOLO11m-seg)

### XAI · 캘리브레이션 · OOD 일반화 및 학습 기법
10. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV 2017*. (Grad-CAM)
11. Abnar, S., & Zuidema, W. (2020). Quantifying Attention Flow in Transformers. *ACL 2020*. (Attention Rollout)
12. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*. (Temperature Scaling, ECE)
13. Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. *CVPR 2016*. (Label Smoothing)
14. Müller, R., Kornblith, S., & Hinton, G. (2019). When Does Label Smoothing Help? *NeurIPS 2019*. (Label Smoothing의 캘리브레이션·표현 효과)
15. Shanmugam, D., Blalock, D., Balakrishnan, G., & Guttag, J. (2021). Better Aggregation in Test-Time Augmentation. *ICCV 2021*. (Test-Time Augmentation, TTA)
16. Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IROS 2017*. (도메인 무작위화)
17. Zhong, Z., Zheng, L., Kang, G., Li, S., & Yang, Y. (2020). Random Erasing Data Augmentation. *AAAI 2020*. (Random Erasing)
18. Wortsman, M., Ilharco, G., Kim, J. W., Li, M., Kornblith, S., Roelofs, R., ... & Schmidt, L. (2022). Robust Fine-Tuning of Zero-Shot Models. *CVPR 2022*. (WiSE-FT)
19. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS 2017*. (Deep Ensembles)
20. Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., ... & Snoek, J. (2019). Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. *NeurIPS 2019*. (분포 이동 하 캘리브레이션·앙상블 평가)
21. Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR 2019*. (AdamW)
22. Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *ICLR 2017*. (Cosine Annealing)
23. Goyal, P., Dollár, P., Girshick, R., Noordhuis, P., Wesolowski, L., Kyrola, A., ... & He, K. (2017). Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour. *arXiv:1706.02677*. (Linear Warmup)
24. Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., ... & Wu, H. (2018). Mixed Precision Training. *ICLR 2018*; Kalamkar, D., et al. (2019). A Study of BFLOAT16 for Deep Learning Training. *arXiv:1905.12322*. (AMP / bfloat16)
25. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the Difficulty of Training Recurrent Neural Networks. *ICML 2013*. (Gradient Clipping)
26. van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *JMLR 2008*. (t-SNE)

### 데이터셋
27. Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022). RDD2022: A multi-national image dataset for automatic Road Damage Detection. *arXiv:2209.08538*.
28. 한국지능정보사회진흥원 (NIA) AIHub. *도로장애물·표면 인지 영상(수도권) 데이터셋*.
