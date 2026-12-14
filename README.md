<!-- knowledge: {"id":"doc_7a4e91c0-3b28-4f6a-9d12-5e8b3c41f209","status":"확정","checked":"2026-12-14","sources":["docs/research/REPORT_DRAFT.md","docs/research/EXPERIMENT_LOG.md","docs/research/results.csv","docs/workflows/demo-web.md"],"aliases":["README","프로젝트 개요","연구 총정리"],"supersedes":[],"references":[{"id":"doc_8d5b3a72-9e14-4c68-b4a2-1f9c6e803d21","relation":"based_on"},{"id":"doc_c3a92e1f-6b14-4d8a-9f31-7e82c41a50b2","relation":"links_to"},{"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","relation":"links_to"},{"id":"doc_f6df7308-029f-41e7-bd9b-5f26cd8cea12","relation":"links_to"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"based_on"},{"id":"doc_f6df7308-029f-41e7-bd9b-5f26cd8cea12","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"links_to"}]} -->
# RoadCls — 도로 노면 포트홀 이진 분류 다중 백본 비교 및 실환경 OOD 일반화 연구

차량 블랙박스 및 스마트폰 영상에서 **포트홀(Pothole)과 일반 도로(Normal)**를 자동 판별하기 위해 **9종 사전학습 비전 백본 · 17개 통제 실험(`Exp 1~17`) · 무학습 사후 보정(`Stage 2A`) · 가중치 공간 보간(`WiSE-FT`)**을 수행하고, 연구 결과를 실시간으로 검증할 수 있는 **FastAPI + React + XAI + ngrok 웹 시연 시스템**까지 구축한 연구 저장소입니다.

> **주요 문서 바로가기**  
> - 학술 논문 최종 PDF (KIIT 2단 양식, 14p): [docs/research/RoadCls_Paper.pdf](docs/research/RoadCls_Paper.pdf) ([Markdown 원고](docs/research/REPORT_DRAFT.md))  
> - 비전공자용 쉬운 해설서: [docs/research/PLAIN_GUIDE.md](docs/research/PLAIN_GUIDE.md)  
> - 전체 실험 로그 · 의사결정 · 집계표: [EXPERIMENT_LOG.md](docs/research/EXPERIMENT_LOG.md) · [DECISIONS.md](docs/research/DECISIONS.md) · [results.csv](docs/research/results.csv)  
> - 웹 시연 실행 안내: [docs/workflows/demo-web.md](docs/workflows/demo-web.md) · 문서 탐색 허브: [docs/INDEX.md](docs/INDEX.md)

---

## 핵심 성과 요약

| 항목 | 1차 기준선 (`Exp 1~13`) | 2차 일반화 최종 (`Stage 2A + 2B + WiSE-FT`) | 개선 폭 / 의의 |
| --- | ---: | ---: | --- |
| **내부분포 최고 단일 모델 (`DS-02 Test`, n=9,443)** | `Swin-B` **0.8527** | **`Swin-B OOD-Full + WiSE-FT (α=0.70)` `0.8628`** | **`+1.01%p`** (전 모델 2차 경신) |
| **내부분포 최고 앙상블 (`DS-02 Test`)** | — | **`All-3 Ensemble (2B)` `0.8680`** | 프로젝트 역대 최고 내부분포 F1 |
| **외부 현장 OOD 최고 (`images/`, n=93, Zero-Shot)** | `ViT-384` **0.6747** (`Swin-B` 0.5634) | **`Swin-B OOD-Full + WiSE-FT (α=0.50)` `0.8791`** | **외부 학습 0장으로 `+31.57%p`** (PR-AUC `0.956`, 블랙박스 FPR `0.0%`) |
| **내부·외부 동시 최적 균형 (시연 1순위)** | — | **`Swin-B OOD-Full + WiSE-FT (α=0.70)`** | **DS-02 `0.8628` + OOD `0.8434`** (`ECE 0.1145`, 캠퍼스 FPR `4.8%`) |
| **실시간·경량 파레토 1위 (엣지 탑재)** | `YOLO11m-seg` 0.8214 (`0.90 ms`) | **`YOLO11m-seg OOD-Full` `0.8454` (`0.93 ms`, `18.6M`)** | **`+2.40%p`**, 최저 ECE(`0.0345`), 캠퍼스 TTA 재현율 **`71.4%`** 1위 |

---

## 1. 문제 제기 및 문제 재정의

도로 노면의 **포트홀(Pothole)**은 타이어 파손, 조향 상실, 야간·우천 추돌 사고로 직결되는 고위험 결함입니다. 본 연구는 다음 두 질문에 정량적으로 답하는 것을 목표로 합니다.

1. 대규모 다중 도메인 벤치마크에서 어떤 시각 아키텍처(CNN · 순수 MLP · 표준/계층/자기지도 ViT · 세그멘테이션/탐지 백본)와 전이 전략이 정확도와 추론 속도 면에서 가장 우수한가?
2. 벤치마크 상위 모델이 실제 촬영 현장 사진(**외부분포, OOD: Out-of-Distribution**)에서 무너지는 구조적 원인은 무엇이며, 외부 데이터를 학습에 전혀 투입하지 않는 **순수 Zero-Shot 조건**에서 이를 어떻게 돌파할 수 있는가?

### `(포트홀 + 크랙) vs 정상` → `포트홀 vs 정상` 재정의 이유
초기에는 균열(Crack)을 포함한 파손 전반 분류를 검토했으나, 원시 데이터 분석 결과 세 가지 근거로 **`포트홀 vs 정상 도로`** 이진 분류로 재정의했습니다.
- **긴급성 비대칭**: 균열은 예방적 유지보수 대상이나, 포트홀은 즉각적인 사고를 유발하는 긴급 보수 대상입니다.
- **양성 클래스 매몰 방지**: 데이터 구축 시 **크랙만 존재하는 프레임이 `166,539`건**에 달해, 이를 양성으로 합치면 면적이 작고 희소한 포트홀 특징이 크랙 패턴에 매몰됩니다.
- **Hard Negative 활용**: 균열 전용 노면, 맨홀(`has_manhole`), 보수 완료 포트홀(`has_filled`)을 정상(`normal`) 클래스 내 고난도 음성 표본으로 유지·추적해 모델이 "어두운 얼룩·구조물"과 "실제 함몰 포트홀"을 정밀하게 변별하도록 설계했습니다.

---

## 2. 데이터셋 구축 과정

### 2.1 백본 사전학습(Pretraining) 데이터셋
모든 비교 모델은 무작위 초기화 대신 대규모 사전학습 백본을 출발점으로 사용했습니다.

| 사전학습 데이터셋 | 규모 및 특성 | 사전학습 과제 | 적용 백본 |
| --- | --- | --- | --- |
| **ImageNet-1K** | 약 128만 장, 1,000 클래스 | 지도 이미지 분류 | VGG16-BN, ResNet-50, U-Net 인코더 |
| **ImageNet-21K/22K → 1K** | 약 1,420만 장 사전학습 후 1K 미세조정 | 대규모 지도 이미지 분류 | ViT-B/16, MLP-Mixer-B/16, Swin-B |
| **LVD-142M** | 1억 4,200만 장 (비라벨) | 자기지도학습(SSL) | DINOv2-B/14 |
| **COCO (VOC 21 / 80)** | 약 11.8만 장, 픽셀 마스크·BBox | 시맨틱·인스턴스 세그멘테이션 | DeepLabV3-R50, YOLO11m-seg |

### 2.2 기준 벤치마크 (`DS-02`, 62,951장)
파일럿(`DS-01`, 35,784장)에서는 AIHub 비중이 3.0%에 불과해 AIHub 정상 오탐률(FPR)이 76.1%에 달하는 도메인 편향이 드러났습니다. 이를 해소하기 위해 AIHub Stage 2(30 ZIP)와 RDD2022(7개국)를 균형 통합하고, 동일 주행 영상의 프레임 누수(Data Leakage)를 막기 위해 `drive` 단위 그룹 분할(70 / 15 / 15)을 적용한 **`DS-02`**를 확정했습니다(`dataset_id = a8fb76ea...`, 짧은 변 448px JPEG Q92, 무결성 오류 0건).

| 데이터 출처 | Train (70%) | Val (15%) | Test (15%) | 합계 (비중) | 양성비 (`pothole`) | 독립 그룹 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AIHub (한국 수도권)** | 19,770 | 4,236 | 4,236 | 28,242 (44.9%) | 37.13% | 1,829 drives |
| **RDD2022 (7개국)** | 24,295 | 5,207 | 5,207 | 34,709 (55.1%) | 19.15% | 34,709 images |
| **DS-02 합계** | **44,065** | **9,443** | **9,443** | **62,951 (100%)** | **27.21%** | **36,538 groups** |

### 2.3 동결된 외부 현장 Zero-Shot OOD 평가셋 (`images/`, 93장)
실환경 일반화를 객관적으로 측정하기 위해 초기 100장을 EXIF 회전 보정 후 전수 시각 감사 및 해시 중복 검사(SHA-256/dHash/aHash, 중복 0건)를 거쳐 비포장 4장·모호 7장을 제거하고 직접 촬영한 확정 포트홀 7장을 반영해 **93장(`46 normal / 47 pothole`)으로 동결**했습니다. **이 93장은 1·2차 전 과정에서 학습에 단 한 장도 사용하지 않았습니다.**
- `dashcam_digits`: 국내 블랙박스 정상 도로 25장
- `school_phone`: 직접 촬영 우천 캠퍼스 도로 28장 (스마트폰 세로 3:4, 정상 21 / 포트홀 7)
- `web_commons`: Wikimedia Commons CC 포장 노면 근접 포트홀 40장
- *(웹 시연 갤러리에는 검증 완료 후 현장 촬영 이미지 17장 `IMG_9612~9642.JPG`를 추가해 총 110장 제공)*

---

## 3. 비교 모델 9종 및 실험 설계 과정

모든 백본은 분류 출력층을 제거하고 동일한 **`CommonHead` (`LayerNorm → Dropout → Linear(D, 2)`)**로 통일해 공정 비교했습니다.

| 모델 (백본) | 발표 연도 | 패러다임 | 파라미터 수 | FP32 용량 | 핵심 특징 |
| --- | :---: | --- | ---: | ---: | --- |
| **VGG16-BN** | 2014 | 고전 CNN | 14.73M | **56.2 MiB** | `3×3` 합성곱 블록 + BatchNorm, GAP 경량화 |
| **U-Net (ResNet-50)** | 2015 | 인코더-디코더 | 44.08M | 168.2 MiB | ResNet-50 인코더 + 4단계 스킵 디코더 특징 GAP 전이 |
| **ResNet-50** | 2016 | 잔차 CNN | 23.52M | 89.7 MiB | 잔차 연결 기반 CNN 표준 기준선 |
| **DeepLabV3-R50** | 2017 | 분할 CNN | 39.63M | 151.2 MiB | Atrous Conv + ASPP 다중 수용영역 풀링 |
| **ViT-B/16** | 2020 | 표준 Transformer | 85.80M | 327.3 MiB | `16×16` 패치 + 전역 Self-Attention |
| **MLP-Mixer-B/16** | 2021 | 순수 MLP | 59.11M | 225.5 MiB | Token-Mixing / Channel-Mixing MLP |
| **Swin-B** | 2021 | 계층 Transformer | 86.75M | 330.9 MiB | `4×4` 세밀 패치 + 계층적 Shifted Window Attention |
| **DINOv2-B/14** | 2023 | 자기지도 ViT | 85.73M | 327.0 MiB | 1.42억 장 비지도 사전학습 시각 특징 |
| **YOLO11m-seg** | 2024 | 탐지·분할 FPN | 18.65M | 71.1 MiB | 실시간 백본 + FPN/PANet 넥(`P3/P4/P5`) 다중 스케일 |

### 실험 흐름 (Phase 1 → Phase 2)
1. **1차 탐색 실험 (`Exp 1~13`)**: `15 epochs`, 유효 배치 `32`(`384px`만 `16×2`), `AdamW (wd=0.01)`, `1ep Linear Warmup + Cosine Annealing (min 1e-6)`, `GradClip 1.0`, `bfloat16` AMP, 파인튜닝 초기 학습률 **`3e-5` 통일**(`Exp 1 Linear Probe`만 `1e-3`), `A1` 안전 증강. 유일한 선정 기준은 **DS-02 Test 통합 F1 (`t=0.5`)**.
   - **Part 1 (`Exp 3~6`)**: 4대 시각 패러다임 (`ViT-B/16`, `VGG16-BN`, `ResNet-50`, `MLP-Mixer`)
   - **Part 2 (`Exp 7~8`)**: ViT 변형 (`Swin-B`, `DINOv2-B/14`)
   - **Part 3 (`Exp 1, 2, 9`)**: 전이 범위(`Linear` / `Last-4` / `Full`) 및 해상도(`384px`)
   - **Part 4 (`Exp 10`)**: Train 전용 온라인 대칭 BBox 크롭(`p=0.5`, `1.5~6×`) 아블레이션
   - **Part 5 (`Exp 11~13`)**: 세그멘테이션·탐지 백본 전이 (`U-Net`, `DeepLabV3`, `YOLO11m-seg`)
2. **2차 OOD 일반화 실험 (`Stage 2A` + `Stage 2B: Exp 14~17` + `WiSE-FT`)**: 상위 3종(`Swin-B`, `ViT-384`, `YOLO11m-seg`) 압축.
   - **Stage 2A (무학습)**: DS-02 Val 기반 **Temperature Scaling**, **4-View 다중 스케일 TTA** (`Mean`/`Hybrid`), **이종 앙상블**
   - **Stage 2B (Zero-Shot 재학습)**: `A2_ood` 도메인 무작위화 + `Label Smoothing 0.1` + `WD 0.05` + `Dropout 0.2` (`Exp 14` 대조군) + 완화 혼합 스케일 대칭 BBox 크롭(`p=0.25`, `2~6×`, `Exp 15~17`) + 이중 체크포인트(`best.pth` / `best_valloss.pth`)
   - **2B 사후**: **WiSE-FT** 가중치 공간 보간(`α ∈ {0.3, 0.5, 0.7, 0.85, 1.0}`) 및 2B+2A 결합

---

## 4. 1차 실험 결과 및 오차·XAI 진단 (`Exp 1~13`)

### 4.1 내부분포 (`DS-02 Test`, n=9,443) 및 외부 현장 OOD (`n=93`) 종합 비교

| DS-02 순위 | Exp | 모델 키 | **DS-02 F1** | PR / ROC-AUC | ECE↓ | 속도 (`ms`) | **OOD F1 (`0.5`)** | Δ vs DS-02 | OOD PR / ROC | Oracle OOD F1 | 캠퍼스 F1 (FPR/Rec) |
| :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 7 | **`swin_base_full`** | **`0.8527`** | 0.916 / 0.966 | 0.071 | 3.44 | `0.5634` (#6) | -0.289 | **`0.815 / 0.812`** | **`0.7957`** (`0.0005`) | 0.462 (14.3% / 42.9%) |
| **2** | 9 | **`vit_b16_384`** | **`0.8381`** | **0.919 / 0.968** | 0.060 | 6.38 | **`0.6747` (#1)** | -0.163 | 0.797 / 0.764 | 0.7407 (`0.010`) | 0.267 (28.6% / 28.6%) |
| **3** | 3 | `vit_b16_full` | `0.8240` | 0.900 / 0.960 | 0.082 | 2.11 | `0.5974` (#3) | -0.227 | 0.756 / 0.716 | 0.7143 (`<0.01`) | 0.286 (23.8% / 28.6%) |
| **4** | 13 | **`yolo11m_seg_full`** | **`0.8214`** | 0.892 / 0.956 | 0.083 | **`0.90`** | `0.4242` (#10) | -0.397 | 0.638 / 0.645 | 0.6866 (`<0.01`) | **`0.500` (9.5% / 42.9%)** |
| **5** | 8 | `dinov2_vitb14_full` | `0.8202` | 0.896 / 0.958 | 0.067 | 2.72 | `0.3188` (#13) | **-0.501** | 0.642 / 0.593 | 0.6818 (`<0.01`) | 0.143 (28.6% / 14.3%) |
| **6** | 12 | `deeplabv3_resnet50_full` | `0.8093` | 0.890 / 0.957 | 0.059 | 3.77 | `0.5294` (#7) | -0.280 | 0.745 / 0.683 | 0.6812 (`<0.01`) | 0.182 (14.3% / 14.3%) |
| **7** | 2 | `vit_b16_last4` | `0.7997` | 0.870 / 0.950 | 0.091 | 2.11 | `0.5909` (#4) | -0.209 | 0.695 / 0.682 | 0.7040 (`<0.01`) | 0.316 (42.9% / 42.9%) |
| **8** | 5 | `resnet50_full` | `0.7982` | 0.872 / 0.947 | 0.084 | 1.03 | `0.4110` (#12) | -0.387 | 0.587 / 0.571 | 0.6822 (`<0.01`) | 0.235 (38.1% / 28.6%) |
| **9** | 11 | `unet_resnet50_full` | `0.7965` | 0.801 / 0.941 | 0.099 | 3.39 | `0.4638` (#9) | -0.333 | 0.682 / 0.615 | 0.6714 (`<0.01`) | 0.143 (28.6% / 14.3%) |
| **10** | 6 | `mixer_b16_full` | `0.7946` | 0.880 / 0.949 | 0.097 | 1.90 | `0.4127` (#11) | -0.382 | 0.750 / 0.753 | 0.7379 (`<0.01`) | 0.182 (14.3% / 14.3%) |
| **11** | 4 | `vgg16_bn_full` | `0.7788` | 0.867 / 0.942 | 0.050 | 2.12 | `0.5143` (#8) | -0.265 | 0.699 / 0.625 | 0.6714 (`<0.01`) | 0.308 (19.0% / 28.6%) |
| **12** | 10 | `vit_b16_full_bbox_crop` | `0.6994` | 0.796 / 0.917 | 0.042 | 2.11 | **`0.6437` (#2)** | **-0.056** | 0.793 / 0.725 | 0.7027 (`0.300`) | 0.250 (33.3% / 28.6%) |
| **13** | 1 | `vit_b16_linear_probe` | `0.6555` | 0.693 / 0.869 | **0.040** | 2.12 | `0.5676` (#5) | -0.088 | 0.788 / 0.752 | 0.7143 (`0.190`) | 0.182 (14.3% / 14.3%) |

### 4.2 1차 오차 진단에서 규명한 3대 OOD 실패 원인
1. **확률 과신(Overconfidence) 및 캘리브레이션 붕괴**: 4~6에폭 이후 `train_loss`가 `0.01`대로 급락하며 `val_loss`가 반등했습니다. `Swin-B`는 OOD PR-AUC(`0.815`)·ROC-AUC(`0.812`)·Oracle F1(`0.7957 @ t=0.0005`) 모두 1위였으나, 과신으로 OOD 확률이 `0.001~0.4`로 눌려 고정 임계값(`t=0.5`)에서 6위(`0.5634`)로 밀려났습니다.
2. **양방향 스케일 시프트(Train–Test Scale Shift)**: AIHub 포트홀 면적 중앙값(`0.4%`)과 RDD2022(`5.3%`)는 **13.6배 차이**가 납니다. 50% 확대 크롭을 쓴 `Exp 10`은 DS-02에서 `-12.46%p` 하락(12위)했으나, 근접 비중이 높은 OOD에서는 **2위(`0.6437`, 하락폭 `-0.056` 최소)**로 역전되었습니다.
3. **도메인 과적합 및 기상 편향**: `t-SNE` 분석 결과 `DINOv2-B/14`는 AIHub와 RDD2022를 가장 극단적으로 분리된 도메인 섬으로 외웠고, 곧장 미지 카메라 OOD 꼴찌(`Δ=-0.501`)로 직결되었습니다. 또한 AIHub 우천(`Rain`) 테스트 구간이 `294:3`으로 편향되어 젖은 캠퍼스 노면 오탐률(`14~43%`)을 유발했습니다.

![1차 학습 동역학 및 파레토 프런티어](docs/research/figures/fig01_learning_and_overview.png)
![9종 백본 t-SNE 특징 공간 투영](docs/research/figures/fig08_feature_space_projection.png)
![동일 이미지 XAI 비교](docs/research/figures/fig11_six_model_xai_and_dynamics.png)

---

## 5. 2차 OOD 일반화 실험 결과 (`Stage 2A` · `Stage 2B` · `WiSE-FT`)

### 5.1 Stage 2A (무학습 보정 · 4-View TTA · 이종 앙상블, 1차 가중치 기반)
DS-02 `val` 로짓만으로 적합한 최적 온도는 `Swin-B` **`T=4.54`**(`val NLL -65.4%`), `ViT-384` **`T=2.41`**, `YOLO11m-seg` **`T=2.97`**로 1차 과신을 확증했습니다. 재학습 없이도 **`ViT-384 + Temp + TTA(Hybrid)`**가 OOD F1 **`0.7126`**(`ECE 0.234 → 0.118`), **`Swin-B + Temp + TTA(Hybrid)`**가 **`0.6667` (`+10.3%p`)**, **`All-3 Ensemble (1차)`**이 DS-02 **`0.8621`**을 달성했습니다.

### 5.2 Stage 2B (Zero-Shot OOD 강건 재학습 `Exp 14~17`) — DS-02 전종 경신
4종 전원이 1차 동일 백본 대비 F1 · PR-AUC · ECE · Hard Negative 오탐률 모든 축에서 대폭 향상되었고, 사후 최적 온도가 **`T = 0.88 / 0.90 / 0.81` (`≈ 1.0`)**로 수렴해 학습 단계에서 과신이 완전히 해소되었음을 입증했습니다.

| Exp | 모델 키 | Best Ep (`vl`) | **DS-02 F1 (`0.5`)** | Δ vs 1차 | F1 (`t*`) | PR / ROC-AUC | ECE↓ | 맨홀 / 보수 FPR | 속도 (`ms`) |
| :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **14** | `swin_base_ood_aug` | 13 (`6`) | **`0.8617`** | `+0.90%p` | `0.8617` | `0.919 / 0.968` | `0.0425` | `2.1% / 21.7%` | 3.44 |
| **15** | `swin_base_ood_full` | **9 (`9`)** | **`0.8579`** | `+0.52%p` | **`0.8626`** | **`0.931 / 0.972`** | `0.0419` | **`1.9% / 20.3%`** | 3.42 |
| **16** | `vit_b16_384_ood_full` | 11 (`8`) | **`0.8549`** | `+1.68%p` | `0.8562` | `0.916 / 0.960` | `0.0352` | **`1.9%`** / `22.4%` | 6.40 |
| **17** | `yolo11m_seg_ood_full` | 10 (`12`) | **`0.8454`** | **`+2.40%p`** | `0.8478` | `0.922 / 0.969` | **`0.0345`** | `2.5% / 26.7%` | **`0.93`** |

### 5.3 Stage 2B + WiSE-FT + 2B+2A 최종 OOD 상승 사다리 (`n=93`, Zero-Shot)

| 모델 및 기법 | DS-02 F1 | **OOD F1 (`0.5`)** | Δ vs 1차 OOD | OOD PR / ROC | OOD ECE↓ | Dash FPR | 캠퍼스 F1 (FPR / Rec) | Web Rec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Swin-B OOD-Full + WiSE-FT (α=0.50)`** | `0.8431` | **`0.8791`** | **`+31.57%p`** | **`0.956 / 0.946`** | `0.1542` | **`0.0%`** | **`0.533`** (19.0% / `57.1%`) | **`90.0%`** |
| **`Swin-B OOD-Full + WiSE-FT (α=0.70)`** | **`0.8628`** | **`0.8434`** | **`+28.00%p`** | **`0.950 / 0.937`** | **`0.1145`** | **`0.0%`** | `0.400` (**4.8%** / 28.6%) | `82.5%` |
| **`Swin-B OOD-Full + Temp + TTA(Hybrid)`** | `0.8578` | **`0.7750`** (`t* 0.805`) | `+21.16%p` | `0.911 / 0.889` | `0.1542` | `4.0%` | `0.400` (**4.8%** / 28.6%) | `72.5%` |
| `Ens[Cal]: Swin-B OOD-Full + ViT-384 OOD` | `0.8665` | `0.7595` | — | `0.901 / 0.881` | `0.1731` | `4.0%` | `0.222` (**4.8%** / 14.3%) | `72.5%` |
| **`Swin-B OOD-Full` (`Exp 15`, Raw = `valloss`)** | `0.8579` | **`0.7532`** | `+18.99%p` | `0.911 / 0.889` | `0.1750` | **`0.0%`** | `0.400` (**4.8%** / 28.6%) | `67.5%` |
| `Swin-B OOD-Aug` (`Exp 14`, `valloss` Ep6 / Raw Ep13) | `0.8597` / `0.8617` | `0.7436` / `0.6579` | `+18.02` / `+9.45%p` | `0.893` / `0.829` | `0.186` | `0.0%` | `0.200` / `0.000` | `70.0%` |
| `ViT-B/16 384px OOD + WiSE-FT (α=0.85)` | `0.8544` | `0.7209` | `+4.62%p` | `0.871 / 0.844` | `0.1427` | `12.0%` | `0.286` (23.8% / 28.6%) | `72.5%` |
| **`Ens[Cal]: All-3 Ensemble (2B)`** | **`0.8680`** | `0.6216` (`t* 0.767`) | — | `0.860 / 0.855` | `0.1991` | `4.0%` | `0.182` (14.3% / 14.3%) | `55.0%` |
| **`YOLO11m-seg OOD + Temp + TTA(Hybrid)`** | `0.8434` | `0.4474` | `+2.31%p` | `0.572 / 0.556` | `0.3039` | `20.0%` | **`0.526`** (33.3% / **`71.4%`**) | `30.0%` |

- **통제 아블레이션 기여 분리**: `Exp 14`(`0.6579`) vs `Exp 15`(`0.7532`) 비교로 `A2_ood`+`Label Smoothing`이 **`+9.45%p`**, 완화 혼합 BBox 크롭(`p=0.25`)이 추가로 **`+9.53%p`**를 각각 독립 기여함을 입증했습니다.
- **LayerNorm vs BatchNorm 구조적 발견**: `LayerNorm` 기반 Transformer(`Swin-B`, `ViT-384`)는 WiSE-FT 보간 시 내부분포·외부분포가 동시에 상승하는 상생 구간(`α=0.70`)을 형성한 반면, `BatchNorm` 기반 CNN(`YOLO11m-seg`)은 `α < 1.0`에서 BN 누적 통계 불일치(BN Statistics Mismatch)로 F1이 `0.000`으로 급락했습니다.

![1·2차 외부 OOD 종합 비교](docs/research/figures/fig12_ood_evaluation.png)
![WiSE-FT 내부분포-외부분포 파레토 궤적](docs/research/figures/fig14_wise_ft_pareto.png)
![2B+2A 사후 TTA 및 이종 앙상블](docs/research/figures/fig15_phase2b_post_tta_ensemble.png)

---

## 6. 결론 및 향후 연구 과제

### 목적별 최종 권장 모델
1. **실환경 OOD 시연 및 범용 1순위**: **`Swin-B OOD-Full + WiSE-FT (α=0.70)`** (`DS-02 0.8628`, `OOD 0.8434`, `PR-AUC 0.950`, `OOD ECE 0.1145`, 블랙박스 오탐률 `0.0%`, 캠퍼스 오탐률 `4.8%`) — 극한 현장 OOD 재현율이 최우선이면 **`α=0.50`** (`OOD 0.8791`, 캠퍼스 F1 `0.533`, 웹 재현율 `90.0%`) 선택.
2. **서버 최고 내부분포 정확도**: **`All-3 Ensemble (2B)`** (`DS-02 0.8680`) 또는 **`Swin-B OOD-Full + ViT-384 OOD`** (`DS-02 0.8665`, `OOD 0.7595`).
3. **실시간 차량 탑재 및 엣지 디바이스**: **`YOLO11m-seg OOD-Full (Exp 17)`** (`DS-02 0.8454`, `ECE 0.0345`, `0.93 ms/img`, `18.6M`; 4-View TTA 시 캠퍼스 재현율 `71.4%` 1위).

### 한계점 및 향후 과제
- **보수 완료 포트홀(`Filled Pothole`) 잔여 오탐**: 2차 학습으로 `25~39% → 20~27%`로 개선되었으나 맨홀(`1.9%`) 대비 여전히 높아, 단안 깊이 추정(Monocular Depth) 보조 채널이나 Hard Negative 집중 손실이 필요합니다.
- **외부 OOD 벤치마크 확장**: 93장(캠퍼스 포트홀 7장)의 통계적 신뢰구간을 좁히기 위해 야간 헤드라이트·폭우·적설·결빙을 포함하는 대규모 독립 현장 평가셋 확충이 필요합니다.
- **원거리 극소형 포트홀 2단계 파이프라인**: 광각 원거리 극소형 포트홀 대응을 위해 고해상도 타일 분할 추론 또는 객체 탐지/세그멘테이션 + 분류 2단계 확장이 필요합니다.
- **우천 데이터 보강 및 실차량 최적화**: AIHub 우천 정상 데이터 확충, ONNX/TensorRT 양자화 및 다중 프레임 시간적 스무딩(Temporal Smoothing) 실증이 후속 과제입니다.

---

## 7. 프로젝트 구조

```text
RoadCls/
├── build.py                     # 환경 점검 · 데이터 다운로드/추출/번들링 진입 CLI
├── jobs.py                      # 다중 실험 순차 큐 · 실시간 로그(logs -f) · 자동 재개 CLI
├── requirements.txt             # 학습 · 평가 · 시각화 핵심 의존성
├── requirements-demo.txt        # 웹 시연 서버 의존성 (FastAPI, uvicorn, ngrok SDK)
├── .env.example                 # API 키 및 NGROK_AUTHTOKEN 설정 템플릿
│
├── roadcls/                     # 핵심 파이썬 패키지
│   ├── config.py                # 불변 Config · SHA-256 config_hash · 경로/장치 관리
│   ├── experiments.py           # 선언적 실험 레지스트리 (EXPERIMENTS[1..17], register(), 백본별 정규화)
│   ├── model.py                 # 9종 사전학습 백본 + CommonHead 통합 래퍼
│   ├── data.py                  # CombinedRoadDataset · ManifestDataset · EpochSampler
│   ├── bboxes.py                # 온라인 대칭 BBox 크롭(SymmetricBBoxCropper) 및 기하 유틸
│   ├── trainer.py               # bf16 AMP · 기울기 누적 · Label Smoothing · 이중 체크포인트(best/best_valloss)
│   ├── checkpoint.py            # 원자적 저장(atomic_torch_save) · RNG/스케줄러 중단 복구
│   ├── jobs_runner.py           # 큐 실행기 · OOM 재시도 · Windows 로그온 자동 재개
│   ├── predict.py               # 체크포인트 메타데이터 자동 복원 추론기 (load_predictor)
│   ├── metrics.py               # F1 · PR/ROC-AUC · ECE · 슬라이스 · 부트스트랩 CI · McNemar 검정
│   ├── xai.py                   # 9종 아키텍처별 Grad-CAM · Attention Rollout · 레이어 흐름 · 임베딩 추출
│   ├── occlusion.py             # 가림 실험(Occlusion Sensitivity) 히트맵 엔진
│   ├── viz.py                   # 11종 연구 시각화 스위트(Suite 01~11) 생성 모듈
│   ├── demo.py                  # FastAPI 시연 서버 (온도 스케일링 · 4-View TTA · WiSE-FT · 이종 앙상블 · XAI)
│   ├── tunnel.py                # 공식 ngrok Python SDK 터널 관리 및 대형 콘솔 배너
│   └── prepare.py / bundle.py / aihub_client.py / rdd2022.py  # 데이터 수집 · 정제 · tar 번들링
│
├── scripts/                     # 오프라인 평가 · 시각화 · 연구 기록 · 논문 빌드 스크립트
│   ├── extract_bboxes.py        # AIHub/RDD2022 BBox 추출 및 미리보기 생성
│   ├── record_run.py            # 가중치 제외 경량 결과 적재 (runs/ → docs/research/runs/ & results.csv)
│   ├── generate_figures.py      # 전체 연구 그림(fig01~fig11) 일괄 생성
│   ├── eval_ood.py              # 외부 현장 OOD 평가 및 fig12 생성
│   ├── eval_phase2a.py          # Stage 2A 온도 스케일링 · 4-View TTA · 이종 앙상블 및 fig13/fig15 생성
│   ├── eval_wise_ft.py          # Stage 2B WiSE-FT 가중치 보간 · best_valloss 평가 및 fig14 생성
│   ├── build_paper_pdf.py       # REPORT_DRAFT.md → KIIT 2단 학술 논문 PDF(RoadCls_Paper.pdf) 컴파일러
│   └── document-sync.cjs / memory.cjs / knowledge.cjs  # 로컬 문서 메모리 동기화·검색·검증 도구
│
├── web/                         # React + Vite 웹 시연 프론트엔드
│   ├── vite.config.js           # /api 프록시 및 ngrok 도메인 allowedHosts 설정
│   └── src/
│       ├── App.jsx              # 메인 UI (갤러리/업로드 · 연구 프리셋 7종 · 온도/TTA/WiSE-FT/앙상블 · XAI)
│       ├── Arena.jsx            # Extreme 전체 모델 순차 비교 및 A/B 패널
│       ├── LayerExplorer.jsx    # 레이어 흐름(활성화/어텐션) 슬라이더 탐색기
│       └── App.test.jsx         # Vitest 프론트엔드 계약 테스트
│
├── docs/                        # 문서 메모리 및 연구 아카이브
│   ├── INDEX.md                 # 문서 탐색 허브
│   ├── state/                   # current.md, current.json, open-items.md
│   ├── workflows/               # demo-web.md, architecture-videos.md, memory-maintenance.md 등
│   └── research/
│       ├── RoadCls_Paper.pdf    # 최종 KIIT 2단 학술 논문 PDF (14p)
│       ├── REPORT_DRAFT.md      # 최종 학술 논문 원고 (Markdown)
│       ├── PLAIN_GUIDE.md       # 비전공자용 쉬운 연구 해설서
│       ├── EXPERIMENT_LOG.md / DECISIONS.md / DATASETS.md / results.csv
│       ├── figures/             # 논문·발표용 고해상도 그림(fig01~fig15)
│       ├── runs/                # 17개 실험 경량 기록 (config, host, metrics, history)
│       └── ood/ · phase2a/ · phase2b/ · phase2b_post/  # 단계별 평가 집계 CSV/JSON
│
├── images/                      # 외부 현장 OOD 평가셋(93장) + 시연 확장(17장) 및 labels.json
├── notebooks/analyze.ipynb      # 탐색적 분석 및 결과 요약 노트북
├── visualizations/              # Manim 기반 10종 모델 아키텍처 구조 애니메이션 스크립트
├── tests/                       # 단위·통합 테스트 12종 (pytest)
├── data/                        # (Git 제외) DS-02 이미지·매니페스트·bboxes.json
└── runs/                        # (Git 제외) 학습 체크포인트(best.pth, best_valloss.pth, last.pth)
```

---

## 8. 빠른 시작 (Quick Start)

### 8.1 환경 준비
```powershell
# Python 가상환경 생성 및 의존성 설치
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-demo.txt

# 데이터셋 준비 (기존 tar 번들이 있으면 자동 해제)
.venv\Scripts\python.exe build.py prepare
```

### 8.2 학습 실행 · 모니터링 · 결과 적재
```powershell
# 실험 순차 큐 실행 (예: 2차 Stage 2B Exp 14~17)
.venv\Scripts\python.exe jobs.py start 14 15 16 17 --foreground

# 진행률 및 실시간 로그 추적
.venv\Scripts\python.exe jobs.py status --watch
.venv\Scripts\python.exe jobs.py logs -f

# 경량 연구 기록 적재 (.pth 제외)
.venv\Scripts\python.exe scripts/record_run.py <run_id>
```

### 8.3 OOD · 2차 사후 평가 · 그림 및 논문 PDF 빌드
```powershell
# 외부 현장 OOD 평가 (fig12)
.venv\Scripts\python.exe scripts/eval_ood.py --device cuda

# Stage 2A 온도 보정 · 4-View TTA · 앙상블 (fig13 / fig15)
.venv\Scripts\python.exe scripts/eval_phase2a.py --device cuda --keys swin_base_ood_full vit_b16_384_ood_full yolo11m_seg_ood_full --output-dir docs/research/phase2b_post

# Stage 2B WiSE-FT 가중치 보간 평가 (fig14)
.venv\Scripts\python.exe scripts/eval_wise_ft.py --device cuda

# 11종 시각화 스위트 일괄 생성 (fig01~fig11)
.venv\Scripts\python.exe scripts/generate_figures.py

# KIIT 2단 학술 논문 PDF 빌드 (docs/research/RoadCls_Paper.pdf)
.venv\Scripts\python.exe scripts/build_paper_pdf.py
```

### 8.4 웹 시연 서버 실행 (로컬 / ngrok 외부 공개)
```powershell
# 1. 프론트엔드 프로덕션 빌드
cd web
npm ci
npm run build
cd ..

# 2. 로컬 실행 (http://127.0.0.1:8000)
.venv\Scripts\python.exe -m roadcls.demo

# 3. ngrok 외부 HTTPS 공개 (.env에 NGROK_AUTHTOKEN 설정 필요)
.venv\Scripts\python.exe -m roadcls.demo --ngrok
```

### 8.5 테스트 및 문서 메모리 검증
```powershell
.venv\Scripts\python.exe -m pytest -q
cd web; npm test -- --run; cd ..
node scripts/document-sync.cjs sync --refresh-all-hashes; node scripts/memory.cjs check
```
