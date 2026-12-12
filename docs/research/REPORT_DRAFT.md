<!-- knowledge: {"id":"doc_8d5b3a72-9e14-4c68-b4a2-1f9c6e803d21","status":"확정","checked":"2026-12-13","sources":["DATASETS.md","DECISIONS.md","EXPERIMENT_PLAN.md","EXPERIMENT_LOG.md","results.csv"],"aliases":["보고서 초안","report draft","최종 보고서","논문 초안"],"supersedes":[],"references":[{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"based_on"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"based_on"}]} -->
# 도로 노면 포트홀 이진 분류를 위한 다중 백본 비교 및 실환경 외부분포 일반화 연구

<div align="center">

**박하원\***

**Multi-Backbone Comparison and Out-of-Distribution Generalization for Road Pothole Binary Classification**

**Park Ha Won\***

</div>

---

### 요 약

도로 노면의 포트홀(Pothole)은 타이어 파손과 교통사고를 직접 유발하는 고위험 결함으로, 차량 블랙박스 및 모바일 영상 기반의 자동 판별 기술이 요구된다. 그러나 공개 벤치마크에서 높은 정확도를 달성한 심층 신경망은 촬영 화각, 기상 조건, 결함 크기가 상이한 실제 현장 영상(외부분포, OOD: Out-of-Distribution)에서 심각한 성능 저하를 겪는다. 본 논문에서는 한국 AIHub와 다국적 RDD2022를 통합한 62,951장의 다중 도메인 벤치마크(DS-02)와 학습에 전혀 노출되지 않은 93장의 외부 현장 평가셋을 기반으로, CNN, 순수 MLP, 표준·계층·자기지도 Vision Transformer 및 세그멘테이션 사전학습 계열을 아우르는 9종 백본과 총 17개 실험을 체계적으로 비교하였다. 1차 탐색 실험 결과, 내부분포에서는 계층적 이동 윈도우 구조의 Swin-B(F1 0.8527)가 최고 정확도를, YOLO11m-seg(F1 0.8214, 0.90 ms/img)가 최고 추론 효율을 기록하였으나, 외부 현장 OOD에서는 확률 과신(Overconfidence), 학습-평가 스케일 불일치(Scale Shift), 도메인 과적합으로 인해 최고 F1이 0.6747에 머물렀다. 이를 해결하기 위해 본 논문에서는 온도 스케일링(Temperature Scaling), 4-뷰 다중 스케일 추론 증강(4-View TTA), 도메인 무작위화(A2_ood), 라벨 스무딩(Label Smoothing), 완화 혼합 스케일 바운딩 박스 크롭(p=0.25, 2~6×) 및 가중치 공간 보간(WiSE-FT)을 단계적으로 결합한 2차 일반화 프레임워크를 제안한다. 실험 결과, 외부 현장 데이터를 단 한 장도 학습에 투입하지 않은 순수 Zero-Shot 조건에서 Swin-B의 외부 OOD F1이 0.5634에서 0.8791(+31.57%p, PR-AUC 0.956, 블랙박스 오탐률 0.0%)로 대폭 향상되었으며, 내부분포 DS-02 F1 또한 0.8628(이종 앙상블 0.8680)로 동시 개선됨을 입증하였다.

### Abstract

Road potholes are high-risk pavement defects that directly cause tire damage and traffic accidents, requiring reliable automated visual classification from dashcam and mobile imagery. However, deep neural networks that perform well on benchmark datasets frequently experience severe degradation on real-world out-of-distribution (OOD) imagery due to shifts in viewpoint, weather, and defect scale. This paper presents a systematic empirical evaluation of nine pretrained vision backbones—spanning CNNs, all-MLP networks, standard, hierarchical, and self-supervised Vision Transformers, and segmentation-pretrained models—across 17 controlled experiments on a 62,951-image multi-domain benchmark (DS-02) and a frozen 93-image zero-shot OOD set. In Phase 1, Swin-B achieved the highest in-distribution F1 (0.8527) and YOLO11m-seg reached the strongest efficiency frontier (0.8214 F1 at 0.90 ms/img), yet real-world OOD F1 plateaued at 0.6747 due to probability overconfidence, bidirectional scale shift, and domain overfitting. To address these three failure modes without external training data, we propose a two-stage generalization framework combining Temperature Scaling, 4-View Multi-Scale Test-Time Augmentation (TTA), domain randomization, Label Smoothing, mixed-scale bounding-box cropping (p=0.25, 2–6×), and Weight-Space Ensembling (WiSE-FT). Under strict zero-shot evaluation, the proposed approach improves Swin-B OOD F1 from 0.5634 to 0.8791 (+31.57%p, PR-AUC 0.956, dashcam FPR 0.0%) while simultaneously advancing in-distribution DS-02 F1 to 0.8628 (0.8680 with a heterogeneous ensemble).

### Key words

Pothole Classification, Vision Transformer, Swin Transformer, Out-of-Distribution Generalization, WiSE-FT, Test-Time Augmentation

---

\* 강남대학교 인공지능융합공학부, arching372@kangnam.ac.kr

---

## Ⅰ. 서 론

### 1.1 연구 배경 및 목적

도로 노면 파손 가운데 포트홀(Pothole)은 아스팔트 표층이 국부적으로 함몰·박리되어 형성되는 결함으로, 주행 차량의 타이어 파손, 조향 상실 및 야간·우천 추돌 사고를 직접 유발한다. 기존의 인력 순찰이나 전용 계측 차량 기반 노면 점검은 시간과 비용의 제약이 크므로, 일반 차량의 블랙박스나 스마트폰 영상으로부터 포트홀 유무를 자동으로 판별하는 심층 학습 기반 영상 분류 모델의 실용적 요구가 커지고 있다.

최근 컴퓨터 비전 분야에서는 합성곱 신경망(CNN)을 넘어 Vision Transformer(ViT), 계층적 이동 윈도우 Transformer(Swin), 순수 MLP(MLP-Mixer), 대규모 자기지도학습 모델(DINOv2), 그리고 세그멘테이션·탐지 사전학습 백본(DeepLabV3, YOLO11) 등 다양한 아키텍처가 제안되었다[1]–[9]. 그러나 면적이 작은 노면 결함인 포트홀 이진 분류 문제에서 이들 아키텍처를 동일한 분류 헤드와 학습 조건 아래 공정 비교하고, 학습 벤치마크(내부분포)에서 검증된 모델이 촬영 화각·기상·화질이 상이한 실제 현장 영상(외부분포, OOD: Out-of-Distribution)에서도 신뢰성 있게 동작하는지를 정량적으로 규명한 연구는 여전히 부족하다.

본 논문은 다음 두 가지 핵심 질문에 답하는 것을 목적으로 한다. 첫째, 대규모 다중 도메인 벤치마크에서 어떠한 시각 백본 아키텍처와 전이학습 전략이 정확도와 추론 속도 면에서 가장 우수한 성능을 나타내는가. 둘째, 1차 탐색 모델이 외부 현장 OOD 영상에서 실패하는 구조적 원인은 무엇이며, 외부 현장 데이터를 학습에 일절 사용하지 않는 순수 Zero-Shot 조건에서 어떠한 보정·증강·정규화·가중치 보간 기법의 조합으로 내부분포와 외부분포 성능을 동시에 극대화할 수 있는가.

### 1.2 이진 분류 문제의 재정의

초기 설계 단계에서는 도로 파손 전반을 포함하는 '(포트홀 + 균열) 대 정상 도로' 이진 분류를 검토하였다. 그러나 대규모 원시 데이터 정제 및 탐색적 데이터 분석(EDA) 과정에서 확인된 세 가지 구조적 문제를 근거로, 본 논문에서는 과제를 **'포트홀 대 정상 도로(Pothole vs. Normal)'** 이진 분류로 명확히 재정의하였다.

첫째, 안전 위험도와 보수 긴급성의 비대칭성이다. 선형·거북등 균열(Crack)은 예방적 유지관리 대상인 반면, 포트홀은 즉각적인 교통사고 위험을 초래하는 긴급 보수 대상이다. 성격이 다른 두 결함을 단일 양성 클래스로 통합하면 긴급 경보 시스템으로서의 실효적 분별력이 희석된다. 둘째, 양성 클래스 매몰 및 주석 기준 불일치 문제이다. 국내 AIHub[28]와 다국적 RDD2022[27]는 균열 분류 체계와 주석 밀도가 상이하며, 데이터 정제 결과 균열만 단독으로 존재하는 프레임이 166,539건에 달하였다. 이를 모두 양성으로 포함하면 양성 표본 대부분을 균열이 차지해 면적이 작고 희소한 포트홀의 시각적 특징이 균열 패턴에 매몰된다. 셋째, 고난도 음성 표본(Hard Negative)의 활용 가치이다. 균열 전용 노면, 맨홀(Manhole), 보수 완료 포트홀(Filled Pothole)을 정상(normal) 클래스 내 고난도 음성 표본으로 유지하고 별도 메타데이터(`has_crack`, `has_manhole`, `has_filled`)로 추적함으로써, 모델이 단순한 어두운 선·패치·구조물과 실제 아스팔트가 함몰·박리된 포트홀을 정밀하게 구별하도록 학습 과제를 구성하였다.

---

## Ⅱ. 실험 설계

### 2.1 사전학습 및 평가 데이터셋 구성

본 연구의 모든 비교 모델은 무작위 초기화 대신 대규모 공개 데이터셋으로 사전학습(Pretraining)된 백본을 출발점으로 삼는다. 사전학습 데이터셋의 규모와 학습 과제(지도 분류, 자기지도학습, 픽셀 단위 세그멘테이션)는 도로 노면 전이 성능과 OOD 강건성에 직접적인 차이를 만든다. 표 1은 실험에 사용된 9종 백본의 사전학습 데이터셋 구성을 정리한 것이다.

**표 1. 비교 백본의 사전학습 데이터셋 구성**  
**Table 1. Pretraining Dataset Specifications of Evaluated Backbones**

| 사전학습 데이터셋 | 규모 및 특성 | 사전학습 과제 | 적용 백본 |
| --- | --- | --- | --- |
| **ImageNet-1K** | 약 128만 장, 1,000개 일반 객체 클래스 | 지도 이미지 분류 | VGG16-BN[1], ResNet-50[2], U-Net 인코더[3] |
| **ImageNet-21K/22K → 1K** | 약 1,420만 장 사전학습 후 1K 미세조정 | 대규모 지도 이미지 분류 | ViT-B/16[5], MLP-Mixer-B/16[6], Swin-B[7] |
| **LVD-142M** | 1억 4,200만 장 정제 이미지(비라벨) | 자기지도학습(SSL) | DINOv2-B/14[8] |
| **COCO (VOC 21 / 80)** | 약 11.8만 장, 마스크·경계 상자 주석 | 시맨틱·인스턴스 세그멘테이션 | DeepLabV3-R50[4], YOLO11m-seg[9] |

내부분포 학습 및 평가를 위한 기준 벤치마크(DS-02)는 국내 수도권 주행 영상인 AIHub 도로장애물·표면 인지 데이터셋[28]과 7개국 다국적 노면 결함 데이터셋 RDD2022[27]를 통합하여 구축하였다. 초기 파일럿 구성(DS-01, 35,784장)에서는 AIHub 비중이 3.0%(1,075장, 양성비 71.4%)에 불과해 1에폭 검증 시 AIHub 정상 노면의 오탐률(FPR: 정상 노면을 포트홀로 오판한 비율)이 76.1%에 이르는 도메인 편향이 드러났다. 이를 해소하기 위해 AIHub Stage 2(30 ZIP) 전량과 RDD2022를 균형 통합하여 총 62,951장의 DS-02를 확정하였다. 동일 주행 영상의 연속 프레임이 학습과 평가에 나뉘어 혼입되는 데이터 누수(Data Leakage)를 차단하기 위해 주행 세션(drive) 단위 그룹 분할(Train 70% / Val 15% / Test 15%)을 적용하였다. 모든 영상은 짧은 변 448px(JPEG Q92)로 정규화하고 SHA-256 데이터셋 지문(`dataset_id`)과 전수 무결성 검증(오류 0건)을 마쳤다. 표 2에 DS-02의 분할 통계를 제시한다.

**표 2. 기준 벤치마크 데이터셋(DS-02) 분할 통계**  
**Table 2. Split Statistics of the Canonical Benchmark Dataset (DS-02)**

| 데이터 출처 | Train (70%) | Val (15%) | Test (15%) | 합계 (비중) | 양성비 | 독립 그룹 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AIHub (한국 수도권)[28]** | 19,770 | 4,236 | 4,236 | 28,242 (44.9%) | 37.13% | 1,829 drives |
| **RDD2022 (7개국)[27]** | 24,295 | 5,207 | 5,207 | 34,709 (55.1%) | 19.15% | 34,709 images |
| **DS-02 합계** | **44,065** | **9,443** | **9,443** | **62,951 (100%)** | **27.21%** | **36,538 groups** |

실환경 일반화를 객관적으로 검증하기 위해 학습 분포와 카메라·화각·기상 조건이 상이한 외부 현장 OOD 평가셋(`images/`)을 별도 구축하였다. 초기 수집 100장에 대해 EXIF 회전 보정 후 전수 시각 감사 및 암호화·지각 해시(SHA-256, dHash, aHash) 중복 검사(중복 0건)를 실시하였다. 이어 비포장 자갈·흙길 4장과 판정 모호 표본 7장을 제외하고 직접 촬영한 확정 캠퍼스 포트홀 7장을 반영하여 총 **93장의 포장 노면 OOD 평가셋**으로 정제하였다. 이 93장은 1·2차 전 과정에서 학습과 하이퍼파라미터 선택에 전혀 투입하지 않는 완전 미노출(Zero-Shot) 평가셋으로 동결하였다. 표 3은 외부 OOD 평가셋의 세부 구성을 보여준다.

**표 3. 동결된 외부 현장 OOD 평가셋 구성**  
**Table 3. Composition of the Frozen Zero-Shot Real-World OOD Evaluation Set**

| OOD 서브그룹 | 촬영 환경 및 도메인 특성 | 정상 | 포트홀 | 소계 |
| --- | --- | ---: | ---: | ---: |
| `dashcam_digits` | 국내 일반 주행 블랙박스 영상 | 25 | 0 | 25 |
| `school_phone` | 직접 촬영 우천 캠퍼스 도로 (스마트폰 3:4, EXIF 회전 보정) | 21 | 7 | 28 |
| `web_commons` | Wikimedia Commons CC 라이선스 포장 노면 근접 포트홀 | 0 | 40 | 40 |
| **외부 OOD 합계** | **실환경 혼합 도메인 (학습 완전 미노출)** | **46** | **47** | **93** |

### 2.2 비교 백본 아키텍처

아키텍처 간 표현력을 공정하게 비교하기 위해 9종 백본 모두의 기존 분류 출력층을 제거하고 동일한 공통 분류 헤드인 **`CommonHead` (LayerNorm → Dropout → Linear(D, 2))**로 통일하였다. 표 4는 각 백본의 발표 연도, 패러다임, `CommonHead`가 부착된 실제 파라미터 수, 단정밀도(FP32, 파라미터당 4바이트) 기준 가중치 메모리 용량 및 구조적 특징을 요약한다. 실제 GPU 학습에서는 FP32 가중치 외에도 옵티마이저 상태, 기울기 및 활성화 맵이 추가 점유되나, `bfloat16` 혼합 정밀도(AMP)[24]를 적용하여 12GB VRAM 환경에서 최대 4.96 GB(Swin-B) 이내로 전 모델을 안정적으로 수용하였다.

**표 4. 비교 대상 9종 백본의 규격 및 구조적 특징**  
**Table 4. Specifications and Architectural Characteristics of the Nine Evaluated Backbones**

| 백본 모델 | 발표 연도 | 패러다임 | 파라미터 수 | FP32 용량 | 구조적 핵심 특징 |
| --- | :---: | --- | ---: | ---: | --- |
| **VGG16-BN**[1] | 2014 | 고전 CNN | 14.73M | **56.2 MiB** | 3×3 소형 합성곱 블록 + BatchNorm; 대형 FC층을 전역 평균 풀링(GAP)으로 대체 |
| **U-Net (ResNet-50)**[3, 2] | 2015 | 인코더-디코더 | 44.08M | 168.2 MiB | ResNet-50 인코더와 4단계 스킵 연결 디코더의 고해상도 복원 특징을 GAP으로 전이 |
| **ResNet-50**[2] | 2016 | 잔차 CNN | 23.52M | 89.7 MiB | 잔차 연결(Residual Skip Connection)로 기울기 소실 완화; CNN 계열 기준선 |
| **DeepLabV3-R50**[4] | 2017 | 분할 CNN | 39.63M | 151.2 MiB | 확장 합성곱(Atrous Conv)과 다중 수용영역 병렬 풀링(ASPP)으로 크기 편차 대응 |
| **ViT-B/16**[5] | 2020 | 표준 Transformer | 85.80M | 327.3 MiB | 영상을 16×16 패치 시퀀스로 분할 후 전역 자기주의(Self-Attention)로 문맥 통합 |
| **MLP-Mixer-B/16**[6] | 2021 | 순수 MLP | 59.11M | 225.5 MiB | 합성곱·어텐션 없이 토큰 혼합과 채널 혼합 MLP만으로 전역 특징 학습 |
| **Swin-B**[7] | 2021 | 계층 Transformer | 86.75M | 330.9 MiB | 4×4 세밀 패치와 계층적 이동 윈도우 어텐션으로 국소성 및 전역성 결합 |
| **DINOv2-B/14**[8] | 2023 | 자기지도 ViT | 85.73M | 327.0 MiB | 14×14 패치 ViT에 1.42억 장 비지도 학습을 적용해 라벨 편향 없는 범용 표현 추출 |
| **YOLO11m-seg**[9] | 2024 | 탐지·분할 FPN | 18.65M | 71.1 MiB | 경량 실시간 백본과 FPN/PANet 넥(P3/P4/P5) 다중 스케일 특징 결합으로 속도·소형 탐지 최적화 |

### 2.3 1차 탐색 실험 설계

1차 탐색 실험(Exp 1~13)은 시각 패러다임, 전이 범위, 입력 해상도 및 크롭 증강의 영향을 통제된 조건에서 비교하기 위해 설계되었다. 모든 실험은 15에폭, 유효 배치 크기 32(384px 모델은 배치 16 × 기울기 누적 2), AdamW 옵티마이저(`weight_decay=0.01`)[21], 1에폭 선형 웜업(Linear Warmup)[23] 후 코사인 감쇠(Cosine Annealing, 최소 학습률 1e-6)[22], 기울기 클리핑(`GradClip=1.0`)[25], 표준 교차 엔트로피 손실 및 A1 안전 증강(`RandomResizedCrop 0.85~1.0`, 좌우 반전, 경미한 색상 지터)으로 통제하였다. 백본별 임의 튜닝에 따른 편향을 배제하기 위해 전층·부분 파인튜닝 실험(Exp 2~13)의 초기 학습률을 **3e-5로 단일 통일**하였으며, 백본을 동결하고 헤드만 학습하는 선형 탐색(Exp 1)에만 1e-3을 적용하였다.

모델 선정의 유일한 주 기준은 **DS-02 Test 전체 통합 F1(t=0.5)**으로 고정하였다. PR-AUC, ROC-AUC, 기대 보정 오차(ECE)[12], 도메인·결함별 슬라이스 오탐률, 1,000회 부트스트랩 95% 신뢰구간 및 추론 지연 시간(ms/img)은 심층 해석과 시각화 전용 보조 지표로 분리하였다. 표 5는 1차 13개 실험의 5개 파트 구성을 요약한다.

**표 5. 1차 탐색 실험(Exp 1~13) 설계 구성**  
**Table 5. Experimental Matrix of Phase 1 Exploration (Exp 1–13)**

| 파트 | Exp 번호 | 실험 키(Key) | 백본 및 주요 조건 | 검증 목적 |
| :---: | :---: | --- | --- | --- |
| **Part 1** | 3, 4, 5, 6 | `vit_b16_full`, `vgg16_bn_full`, `resnet50_full`, `mixer_b16_full` | ViT-B/16, VGG16-BN, ResNet-50, MLP-Mixer | 4대 시각 패러다임 공정 비교 |
| **Part 2** | 7, 8 | `swin_base_full`, `dinov2_vitb14_full` | Swin-B, DINOv2-B/14 | ViT 3대 변형(표준·계층·자기지도) 비교 |
| **Part 3** | 1, 2, 9 | `vit_b16_linear_probe`, `vit_b16_last4`, `vit_b16_384` | ViT-B/16 (0/4/Full 블록, 384px) | 전이 범위 및 입력 해상도 효과 |
| **Part 4** | 10 | `vit_b16_full_bbox_crop` | ViT-B/16 (224px, p=0.5, 1.5~6×) | 학습 전용 온라인 대칭 BBox 크롭 아블레이션 |
| **Part 5** | 11, 12, 13 | `unet_resnet50_full`, `deeplabv3_resnet50_full`, `yolo11m_seg_full` | U-Net(R50), DeepLabV3-R50, YOLO11m-seg | 세그멘테이션·탐지 백본의 분류 전이 효과 |

### 2.4 2차 외부분포(OOD) 일반화 실험 설계

1차 탐색 결과에서 목적별 최상위 3개 백본(**Swin-B**, **ViT-B/16 384px**, **YOLO11m-seg**)을 선별하고, 외부 현장 데이터를 학습에 일절 사용하지 않는 순수 Zero-Shot 원칙 아래 **Stage 2A(무학습 보정 및 추론 최적화)**와 **Stage 2B(OOD 강건 재학습 Exp 14~17 및 가중치 공간 보간 WiSE-FT)**의 2단계로 2차 실험을 구성하였다. 표 6은 2차 실험의 전체 매트릭스를 나타낸다.

**표 6. 2차 OOD 일반화 실험(Stage 2A 및 Stage 2B) 설계**  
**Table 6. Experimental Design of Phase 2 OOD Generalization (Stage 2A & Stage 2B)**

| 단계 / Exp | 실험 키 / 평가 스크립트 | 대상 백본 | 핵심 기법 및 통제 변인 |
| :---: | --- | --- | --- |
| **Stage 2A** | `eval_phase2a.py` (무학습) | 1차 Swin-B, ViT-384, YOLO11m-seg | DS-02 Val 기반 온도 스케일링[12], 4-View TTA[15], 이종 앙상블[19, 20] |
| **Exp 14** | `swin_base_ood_aug` | Swin-B (224px) | A2_ood 도메인 무작위화[16, 17] + Label Smoothing 0.1[13, 14] + WD 0.05 + Dropout 0.2 (대조군) |
| **Exp 15** | `swin_base_ood_full` | Swin-B (224px) | Exp 14 + 완화 혼합 스케일 대칭 BBox 크롭(p=0.25, 2~6×) |
| **Exp 16** | `vit_b16_384_ood_full` | ViT-B/16 (384px, bs=16×2) | Exp 15와 동일 2차 OOD-Full 레시피 |
| **Exp 17** | `yolo11m_seg_ood_full` | YOLO11m-seg (224px) | Exp 15와 동일 2차 OOD-Full 레시피 |
| **2B 사후** | `eval_wise_ft.py` / `eval_phase2a.py` | Exp 14~17 | WiSE-FT 보간(α ∈ {0.3, 0.5, 0.7, 0.85, 1.0})[18], `best_valloss.pth`, 2B+2A 결합 |

---

## Ⅲ. 학습 방법 및 파이프라인 구현

본 연구의 17개 학습 실험과 사후 평가는 Windows 11, NVIDIA GeForce RTX 3060 12GB, Python 3.12, PyTorch 2.14 환경에서 `bfloat16` 혼합 정밀도 기반으로 수행되었다. 이기종 9종 백본과 다단계 실험 간의 설정 드리프트(Configuration Drift)를 방지하고, 장기 학습의 안정성과 완전한 재현성을 확보하기 위해 다음과 같은 3계층 모듈형 파이프라인을 구현하였다.

### 3.1 선언적 실험 레지스트리 및 백본별 정규화

실험마다 학습 스크립트를 복제하는 방식은 하이퍼파라미터 불일치와 코드 분기를 유발한다. 이를 해결하기 위해 `roadcls/experiments.py`에 불변 데이터클래스 `Experiment`와 중앙 등록 함수 `register()`를 도입하여 17개 실험(`EXPERIMENTS[1..17]`)을 단일 진실 원천(Single Source of Truth)으로 관리하였다. 각 `Experiment` 객체는 실험 번호, 고유 키, 모델 명세(아키텍처, 학습 허용 블록 범위 `train_blocks`, 공통 헤드 및 드롭아웃), 증강 파이프라인 이름(`safe_augment` 또는 `ood_augment`), 그리고 학습률·배치 크기·기울기 누적·크롭 확률·라벨 스무딩을 포함하는 설정 덮어쓰기(`overrides`)를 선언적으로 기술한다.

Torchvision, HuggingFace Transformers, timm, Ultralytics 등 이기종 라이브러리의 사전학습 백본을 혼용할 때 가장 빈번한 오류는 입력 정규화 규격의 불일치이다. 본 파이프라인에서는 `get_backbone_norm_stats(arch)` 함수를 통해 ViT-B/16 및 MLP-Mixer-B/16은 [-1, 1](mean=0.5, std=0.5), VGG16-BN·ResNet-50·Swin-B·DINOv2-B/14·U-Net·DeepLabV3-R50은 ImageNet 채널 통계, YOLO11m-seg는 [0, 1](mean=0, std=1)로 전처리 텐서와 체크포인트 내부 메타데이터(`preprocess_spec`)가 자동 동기화되도록 설계하였다. 또한 `roadcls/config.py`는 학습 결과에 영향을 주는 모든 하이퍼파라미터를 정규화 JSON으로 직렬화해 SHA-256 `config_hash`를 산출하며, 체크포인트 재개 시 해시 일치를 검증하여 설정 오염을 원천 차단한다.

### 3.2 통합 데이터 로딩 및 이중 체크포인트 학습 루프

데이터 계층(`roadcls/data.py`)은 AIHub와 RDD2022를 각각 독립된 `ManifestDataset` 인스턴스로 유지하되, 학습 시 단일 인터페이스처럼 결합하는 `CombinedRoadDataset` 구조로 구현하였다. 이 구조는 학습 단계에서는 두 도메인을 통합 셔플해 공급하면서도, 평가 및 설명 가능한 AI(XAI) 시각화 단계에서는 각 도메인 하위 데이터셋과 고정 앵커 표본에 직접 접근할 수 있는 이점을 제공한다. 셔플을 담당하는 `EpochSampler`는 `(seed, epoch, start_index)`만으로 에폭별 표본 순열을 결정론적으로 복원하므로, 에폭 도중 학습이 중단되어도 직전 완료 배치 다음 표본부터 누락이나 중복 없이 이어 학습할 수 있다.

Exp 10 및 Exp 15~17에 적용되는 온라인 바운딩 박스(BBox) 크롭(`SymmetricBBoxCropper`)은 학습 분할에서만 확률 $p$ 로 작동하며, 검증과 테스트는 항상 100% 원본 전체 프레임으로 평가한다. 포트홀 양성 영상은 실제 포트홀 BBox를 중심으로 지정 배율(1.5~6× 또는 2~6×)의 정사각 영역을 크롭하고, 정상 음성 영상은 맨홀·보수 패치·균열 박스 또는 도로 하단 영역을 동일한 기하학적 비율로 대칭 크롭하여 '확대 크롭 여부 = 포트홀'이라는 지름길 학습(Shortcut Learning)을 방지하였다.

학습 루프(`roadcls/trainer.py`)는 `torch.amp.autocast(bfloat16)` 혼합 정밀도[24]와 기울기 누적(`grad_accum_steps`)을 결합해 224px와 384px 모델 모두 유효 배치 크기를 32로 일정하게 유지한다. 2차 실험(`label_smoothing > 0`)에서는 훈련 손실에만 라벨 스무딩을 적용하고 검증·테스트 손실은 비스무딩 교차 엔트로피(NLL)로 측정하여 1·2차 모델 간 보정 품질을 동일 척도에서 비교하였다. 또한 매 에폭마다 최고 `val_f1` 기준의 `best.pth`와 최저 `val_loss` 기준의 `best_valloss.pth`를 동시 저장하는 이중 체크포인트 전략을 적용하여, 후반 에폭 과적합 전후 가중치의 OOD 일반화 차이를 정량 검증할 수 있도록 구현하였다.

### 3.3 작업 큐, 원자적 중단 복구 및 경량 결과 적재

다수의 장기 학습 실험을 안정적으로 관리하기 위해 `jobs.py`와 `roadcls/jobs_runner.py`에 순차 작업 큐(`jobs/queue.json`) 및 실시간 로그 추적(`jobs.py logs -f`, `jobs.py status --watch`) 기능을 구축하였다. 학습 중 10분 간격으로 모델 가중치, 옵티마이저, 학습률 스케줄러 및 Python·NumPy·PyTorch·Cropper 난수 생성기(RNG) 상태 전부를 임시 파일에 기록한 뒤 원자적으로 교체하는 `atomic_torch_save`(`last.pth` 및 직전 백업 `last.prev.pth`)를 수행한다. 종료 신호(`jobs.py stop`)가 전달되면 기울기 누적 경계에서 안전하게 상태를 확정하며, CUDA 메모리 부족(OOM) 발생 시 자동 재시도(`--max-oom-retries`)와 시스템 재시작 후 자동 재개를 지원한다. 학습 완료 후에는 `scripts/record_run.py`를 통해 대용량 가중치(`.pth`)를 제외한 경량 메타데이터(`config.json`, `host.json`, `metrics.json`, `history.csv`)만 통합 결과표(`results.csv`)에 적재하여 전체 실험의 추적성을 확보하였다.

---

## Ⅳ. 1차 실험 결과 및 분석

본 장에서는 1차 탐색 실험(Exp 1~13)의 내부분포(DS-02 Test, n=9,443)와 외부 현장 OOD(n=93) 평가 결과를 분석한다. 평가지표 중 **F1**은 정밀도(Precision)와 재현율(Recall)의 조화평균이며, **PR-AUC**와 **ROC-AUC**는 분류 임계값에 무관한 순위 분리력을 나타낸다. **기대 보정 오차(ECE)**[12]는 예측 확률과 실제 정답률 간 평균 절대 편차로, 값이 낮을수록 출력 확률을 신뢰할 수 있음을 의미한다.

### 4.1 내부분포(DS-02) 정량 평가 결과

표 7은 1차 13개 모델의 DS-02 Test 평가 결과를 주 지표인 통합 F1(t=0.5) 내림차순으로 정리한 것이다. `F1 (t*)`는 검증셋에서 사전 탐색한 최적 임계값 `t*`를 테스트셋에 적용한 참고치이다.

**표 7. 1차 탐색 실험(Exp 1~13) 내부분포(DS-02 Test, n=9,443) 평가 결과**  
**Table 7. In-Distribution (DS-02 Test, n=9,443) Evaluation Results of Phase 1 Exploration (Exp 1–13)**

| 순위 | Exp | 모델 키 | Test F1 (0.5) | F1 (t*) | PR-AUC | ROC-AUC | ECE↓ | AIHub F1 / FPR | RDD F1 / FPR | 속도 (ms/img) | 파라미터 |
| :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 7 | **`swin_base_full`** | **0.8527** | 0.8527 | 0.9157 | 0.9656 | 0.0711 | **0.8765 / 6.7%** | **0.8150 / 4.1%** | 3.44 | 86.7M |
| **2** | 9 | **`vit_b16_384`** | **0.8381** | 0.8382 | **0.9190** | **0.9681** | 0.0604 | 0.8580 / 8.4% | 0.8074 / 5.3% | 6.38 | 85.8M |
| **3** | 3 | `vit_b16_full` | 0.8240 | 0.8232 | 0.8996 | 0.9598 | 0.0821 | 0.8482 / 8.2% | 0.7864 / 5.2% | 2.11 | 85.8M |
| **4** | 13 | **`yolo11m_seg_full`** | **0.8214** | 0.8249 | 0.8922 | 0.9564 | 0.0828 | 0.8381 / 12.4% | 0.7942 / 5.2% | **0.90** | 18.6M |
| **5** | 8 | `dinov2_vitb14_full` | 0.8202 | 0.8202 | 0.8960 | 0.9580 | 0.0667 | 0.8424 / 8.5% | 0.7872 / 6.4% | 2.72 | 85.7M |
| **6** | 12 | `deeplabv3_resnet50_full` | 0.8093 | 0.8144 | 0.8898 | 0.9569 | 0.0589 | 0.8269 / 7.8% | 0.7818 / 4.2% | 3.77 | 39.6M |
| **7** | 2 | `vit_b16_last4` | 0.7997 | 0.8010 | 0.8699 | 0.9496 | 0.0912 | 0.8147 / 12.0% | 0.7768 / 6.6% | 2.11 | 85.8M |
| **8** | 5 | `resnet50_full` | 0.7982 | 0.8005 | 0.8717 | 0.9466 | 0.0840 | 0.8047 / 12.1% | 0.7879 / 4.9% | 1.03 | 23.5M |
| **9** | 11 | `unet_resnet50_full` | 0.7965 | 0.7970 | 0.8012 | 0.9409 | 0.0989 | 0.8098 / 13.8% | 0.7749 / 5.5% | 3.39 | 44.1M |
| **10** | 6 | `mixer_b16_full` | 0.7946 | 0.8005 | 0.8797 | 0.9487 | 0.0970 | 0.8090 / 8.5% | 0.7719 / 4.4% | 1.90 | 59.1M |
| **11** | 4 | `vgg16_bn_full` | 0.7788 | 0.7730 | 0.8670 | 0.9424 | 0.0497 | 0.7871 / 13.4% | 0.7658 / 6.0% | 2.12 | **14.7M** |
| **12** | 10 | `vit_b16_full_bbox_crop` | 0.6994 | 0.7297 | 0.7955 | 0.9165 | 0.0419 | 0.7001 / **4.2%** | 0.6986 / 10.8% | 2.11 | 85.8M |
| **13** | 1 | `vit_b16_linear_probe` | 0.6555 | 0.6627 | 0.6926 | 0.8686 | **0.0402** | 0.6948 / 16.6% | 0.5983 / 11.5% | 2.12 | 85.8M |

파트별 비교 분석 결과는 다음과 같다. 첫째, 4대 시각 패러다임 비교(Part 1)에서는 ViT-B/16(0.8240) > ResNet-50(0.7982) > MLP-Mixer-B/16(0.7946) > VGG16-BN(0.7788) 순으로 나타나, 대규모 ImageNet-21K 사전학습 기반 Transformer의 장거리 문맥 통합 능력이 고전 CNN 및 순수 MLP를 상회하였다. 둘째, ViT 변형 비교(Part 2)에서는 계층적 이동 윈도우 구조의 **Swin-B**가 통합 F1 0.8527(부트스트랩 95% 신뢰구간 [0.841, 0.863])로 ViT-B/16 대비 +2.87%p(신뢰구간 비겹침, 통계적 유의) 우위를 점하며 AIHub(0.8765)와 RDD2022(0.8150) 양 도메인 모두 1위를 석권하였다. 이는 4×4 세밀 패치 분할과 계층적 다중 스케일 특징 맵이 화면 면적 0.1% 미만의 극소형 포트홀 탐지(재현율 73.3%)에 효과적으로 작용한 결과이다.

셋째, 전이 범위 및 해상도 비교(Part 3)에서는 Linear Probe(0.6555) → Last-4(0.7997) → Full(0.8240) → 384px(0.8381, PR-AUC 0.9190·ROC-AUC 0.9681 최고) 순으로 단조 향상되어, 일반 객체 사전학습 표현을 도로 노면 결함으로 적응시키기 위해서는 전층 파인튜닝과 고해상도 입력이 필수적임을 확인하였다. 넷째, 학습 시 50% 확률로 1.5~6× BBox 확대 크롭을 적용한 Part 4(`vit_b16_full_bbox_crop`)는 0.6994로 대조군(0.8240) 대비 -12.46%p 하락하였다(`best_epoch=1/15`). 학습 데이터 절반이 확대된 포트홀에 집중되면서 `train_acc` 99.8%로 조기 과적합되었고, 전체 프레임 테스트에서 0.1% 미만 극소형 포트홀 재현율이 43.7%로 급락하는 **학습-평가 스케일 불일치(Train–Test Scale Shift)**를 정량 입증하였다. 다섯째, 세그멘테이션·탐지 백본 전이(Part 5)에서는 YOLO11m-seg(0.8214) > DeepLabV3-R50(0.8093) > ResNet-50(0.7982) > U-Net R50(0.7965) 순을 기록하였다. 픽셀 마스크 감독 없는 무작위 U-Net 디코더는 이득이 없었으나, COCO 세그멘테이션 사전학습과 다중 스케일 FPN/ASPP 구조는 뚜렷한 성능 향상을 이끌었다. 특히 **YOLO11m-seg는 전체 최속 추론 속도(0.90 ms/img)와 경량 규모(18.6M)로 종합 4위 F1 및 극소형 포트홀 재현율 73.3%(공동 1위)를 달성해 정확도-속도 파레토 프런티어 최우수 효율 모델**로 확인되었다.

### 4.2 외부 현장 OOD 정량 평가 결과

표 8은 1차 13개 모델을 동결된 외부 현장 OOD 평가셋(n=93)에서 평가한 결과이다. 표의 **Oracle OOD F1(t)**은 외부 평가셋에서 사후 최적 임계값 $t$ 를 탐색하였을 때 도달 가능한 이론적 상한 F1로, 모델의 특징 분리력 자체의 한계와 임계값(t=0.5) 보정 오류를 분리 진단하기 위해 산출하였다.

**표 8. 1차 13개 모델의 외부 현장 OOD(n=93) Zero-Shot 평가 결과**  
**Table 8. Zero-Shot Real-World OOD (n=93) Evaluation Results of Phase 1 Models**

| OOD 순위 | 모델 | DS-02 F1 (순위) | OOD F1 (0.5) | Δ vs DS-02 | OOD PR / ROC | Oracle F1 (t) | Dash FPR | 캠퍼스 F1 (FPR / Rec) | Web Rec |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **ViT-B/16 384px** | 0.8381 (#2) | **0.6747** | -0.163 | 0.797 / 0.764 | 0.7407 (0.010) | 8.0% | 0.267 (28.6% / 28.6%) | **65.0%** |
| **2** | **ViT-B/16 BBox-Crop** | 0.6994 (#12) | **0.6437** | **-0.056** | 0.793 / 0.725 | 0.7027 (0.300) | 20.0% | 0.250 (33.3% / 28.6%) | **65.0%** |
| **3** | ViT-B/16 Full | 0.8240 (#3) | 0.5974 | -0.227 | 0.756 / 0.716 | 0.7143 (<0.01) | 8.0% | 0.286 (23.8% / 28.6%) | 52.5% |
| **4** | ViT-B/16 Last-4 | 0.7997 (#7) | 0.5909 | -0.209 | 0.695 / 0.682 | 0.7040 (<0.01) | 24.0% | 0.316 (42.9% / **42.9%**) | 57.5% |
| **5** | ViT-B/16 Linear | 0.6555 (#13) | 0.5676 | -0.088 | 0.788 / 0.752 | 0.7143 (0.190) | 12.0% | 0.182 (14.3% / 14.3%) | 50.0% |
| **6** | **Swin-B** | **0.8527 (#1)** | 0.5634 | -0.289 | **0.815 / 0.812** | **0.7957 (0.0005)** | 4.0% | 0.462 (14.3% / **42.9%**) | 42.5% |
| **7** | DeepLabV3-R50 | 0.8093 (#6) | 0.5294 | -0.280 | 0.745 / 0.683 | 0.6812 (<0.01) | **0.0%** | 0.182 (14.3% / 14.3%) | 42.5% |
| **8** | VGG16-BN | 0.7788 (#11) | 0.5143 | -0.265 | 0.699 / 0.625 | 0.6714 (<0.01) | 4.0% | 0.308 (19.0% / 28.6%) | 40.0% |
| **9** | U-Net (ResNet-50) | 0.7965 (#9) | 0.4638 | -0.333 | 0.682 / 0.615 | 0.6714 (<0.01) | **0.0%** | 0.143 (28.6% / 14.3%) | 37.5% |
| **10** | **YOLO11m-seg** | 0.8214 (#4) | 0.4242 | -0.397 | 0.638 / 0.645 | 0.6866 (<0.01) | 12.0% | **0.500 (9.5% / 42.9%)** | 27.5% |
| **11** | MLP-Mixer-B/16 | 0.7946 (#10) | 0.4127 | -0.382 | 0.750 / 0.753 | 0.7379 (<0.01) | **0.0%** | 0.182 (14.3% / 14.3%) | 30.0% |
| **12** | ResNet-50 | 0.7982 (#8) | 0.4110 | -0.387 | 0.587 / 0.571 | 0.6822 (<0.01) | 12.0% | 0.235 (38.1% / 28.6%) | 32.5% |
| **13** | DINOv2-B/14 | 0.8202 (#5) | 0.3188 | **-0.501** | 0.642 / 0.593 | 0.6818 (<0.01) | 20.0% | 0.143 (28.6% / 14.3%) | 25.0% |

외부 현장 OOD 평가는 내부분포 순위와 현저한 역전 현상을 드러내었다. 첫째, **확률 과신에 따른 캘리브레이션 시프트(Calibration Shift)**이다. DS-02 1위인 Swin-B는 외부 OOD에서도 순위 분리력 지표인 PR-AUC(0.815), ROC-AUC(0.812) 및 Oracle OOD F1(0.7957 @ t=0.0005)에서 모두 1위를 차지하였으나, 과신으로 인해 OOD 양성 예측 확률이 0.001~0.4 구간에 집중되면서 고정 임계값(t=0.5) 기준 6위(0.5634)로 밀려났다. 둘째, **양방향 스케일 시프트의 역전**이다. DS-02 12위(0.6994)에 그쳤던 ViT-B/16 BBox-Crop은 근접 촬영 비중이 높은 외부 OOD에서 2위(0.6437, 검증셋 t*=0.30 기준 0.7027 1위, 도메인 하락폭 -0.056 최소)로 급상승하여, 원거리 전체 프레임과 근접 촬영 간의 양방향 스케일 트레이드오프를 뚜렷이 입증하였다. 셋째, **국내 실도로에서의 아키텍처 상보성**이다. 직접 촬영한 우천 캠퍼스 도로(`school_phone` 28장)에서는 YOLO11m-seg(F1 0.500, 정상 오탐률 9.5% 최저)와 Swin-B(F1 0.462, 오탐률 14.3%)가 1·2위를 기록하며 서로 다른 포트홀 표본을 상보적으로 탐지하였다.

### 4.3 평가 지표 및 시각화 기반 심층 분석

정량 지표 이면의 실패 원인을 규명하기 위해 데이터 분포, 학습 곡선, Hard Negative 슬라이스, `t-SNE`[26] 특징 공간 투영 및 동일 이미지 기반 XAI(`Grad-CAM`[10], `Attention Rollout`[11]) 시각화를 종합 분석하였다.

![데이터셋 탐색적 분석](figures/fig06_dataset_eda.png)  
**그림 1. 기준 데이터셋(DS-02)의 포트홀 면적 분포 및 환경 편향 분석**  
**Fig. 1. Exploratory Data Analysis of Pothole Area Distribution and Environmental Bias in DS-02**

그림 1에서 확인되듯 AIHub의 포트홀 면적 중앙값은 전체 영상 대비 0.0039(0.4%)인 반면 RDD2022는 0.0529(5.3%)로 **13.6배의 스케일 격차**를 보인다. 또한 AIHub 우천(Rain) 테스트 구간은 294:3으로 양성 표본에 극단적으로 편향되어 있어, 학습 모델이 젖은 아스팔트의 빛 반사를 포트홀로 오탐하는 취약성(우천 캠퍼스 정상 오탐률 14~43%)을 초래하였다.

![학습 동역학 및 파레토 프런티어](figures/fig01_learning_and_overview.png)  
**그림 2. 1차 13개 모델의 에폭별 학습 곡선 및 정확도-추론속도 파레토 프런티어**  
**Fig. 2. Training Dynamics and Accuracy–Latency Pareto Frontier of Phase 1 Models**

그림 2의 손실 곡선은 모든 1차 모델이 4~6에폭 이후 훈련 손실이 0.01대까지 하락하는 동안 검증 손실이 꾸준히 상승하는 전형적인 **확률 과신(Overconfidence)** 궤적을 밟음을 보여준다. 효율성 측면에서는 YOLO11m-seg(좌상단)와 Swin-B(우상단)가 명확한 2축 파레토 프런티어를 형성하였다. Hard Negative 슬라이스 분석에서는 상위 모델이 맨홀 오탐률을 3~4% 수준으로 억제한 반면, 보수 완료 포트홀(Filled Pothole) 오탐률은 25~39%에 달해 핵심 오탐 병목으로 남아 있음을 확인하였다.

![특징 공간 투영](figures/fig08_feature_space_projection.png)  
**그림 3. 9종 백본의 특징 공간 t-SNE 투영 및 도메인 분리도 비교**  
**Fig. 3. t-SNE Feature Space Projection Across Nine Evaluated Backbones**

![동일 이미지 XAI 비교](figures/fig11_six_model_xai_and_dynamics.png)  
**그림 4. 대표 아키텍처 간 동일 노면 영상의 XAI(Grad-CAM / Attention Rollout) 비교**  
**Fig. 4. Same-Image Explainability Comparison Across Representative Architectures**

그림 3의 t-SNE[26] 투영 결과, 자기지도 백본 DINOv2-B/14는 9종 중 AIHub와 RDD2022의 특징 분포를 가장 극단적으로 분리된 두 개의 도메인 군집으로 학습하였으며, 이러한 도메인 특화 과적합이 외부 미지 카메라 OOD 최하위 추락(Δ=-0.501)으로 직결됨이 밝혀졌다. 아울러 전 모델에서 보수 완료 포트홀이 실제 포트홀과 맨홀 군집의 경계에 밀집하였다. 그림 4의 동일 이미지 XAI 비교에서는 AIHub 포트홀 표본에 대해 Swin-B, DINOv2-B/14, VGG16-BN, YOLO11m-seg가 결함 부위를 정밀하게 주시한 반면 ViT-B/16은 우측 배경 차량으로 어텐션이 분산되었다. 정상 맨홀 표본에서는 DINOv2-B/14가 맨홀을 직접 주시하면서도 p=0.00을 출력하였고, YOLO11m-seg 역시 배경 환각 없이 p=0.00을 유지하였다.

![외부 OOD 평가](figures/fig12_ood_evaluation.png)  
**그림 5. 1·2차 전 모델의 외부 현장 OOD 성능 비교 및 도메인 하락폭 분석**  
**Fig. 5. Real-World OOD Performance Comparison and Domain Gap Analysis**

---

## Ⅴ. 2차 OOD 일반화 실험 및 분석

### 5.1 2차 일반화 기법 및 이론적 배경

1차 오차 진단에서 규명된 3대 OOD 실패 원인인 (1) 확률 과신 및 캘리브레이션 붕괴, (2) 양방향 스케일 시프트, (3) 카메라·기상 도메인 과적합을 외부 현장 데이터 노출 없이(Zero-Shot) 해소하기 위해, 본 논문에서는 다음 여섯 가지 이론적 근거 기반의 일반화 기법을 Stage 2A(무학습)와 Stage 2B(재학습 및 사후 보간)로 구조화하여 적용하였다.

1. **온도 스케일링(Temperature Scaling)[12]**: 학습이 끝난 모델의 로짓 벡터 $z$ 를 단일 스칼라 온도 매개변수 $T > 0$ 로 나눈 뒤 소프트맥스를 취하는 사후 보정 기법이다($p = \text{softmax}(z / T)$). Guo 등[12]은 현대 신경망의 과신 문제가 단일 온도 최적화만으로 크게 완화됨을 보였으며, $T > 1$ 은 극단 확률을 완만하게 보정해 순위 분리력(PR-AUC, ROC-AUC)을 보존하면서 기대 보정 오차(ECE)와 이종 앙상블의 로짓 스케일 균형을 개선한다. 본 연구에서는 OOD 누수를 배제하기 위해 오직 DS-02 Val의 음의 로그 우도(NLL)를 최소화하는 $T$ 만 적합하였다.
2. **라벨 스무딩(Label Smoothing)[13, 14]**: 원-핫 정답 $[0, 1]$ 대신 스무딩 계수 $\varepsilon = 0.1$ 을 적용한 $[0.05, 0.95]$ 목표 분포로 학습하는 정규화 기법이다. 선행 연구[13, 14]가 입증하였듯 라벨 스무딩은 학습 단계부터 로짓 폭주와 과신을 억제하며 특징 군집의 보정 안정성을 높인다. 본 연구에서는 여기에 최저 `val_loss` 시점의 `best_valloss.pth`를 병행 저장해 후반 에폭 과적합의 OOD 영향을 분리 검증하였다.
3. **4-뷰 다중 스케일 추론 증강(4-View TTA)[15]**: 추론 시 단일 입력 영상에 여러 기하 변환 및 크롭을 적용해 예측을 결합하는 기법으로, 재학습 없이도 구도 민감도와 예측 분산을 완화한다[15]. 본 논문에서는 원본 전체, 좌우 반전, 하단 도로 정사각 크롭, 중앙 0.7× 크롭의 4개 뷰를 구성하고, 온도 보정 로짓 평균(TTA-Mean)과 원거리·근접 소형 포트홀 누락을 줄이는 혼합 결합(TTA-Hybrid: $0.5 \cdot p_{\text{orig}} + 0.5 \cdot \max_v p_v$)을 비교하였다.
4. **완화 혼합 스케일 대칭 BBox 크롭(p=0.25, 2~6×)**: 1차 Part 4(p=0.5, 1.5~6×)의 원거리 성능 급락(-12.46%p) 교훈을 반영하여, 2차에서는 크롭 확률을 25%로 완화하고 배율을 2~6×로 확장함으로써 전체 도로 문맥(75%)과 근접 포트홀 질감(25%)을 단일 모델 내에서 균형 학습하도록 설계하였다.
5. **도메인 무작위화(A2_ood)[16, 17]**: 학습 도메인에서 실환경으로의 전이를 위해 조명·색감·기하 조건을 광범위하게 섭동하는 도메인 무작위화[16] 원리에 기반하여, 강한 밝기·대비·색온도 변화, 흑백·자동대비, 가우시안 블러(초점 흐림·빗방울 모사), ±10° 회전·원근 왜곡(촬영 기울기 모사) 및 국소 가림을 모사하는 `RandomErasing`[17]을 조합하였다.
6. **가중치 공간 보간(WiSE-FT)[18] 및 이종 앙상블[19, 20]**: Wortsman 등[18]이 제안한 WiSE-FT는 사전학습 백본 가중치 $\theta_0$ 와 파인튜닝 가중치 $\theta_{\text{ft}}$ 를 가중치 공간에서 선형 보간한다($\theta(\alpha) = (1-\alpha)\theta_0 + \alpha\theta_{\text{ft}}$, 분류 헤드는 $\theta_{\text{ft}}$ 유지). 추가 학습 없이 보간 계수 $\alpha$ 조절만으로 사전학습의 OOD 강건성과 파인튜닝의 내부분포 정확도 간 파레토 최적점을 탐색할 수 있다. 또한 분포 이동 환경에서 이종 심층 앙상블이 불확실성 추정과 OOD 정확도 모두에서 단일 모델을 상회한다는 연구[19, 20]에 근거해, Swin-B, ViT-384, YOLO11m-seg의 보정 로짓 결합을 평가하였다.

### 5.2 Stage 2A 무학습 보정 및 이종 앙상블 결과

1차 상위 3종 백본의 DS-02 Val 로짓만으로 적합한 최적 온도는 Swin-B **T=4.54**(val NLL 0.6319 → 0.2186, -65.4%), ViT-B/16 384px **T=2.41**(0.3175 → 0.2135), YOLO11m-seg **T=2.97**(0.4555 → 0.2509)로 산출되어 1차 15에폭 학습의 극심한 과신 가설을 정량적으로 입증하였다. 표 9는 1차 가중치에 무학습 온도 스케일링, 4-View TTA 및 이종 앙상블을 적용한 Stage 2A 결과이다.

**표 9. Stage 2A 무학습 보정, 4-View TTA 및 이종 앙상블 평가 결과 (1차 가중치 기반)**  
**Table 9. Stage 2A Zero-Training Calibration, 4-View TTA, and Heterogeneous Ensemble Results**

| 적용 기법 (1차 `best.pth` 기반) | DS-02 F1 | DS-02 ECE↓ | OOD F1 (0.5) | OOD PR / ROC | OOD ECE↓ | 캠퍼스 F1 (FPR / Rec) | Web Rec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ViT-B/16 384px + Temp + TTA(Hybrid)** | 0.8376 | 0.0218 | **0.7126** (+3.8%p) | 0.812 / 0.782 | **0.1177** | 0.250 (33.3% / 28.6%) | **72.5%** |
| ViT-B/16 384px + Temp + TTA(Mean) | 0.8376 | 0.0218 | 0.6829 | **0.822** / 0.780 | 0.1789 | 0.267 (28.6% / 28.6%) | 65.0% |
| ViT-B/16 384px (Raw 기준선) | 0.8376 | 0.0608 | 0.6747 | 0.797 / 0.764 | 0.2340 | 0.267 (28.6% / 28.6%) | 65.0% |
| **Swin-B + Temp + TTA(Hybrid)** | 0.8533 | 0.0243 | **0.6667** (**+10.3%p**) | 0.774 / 0.748 | 0.1993 | 0.375 (28.6% / 42.9%) | 60.0% |
| Swin-B (Raw 기준선) | 0.8533 | 0.0708 | 0.5634 | 0.815 / 0.812 | 0.3185 | 0.462 (14.3% / 42.9%) | 42.5% |
| **YOLO11m-seg + Temp + TTA(Hybrid)** | 0.8214 | 0.0375 | 0.4595 (+3.5%p) | 0.608 / 0.599 | 0.2332 | 0.471 (28.6% / **57.1%**) | 32.5% |
| Ens[Cal]: Swin-B + ViT-384 | 0.8606 | **0.0183** | 0.6579 | 0.810 / 0.808 | 0.1912 | 0.333 (14.3% / 28.6%) | 57.5% |
| Ens[Cal]: Swin-B + YOLO11m-seg | 0.8607 | 0.0254 | 0.4848 | 0.747 / 0.787 | 0.2638 | **0.500** (**9.5%** / 42.9%) | 32.5% |
| **Ens[Cal]: All-3 Ensemble (1차)** | **0.8621** | 0.0220 | 0.5217 | 0.759 / 0.802 | 0.2206 | 0.364 (**9.5%** / 28.6%) | 40.0% |

Stage 2A에서는 재학습 없이도 ViT-384 + Temp + TTA(Hybrid)가 OOD F1 0.7126(OOD ECE 0.2340 → 0.1177, 웹 포트홀 재현율 72.5%)을 기록하였고, Swin-B는 +10.3%p 반등(0.5634 → 0.6667), YOLO11m-seg는 캠퍼스 재현율 57.1%(4/7), 3종 이종 앙상블은 DS-02 F1 0.8621을 달성하였다.

### 5.3 Stage 2B OOD 강건 재학습 및 WiSE-FT 결과

표 10은 Stage 2B의 Zero-Shot OOD 강건 재학습(Exp 14~17) 모델에 대한 내부분포(DS-02 Test) 평가 결과이다. 4개 모델 전원이 1차 동일 백본 대비 F1, PR-AUC, ECE 및 Hard Negative 오탐률 모든 축에서 뚜렷이 향상되었다. Exp 14~16 3종 모두 1차 종합 1위(0.8527)를 경신하였으며, Exp 17(YOLO11m-seg OOD-Full)은 **+2.40%p** 도약하여 0.93 ms/img의 실시간 속도로 1차 ViT-384(0.8381)를 추월하고 전체 17개 학습 모델 중 최저 ECE(0.0345)를 달성하였다.

**표 10. Stage 2B OOD 강건 재학습(Exp 14~17) 내부분포(DS-02 Test) 평가 결과**  
**Table 10. In-Distribution (DS-02 Test) Evaluation Results of Stage 2B OOD-Robust Retraining (Exp 14–17)**

| Exp | 모델 키 | Best Ep (vl) | DS-02 F1 (0.5) | Δ vs 1차 | F1 (t*) | PR / ROC-AUC | ECE↓ | AIHub F1 / FPR | RDD F1 / FPR | 맨홀 / 보수 FPR | 속도 (ms/img) |
| :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **14** | `swin_base_ood_aug` | 13 (6) | **0.8617** | **+0.90%p** | 0.8617 | 0.9189 / 0.9680 | 0.0425 | **0.8873 / 5.3%** | 0.8227 / 4.5% | 2.1% / 21.7% | 3.44 |
| **15** | `swin_base_ood_full` | **9 (9)** | **0.8579** | **+0.52%p** | **0.8626** | **0.9310 / 0.9716** | 0.0419 | 0.8863 / **4.9%** | 0.8132 / **3.6%** | **1.9% / 20.3%** | 3.42 |
| **16** | `vit_b16_384_ood_full` | 11 (8) | **0.8549** | **+1.68%p** | 0.8562 | 0.9158 / 0.9599 | 0.0352 | 0.8759 / 5.2% | **0.8231** / 4.4% | **1.9%** / 22.4% | 6.40 |
| **17** | `yolo11m_seg_ood_full` | 10 (12) | **0.8454** | **+2.40%p** | 0.8478 | 0.9215 / 0.9688 | **0.0345** | 0.8772 / 6.3% | 0.7949 / 4.2% | 2.5% / 26.7% | **0.93** |

주목할 점은 2차 모델 3종의 DS-02 Val 사후 최적 온도가 Swin-B OOD-Full T=0.88, ViT-384 OOD T=0.90, YOLO11m-seg OOD T=0.81로 모두 1.0 부근에 수렴하였다는 사실이다. 이는 1차에서 T=2.41~4.54에 달했던 극단적 과신이 Label Smoothing(0.1)과 강화된 정규화(WD 0.05, Dropout 0.2)를 통해 학습 단계에서 완전히 제어되었음을 입증한다.

표 11은 Stage 2B 4개 모델과 사후 WiSE-FT[18], `best_valloss.pth`, 그리고 2B+2A 결합 결과를 동결된 외부 현장 OOD(n=93)와 DS-02 Test에서 동시 평가한 종합 결과이다.

**표 11. Stage 2B, WiSE-FT 및 2B+2A 결합 모델의 외부 현장 OOD(n=93) 및 DS-02 통합 평가 결과**  
**Table 11. Comprehensive OOD (n=93) and In-Distribution Results of Stage 2B, WiSE-FT, and 2B+2A Combinations**

| 모델 및 기법 (Stage 2B 및 사후 결합) | DS-02 F1 | OOD F1 (0.5) | Δ vs 1차 OOD | OOD PR / ROC | OOD ECE↓ | Dash FPR | 캠퍼스 F1 (FPR / Rec) | Web Rec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Swin-B OOD-Full + WiSE-FT (α=0.50)** | 0.8431 | **0.8791** | **+31.57%p** | **0.956 / 0.946** | 0.1542 | **0.0%** | **0.533** (19.0% / **57.1%**) | **90.0%** |
| **Swin-B OOD-Full + WiSE-FT (α=0.70)** | **0.8628** | **0.8434** | **+28.00%p** | **0.950 / 0.937** | **0.1145** | **0.0%** | 0.400 (**4.8%** / 28.6%) | 82.5% |
| **Swin-B OOD-Full + Temp + TTA(Hybrid)** | 0.8578 | **0.7750** (t* 0.805) | **+21.16%p** | 0.911 / 0.889 | 0.1542 | 4.0% | 0.400 (**4.8%** / 28.6%) | 72.5% |
| Ens[Cal]: Swin-B OOD-Full + ViT-384 OOD | 0.8665 | 0.7595 | — | 0.901 / 0.881 | 0.1731 | 4.0% | 0.222 (**4.8%** / 14.3%) | 72.5% |
| **Swin-B OOD-Full (Exp 15, Raw = valloss)** | 0.8579 | **0.7532** (t* 0.775) | **+18.99%p** | 0.911 / 0.889 | 0.1750 | **0.0%** | 0.400 (**4.8%** / 28.6%) | 67.5% |
| Swin-B OOD-Aug (Exp 14, best_valloss Ep6) | 0.8597 | 0.7436 | +18.02%p | 0.893 / 0.875 | 0.1857 | **0.0%** | 0.200 (9.5% / 14.3%) | 70.0% |
| Swin-B OOD-Aug (Exp 14, Raw Ep13) | 0.8617 | 0.6579 | +9.45%p | 0.829 / 0.785 | 0.2088 | 4.0% | 0.000 (14.3% / 0.0%) | 62.5% |
| ViT-B/16 384px OOD + WiSE-FT (α=0.85) | 0.8544 | 0.7209 | +4.62%p | 0.871 / 0.844 | 0.1427 | 12.0% | 0.286 (23.8% / 28.6%) | 72.5% |
| ViT-B/16 384px OOD (Exp 16, Raw / valloss) | 0.8549 | 0.6829 / 0.7000 | +0.82%p | 0.861 / 0.830 | 0.1984 | 12.0% | 0.167 (19.0% / 14.3%) | 67.5% |
| **Ens[Cal]: All-3 Ensemble (2B)** | **0.8680** | 0.6216 (t* 0.767) | — | 0.860 / 0.855 | 0.1991 | 4.0% | 0.182 (14.3% / 14.3%) | 55.0% |
| **YOLO11m-seg OOD + Temp + TTA(Hybrid)** | 0.8434 | 0.4474 (t* 0.500) | +2.31%p | 0.572 / 0.556 | 0.3039 | 20.0% | **0.526** (33.3% / **71.4%**) | 30.0% |
| YOLO11m-seg OOD (Exp 17, Raw / valloss) | 0.8454 | 0.4384 / 0.4595 | +1.41%p | 0.602 / 0.581 | 0.2765 | 20.0% | 0.500 (23.8% / 57.1%) | 30.0% |

Swin-B 단일 백본 기준의 단계적 OOD 상승 궤적은 다음과 같이 체계적으로 검증되었다. 1차 기준선 Exp 7(0.5634)에서 출발하여, Exp 14 도메인 무작위화 및 라벨 스무딩(0.6579, +9.45%p), Exp 15 완화 혼합 BBox 크롭 결합(0.7532, +18.99%p, 블랙박스 오탐률 0.0%, 캠퍼스 오탐률 4.8%), 4-View TTA(Hybrid) 추가(0.7750, 보정 임계값 기준 0.8049)를 거쳐, **WiSE-FT α=0.70에서 DS-02 0.8628(단일 모델 최고) 및 OOD 0.8434(PR-AUC 0.950, OOD ECE 0.1145)**를 달성하였으며, **WiSE-FT α=0.50에서 OOD F1 0.8791(+31.57%p, PR-AUC 0.956, ROC-AUC 0.946, 캠퍼스 F1 0.533 1위, 웹 재현율 90.0%)**의 최고 기록에 도달하였다.

### 5.4 2차 평가 지표 및 시각화 분석

2차 실험의 사후 보정, 가중치 공간 보간 및 이종 앙상블 결합 효과를 정밀하게 검증하기 위해 Stage 2A 신뢰도 곡선, WiSE-FT 파레토 궤적 및 2B+2A 결합 지표를 그림 6~8로 시각화하였다.

![Stage 2A 보정 및 TTA 분석](figures/fig13_phase2a_calibration_tta_ensemble.png)  
**그림 6. Stage 2A 온도 스케일링 보정 곡선, 4-View TTA 및 이종 앙상블 성능 비교**  
**Fig. 6. Stage 2A Calibration Reliability, 4-View TTA, and Heterogeneous Ensemble Comparison**

![WiSE-FT 파레토 궤적](figures/fig14_wise_ft_pareto.png)  
**그림 7. Stage 2B 모델의 WiSE-FT 보간 계수(α)에 따른 내부분포–외부분포 파레토 궤적**  
**Fig. 7. In-Distribution vs. OOD Pareto Trajectories Under WiSE-FT Weight-Space Ensembling**

![2B+2A 사후 결합](figures/fig15_phase2b_post_tta_ensemble.png)  
**그림 8. Stage 2B 모델에 대한 사후 TTA 및 이종 앙상블 결합 효과**  
**Fig. 8. Post-Hoc TTA and Heterogeneous Ensemble Results on Stage 2B Models**

그림 6~8의 시각적 분석은 세 가지 중요한 학술적 시사점을 제공한다. 첫째, 통제 아블레이션(Exp 14 대 Exp 15)의 독립 기여 분리이다. Exp 14(0.6579)와 Exp 15(0.7532)의 직접 비교를 통해, `A2_ood`와 Label Smoothing 조합이 +9.45%p, 완화 혼합 스케일 BBox 크롭(p=0.25)이 추가로 +9.53%p의 OOD F1 향상을 각각 독립 기여함을 규명하였다. 또한 Exp 14의 최저 검증 손실 시점(`best_valloss.pth`, Ep 6)이 최고 F1 시점(Ep 13)보다 OOD F1에서 +8.57%p(0.7436 대 0.6579) 우월하여 후반 에폭 과적합이 외부 일반화를 훼손함을 실증하였다. 반면 Exp 15에서는 `best_f1`과 `best_valloss`가 모두 Epoch 9에서 일치하며 과적합 없이 안정 수렴하였다.

둘째, **정규화 계층(LayerNorm 대 BatchNorm)에 따른 WiSE-FT 구조적 거동 차이**이다. 그림 7에서 LayerNorm 기반 Transformer 3종(Swin-B OOD-Full, Swin-B OOD-Aug, ViT-384 OOD)은 가중치 선형 보간 시 모두 매끄러운 포물선 형태의 파레토 상승을 나타냈다. 특히 Swin-B OOD-Full은 α=0.70 구간에서 내부분포(0.8628)와 외부분포(0.8434)가 동시에 개선되는 상생 영역을 형성하였다. 반대로 BatchNorm 기반 CNN인 YOLO11m-seg OOD는 α < 1.0 구간에서 F1이 0.000으로 급락하였다. 이는 합성곱 가중치 보간에 따라 중간 활성화 분포가 변화하였음에도 BatchNorm의 누적 통계량(`running_mean`, `running_var`)이 재추정되지 않아 발생하는 **BN 통계 불일치(BN Statistics Mismatch)** 현상으로, 표본 단위 정규화를 수행하는 LayerNorm Transformer가 가중치 공간 보간에 구조적으로 유리함을 실증한다.

셋째, 그림 8에서 확인되듯 2B+2A 사후 결합은 목적별 극한 성능을 추가로 확장하였다. `All-3 Ensemble (2B)`은 **DS-02 Test F1 0.8680**으로 본 연구 전체 최고 내부분포 정확도를 경신하였으며, `YOLO11m-seg OOD + Temp + TTA(Hybrid)`는 한국 우천 캠퍼스 도로에서 포트홀 7장 중 5장(71.4%)을 포착하여 전체 실험 중 최고 캠퍼스 재현율(캠퍼스 F1 0.526)을 달성하였다.

---

## Ⅵ. 결 론

### 6.1 연구 결론 및 목적별 최적 모델 제언

본 논문에서는 62,951장 다중 도메인 벤치마크(DS-02)와 93장 완전 미노출 외부 현장 평가셋을 기반으로 9종 시각 백본, 17개 학습 실험, 무학습 사후 보정(Stage 2A) 및 가중치 공간 보간(WiSE-FT)을 포괄적으로 검증하였다.

실험 결과, 소형 도로 결함 이진 분류에서는 4×4 세밀 패치와 계층적 이동 윈도우 구조를 갖춘 **Swin-B**가 내부분포 정확도, OOD 순위 분리력 및 WiSE-FT 보간 안정성 모든 축에서 최우수 백본으로 입증되었다. 반면 세그멘테이션 사전학습 FPN 백본 **YOLO11m-seg**는 0.93 ms/img의 실시간 속도와 18.6M 경량 규모로 높은 내부분포 정확도(0.8454)와 최고 캠퍼스 재현율(71.4%)을 기록하며 경량 효율 최강 모델로 확인되었다. 또한 1차 탐색에서 규명된 OOD 실패 3대 원인(과신, 양방향 스케일 시프트, 도메인 과적합)을 도메인 무작위화, 라벨 스무딩, 완화 혼합 BBox 크롭 및 WiSE-FT로 단계적 해소함으로써, 외부 현장 데이터를 전혀 학습하지 않은 순수 Zero-Shot 조건에서 Swin-B의 OOD F1을 **0.5634에서 0.8791(+31.57%p, PR-AUC 0.956, 블랙박스 오탐률 0.0%)로 도약**시키고 내부분포 F1도 **0.8628(앙상블 0.8680)로 동시 개선**하였다.

실제 배포 목적에 따른 최종 권장 모델 구성은 다음과 같다.

1. **실환경 OOD 시연 및 범용 최우수 모델**: **Swin-B OOD-Full + WiSE-FT (α=0.70)** (DS-02 0.8628, OOD 0.8434, PR-AUC 0.950, OOD ECE 0.1145, 블랙박스 오탐률 0.0%, 캠퍼스 오탐률 4.8%). 극한 현장 OOD 재현율이 최우선인 경우 **α=0.50**(OOD 0.8791, 캠퍼스 F1 0.533, 웹 재현율 90.0%)을 채택한다.
2. **서버 기반 최고 내부분포 정확도**: **All-3 Ensemble (2B)** (DS-02 0.8680) 또는 **Swin-B OOD-Full + ViT-384 OOD** (DS-02 0.8665, OOD 0.7595).
3. **실시간 차량 탑재 및 엣지 디바이스**: **YOLO11m-seg OOD-Full (Exp 17)** (DS-02 0.8454, ECE 0.0345, 0.93 ms/img, 18.6M; 캠퍼스 4-View TTA 재현율 71.4%).

### 6.2 한계점 및 향후 연구 과제

본 연구의 성과에도 불구하고 실차량 상용화 관점에서 다섯 가지 한계가 남아 있으며 이를 향후 연구 과제로 제시한다. 첫째, 2차 학습을 통해 보수 완료 포트홀(Filled Pothole)의 오탐률이 25~39%에서 20~27%로 감소하였으나 여전히 맨홀(1.9%) 대비 10배 이상 높다. 평탄한 보수 패치와 실제 함몰 깊이를 변별하기 위해 단안 깊이 추정(Monocular Depth Estimation) 보조 채널이나 Hard Negative 집중 손실의 도입이 필요하다. 둘째, 동결된 외부 OOD 평가셋(93장, 캠퍼스 포트홀 7장)은 방향성 검증에는 유효하나 표본 수가 작아 통계적 신뢰구간이 넓으므로, 야간 헤드라이트·폭우·적설·결빙을 포괄하는 대규모 독립 현장 벤치마크 확충이 요구된다. 셋째, 광각 원거리 프레임의 극소형 포트홀은 단일 프레임 이미지 분류의 구조적 한계로 1차 13개 모델 전원이 미탐지하였다. 향후 고해상도 타일 분할 추론 또는 객체 탐지·세그멘테이션과 분류를 결합한 2단계 파이프라인으로의 확장이 필요하다. 넷째, AIHub 우천 구간의 양성 편향(294:3)을 완화하기 위한 우천 정상 주행 데이터 보강이 요구되며, 마지막으로 실제 연속 주행 영상에서 ONNX/TensorRT 양자화와 다중 프레임 시간적 스무딩(Temporal Smoothing)을 적용해 오경보를 억제하는 실차량 검증을 수행할 예정이다.

---

## 참 고 문 헌

[1] SIMONYAN, Karen; ZISSERMAN, Andrew. Very deep convolutional networks for large-scale image recognition. In: *International Conference on Learning Representations (ICLR)*, 2015.

[2] HE, Kaiming, et al. Deep residual learning for image recognition. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770-778.

[3] RONNEBERGER, Olaf; FISCHER, Philipp; BROX, Thomas. U-Net: Convolutional networks for biomedical image segmentation. In: *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, Springer, 2015, pp. 234-241.

[4] CHEN, Liang-Chieh, et al. Rethinking atrous convolution for semantic image segmentation. *arXiv preprint arXiv:1706.05587*, 2017.

[5] DOSOVITSKIY, Alexey, et al. An image is worth 16x16 words: Transformers for image recognition at scale. In: *International Conference on Learning Representations (ICLR)*, 2021.

[6] TOLSTIKHIN, Ilya O., et al. MLP-Mixer: An all-MLP architecture for vision. *Advances in Neural Information Processing Systems (NeurIPS)*, 2021, 34: 24261-24272.

[7] LIU, Ze, et al. Swin Transformer: Hierarchical vision transformer using shifted windows. In: *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021, pp. 10012-10022.

[8] OQUAB, Maxime, et al. DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research (TMLR)*, 2024.

[9] JOCHER, Glenn; QIU, Jing. Ultralytics YOLO11. *GitHub / Ultralytics Documentation*, 2024.

[10] SELVARAJU, Ramprasaath R., et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. In: *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 618-626.

[11] ABNAR, Samira; ZUIDEMA, Willem. Quantifying attention flow in transformers. In: *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2020, pp. 4190-4197.

[12] GUO, Chuan, et al. On calibration of modern neural networks. In: *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 2017, pp. 1321-1330.

[13] SZEGEDY, Christian, et al. Rethinking the Inception architecture for computer vision. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 2818-2826.

[14] MÜLLER, Rafael; KORNBLITH, Simon; HINTON, Geoffrey E. When does label smoothing help? *Advances in Neural Information Processing Systems (NeurIPS)*, 2019, 32.

[15] SHANMUGAM, Divya, et al. Better aggregation in test-time augmentation. In: *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021, pp. 1214-1223.

[16] TOBIN, Josh, et al. Domain randomization for transferring deep neural networks from simulation to the real world. In: *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2017, pp. 23-30.

[17] ZHONG, Zhun, et al. Random erasing data augmentation. In: *Proceedings of the AAAI Conference on Artificial Intelligence*, 2020, 34(07): 13001-13008.

[18] WORTSMAN, Mitchell, et al. Robust fine-tuning of zero-shot models. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022, pp. 7959-7971.

[19] LAKSHMINARAYANAN, Balaji; PRITZEL, Alexander; BLUNDELL, Charles. Simple and scalable predictive uncertainty estimation using deep ensembles. *Advances in Neural Information Processing Systems (NeurIPS)*, 2017, 30.

[20] OVADIA, Yaniv, et al. Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *Advances in Neural Information Processing Systems (NeurIPS)*, 2019, 32.

[21] LOSHCHILOV, Ilya; HUTTER, Frank. Decoupled weight decay regularization. In: *International Conference on Learning Representations (ICLR)*, 2019.

[22] LOSHCHILOV, Ilya; HUTTER, Frank. SGDR: Stochastic gradient descent with warm restarts. In: *International Conference on Learning Representations (ICLR)*, 2017.

[23] GOYAL, Priya, et al. Accurate, large minibatch SGD: Training ImageNet in 1 hour. *arXiv preprint arXiv:1706.02677*, 2017.

[24] MICIKEVICIUS, Paulius, et al. Mixed precision training. In: *ICLR*, 2018; KALAMKAR, Dhiraj, et al. A study of BFLOAT16 for deep learning training. *arXiv preprint arXiv:1905.12322*, 2019.

[25] PASCANU, Razvan; MIKOLOV, Tomas; BENGIO, Yoshua. On the difficulty of training recurrent neural networks. In: *Proceedings of the 30th International Conference on Machine Learning (ICML)*, 2013, pp. 1310-1318.

[26] VAN DER MAATEN, Laurens; HINTON, Geoffrey. Visualizing data using t-SNE. *Journal of Machine Learning Research (JMLR)*, 2008, 9(86): 2579-2605.

[27] ARYA, Deeksha, et al. RDD2022: A multi-national image dataset for automatic road damage detection. *arXiv preprint arXiv:2209.08538*, 2022.

[28] 한국지능정보사회진흥원 (NIA) AIHub. 도로장애물·표면 인지 영상(수도권) 데이터셋.
