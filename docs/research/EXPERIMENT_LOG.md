<!-- knowledge: {"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","status":"확정","checked":"2026-12-10","sources":["DATASETS.md","DECISIONS.md","results.csv"],"aliases":["실험 로그","experiment log","results"],"supersedes":[],"references":[{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"links_to"}]} -->
# 실험 로그 (Experiment Log)

확인일: 2026-12-12

정량 원본 집계는 [results.csv](results.csv)와 `docs/research/runs/<run_id>/`에 저장하며, 이 문서는 단계별 가설·핵심 수치·해석·다음 액션을 기록합니다.

## Pilot: 파이프라인·RTX 3060 실기 검증 (DS-01)

- **목적**: GPU 학습(`bf16`), 데이터 로더, 큐(`jobs.py`), 출처별 분리 평가(`by_source`)의 End-to-End 동작 확인.
- **실행**: `vit_b16_linear_probe_20261208_002822` (DS-01 35,784장, ViT-B/16 `train_blocks=0`, trainable `1,538 / 85,800,194`, `epochs=1`, `bs=32`, `lr=1e-3`, RTX 3060 `bf16`, `144.8s/epoch`).

| 범위 | 평가 장수 | Acc | Prec | Rec | F1 | Normal FPR | 혼동 행렬 `[[TN,FP],[FN,TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Overall** | 5,368 | 85.90% | 0.6795 | 0.6043 | 0.6397 | 7.45% | `[[3939, 317], [440, 672]]` |
| **RDD2022** | 5,207 | 87.09% | 0.6828 | 0.6088 | 0.6437 | 6.70% | `[[3928, 282], [390, 607]]` |
| **AIHub** | 161 | 47.20% | 0.6500 | 0.5652 | 0.6047 | **76.09%** | `[[11, 35], [50, 65]]` |

- **핵심 관찰**:
  1. 백본 동결 1에폭만으로 전체 F1 `0.6397` 도달 → 데이터·라벨·전처리·GPU 학습 파이프라인 정상 검증.
  2. AIHub 정상(맨홀·보수 포트홀) 46장 중 35장(76.1%)을 포트홀로 오탐. Hard Negative 난이도와 파일럿 도메인 편향(AIHub 3%, 양성비 71.4%)의 영향으로 확인됨.
- **후속 조치**: DS-02(Stage 2, 62,951장) 구축 완료([D01](DECISIONS.md)).

---

## Pre-Run GPU Smoke 검증 (DS-02, 2026-12-11)

- **1단계 (10개 실험 전체 Pretrained 1-Step `bf16` VRAM 피크, RTX 3060 12GB)**: 10/10 `[OK]` 통과 — 최소 `0.49 GB`(`Exp 1`), `2.80 GB`(`Exp 3`/`10`), `3.46 GB`(`Exp 8` DINOv2), `3.94 GB`(`Exp 9` 384px `bs=16×2`), 최대 `4.96 GB`(`Exp 7` Swin-B).
- **2단계 (격리 1-Epoch E2E, `vit_b16_full_bbox_crop_20261211_010443` in `runs_smoke/`)**:
  - **속도**: `432.5s/epoch` (~7.2분), 추론 `2.13 ms/img`, 7종 산출물(`best.pth`, `last.pth`, `config.json`, `host.json`, `history.csv`, `metrics.json`, `test_predictions.csv` 9,443행) + XAI·Subplot(`fig01`/`03`/`04`/`06`/`07`) 생성 검증 완료.
  - **1-Epoch DS-02 Test 결과 (9,443장)**: Overall F1 **`0.7408`** (95% CI `[0.7266, 0.7533]`, `t*=0.40` F1 `0.7515`), Acc `86.17%`, PR-AUC `0.8279`, ROC-AUC `0.9303`, ECE `0.0221`.
  - **출처별**: AIHub F1 **`0.7711`** / Normal FPR **`5.45%`** (맨홀 `2.29%`, 크랙 `5.99%`, **보수 포트홀 `21.89%`**) · RDD2022 F1 **`0.7029`** / Normal FPR `10.86%`.
  - **EDA(`fig06`) 핵심 발견**: ① 포트홀 면적 중앙값 AIHub `0.0039` vs RDD2022 `0.0529`(13.6배 차이), ② AIHub `Rain` 구간은 Test `294:3`으로 양성 편향(우천 `학교.zip` OOD 평가 근거), ③ RDD2022 `Czech`/`Norway`/`United_States`는 포트홀 0% vs `Japan` 55%.

---

## 본 실험 (DS-02, 최종 확정 — [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md))

- **확정 기준**: DS-02 (`a8fb76ea...`, 62,951장), 전 모델 `pretrained=True`, 공통 헤드(`LN -> Dropout(0.1) -> Linear(D, 2)`), `15 epochs`, `1ep Warmup + Cosine (min 1e-6)`, 파인튜닝(`Exp 2~10`) 공통 LR `3e-5` (`Exp 1`만 `1e-3`), `A1` 안전 증강, 유효 배치 `32`, 평가 기준 = **전체 통합 F1 단일 기준** ([D03~D10](DECISIONS.md)).
- **결과 적재 절차**: 실행 완료 후 `python scripts/record_run.py --all --include-predictions` → `CVMAIN`에 10개 `best.pth` 집결 후 `python scripts/generate_figures.py --suites all` → 본 문서 해석 추가 → `node scripts/document-sync.cjs sync && node scripts/memory.cjs check`.

| 번호 | 실험 Key | 파트 | 백본 | 해상도 | 증강 | PC | Run ID | Test 전체 F1 (메인) | AIHub F1 / FPR | RDD F1 / FPR | 상태 |
| :---: | --- | :---: | --- | :---: | --- | :---: | --- | ---: | ---: | ---: | :---: |
| 1 | `vit_b16_linear_probe` | P3 | ViT-B/16 (`0`) | 224 | A1 | CVSUB2 | `vit_b16_linear_probe_20261211_013128` | `0.6555` | `0.6948` / `16.6%` | `0.5983` / `11.5%` | 완료 |
| 2 | `vit_b16_last4` | P3 | ViT-B/16 (`4`) | 224 | A1 | CVSUB2 | `vit_b16_last4_20261211_021601` | `0.7997` | `0.8147` / `12.0%` | `0.7768` / `6.6%` | 완료 |
| 3 | `vit_b16_full` | P1·P2·P3 | ViT-B/16 (Full) | 224 | A1 | CVMAIN | `vit_b16_full_20261211_013136` | `0.8240` | `0.8482` / `8.2%` | `0.7864` / `5.2%` | 완료 |
| 4 | `vgg16_bn_full` | P1 | VGG16-BN (GAP) | 224 | A1 | CVSUB1 | `vgg16_bn_full_20261211_013115` | `0.7788` | `0.7871` / `13.4%` | `0.7658` / `6.0%` | 완료 |
| 5 | `resnet50_full` | P1 | ResNet-50 (V2) | 224 | A1 | CVSUB1 | `resnet50_full_20261211_030340` | `0.7982` | `0.8047` / `12.1%` | `0.7879` / `4.9%` | 완료 |
| 6 | `mixer_b16_full` | P1 | MLP-Mixer-B/16 | 224 | A1 | CVSUB1 | `mixer_b16_full_20261211_035115` | `0.7946` | `0.8090` / `8.5%` | `0.7719` / `4.4%` | 완료 |
| 7 | `swin_base_full` | P2 | Swin-B | 224 | A1 | CVSUB1 | `swin_base_full_20261211_050839` | **`0.8527`** | **`0.8765` / `6.7%`** | **`0.8150` / `4.1%`** | 완료 |
| 8 | `dinov2_vitb14_full` | P2 | DINOv2-B/14 | 224 | A1 | CVSUB2 | `dinov2_vitb14_full_20261211_031947` | `0.8202` | `0.8424` / `8.5%` | `0.7872` / `6.4%` | 완료 |
| 9 | `vit_b16_384` | P3 | ViT-B/16 (Full) | 384 | A1 | CVMAIN | `vit_b16_384_20261211_032126` | `0.8381` | `0.8580` / `8.4%` | `0.8074` / `5.3%` | 완료 |
| 10 | `vit_b16_full_bbox_crop` | P4 | ViT-B/16 (Full) | 224 | A1+BBox | CVSUB2 | `vit_b16_full_bbox_crop_20261211_052803` | `0.6994` | `0.7001` / `4.2%` | `0.6986` / `10.8%` | 완료 |
| 11 | `unet_resnet50_full` | P5 | U-Net (ResNet-50) | 224 | A1 | CVSUB1 | `unet_resnet50_full_20261211_185859` | `0.7965` | `0.8098` / `13.8%` | `0.7749` / `5.5%` | 완료 |
| 12 | `deeplabv3_resnet50_full` | P5 | DeepLabV3-R50 (COCO) | 224 | A1 | CVSUB2 | `deeplabv3_resnet50_full_20261211_185918` | `0.8093` | `0.8269` / `7.8%` | `0.7818` / `4.2%` | 완료 |
| 13 | `yolo11m_seg_full` | P5 | YOLO11m-seg (COCO) | 224 | A1 | CVMAIN | `yolo11m_seg_full_20261211_191003` | `0.8214` | `0.8381` / `12.4%` | `0.7942` / `5.2%` | 완료 |

### 파트별 핵심 해석 (13/13 전체 완료 기준, 2026-12-12)

- **종합 1위 — `swin_base_full` (`Test F1 = 0.8527`, 95% CI `[0.8411, 0.8631]`)**:
  - `vit_b16_full` (`0.8240`) 대비 `+2.87%p`(CI 비겹침, 유의), `vit_b16_384` (`0.8381`) 대비 `+1.46%p` 우위이며 AIHub(`0.8765`, 맨홀 FPR `3.1%`)와 RDD2022(`0.8150`) 양 도메인 모두 1위.
  - `4×4` 세밀 패치 + 계층적 Shifted-Window 구조 덕분에 `224px`에서도 `<0.1%` 소형 포트홀 Recall `73.3%`(`vit_b16_384`와 동률)를 약 2배 빠른 속도(`3.44 ms/img` vs `6.38 ms/img`)로 달성.
- **Part 1 (4대 아키텍처, 224px)**: `ViT-B/16` (`0.8240`) > `ResNet-50` (`0.7982`, 최속 `1.03 ms/img`) > `MLP-Mixer` (`0.7946`) > `VGG16-BN` (`0.7788`).
- **Part 2 (ViT 3대 변형)**: `Swin-B` (`0.8527`) > `ViT-B/16` (`0.8240`) ≈ `DINOv2-B/14` (`0.8202`) — 소형 도로 파손에서는 자기지도(SSL)보다 계층적 멀티스케일 귀납 편향이 결정적.
- **Part 3 (ViT 전이범위 & 해상도)**: `Linear` (`0.6555`) → `Last-4` (`0.7997`, `+14.4%p`) → `Full` (`0.8240`, `+2.4%p`) → `384px` (`0.8381`, `+1.4%p`, PR-AUC `0.9190`·ROC-AUC `0.9681` 최고) 단조 향상.
- **Part 4 (BBox 1.5~6× 크롭 아블레이션 — 부정적 결과 원인 규명)**:
  - `vit_b16_full_bbox_crop` (`0.6994`, `best_epoch=1/15`)이 대조군 `vit_b16_full` (`0.8240`) 대비 `-12.46%p` 하락.
  - `train` 50% 확대 크롭에 과적합(`train_acc 99.8%`)되어 **Train–Test Scale Shift**가 발생, 원본 전체 프레임 Test에서 `<0.1%` 소형 포트홀 Recall이 `43.7%`로 급락(반면 맨홀 FPR `1.7%`로 극단적 보수화). 테스트 시 멀티크롭 없이 학습만 줌인하면 역효과임을 정량 입증.
- **Part 5 (Segmentation/Detection → Classifier 전이 비교 — 매우 인상적 결과)**:
  - **`YOLO11m-seg (COCO-Seg)` (`0.8214`, `t*` `0.8249`)** > **`DeepLabV3-ResNet50 (COCO-Seg)` (`0.8093`)** > `ResNet-50` (`0.7982`) > `U-Net (ResNet-50 ImageNet)` (`0.7965`).
  - **U-Net vs DeepLabV3 vs ResNet-50**: 픽셀 마스크 지도 없이 무작위 U-Net 디코더만 추가하면(`0.7965`) 이득이 없으나, **COCO-Seg 사전학습 + ASPP(`DeepLabV3`)**는 `ResNet-50` 대비 `+1.11%p` 상승 및 AIHub 맨홀 FPR `7.7% → 4.2%`, 보수 FPR `34.1% → 26.3%` 개선.
  - **`YOLO11m-seg` 효율 파레토 압도적 1위**: 전체 **4위 F1 (`0.8214`, `DINOv2` 추월·`ViT-B/16` 동급)**을 `ViT-B/16`(85.8M)의 **1/4.6 크기(`18.65M`)**와 **전체 최속 `0.90 ms/img`**(Swin-B 대비 3.8배, ViT-384 대비 7.1배 빠름)로 달성! FPN/PANet `P3/P4/P5` 덕분에 **소형(`<0.1%`) 포트홀 Recall `73.3%` 공동 1위** 및 전체 Recall `84.55%` 1위 기록(단, 보수 포트홀 FPR `39.2%`로 보수성에서는 `Swin-B`에 양보).
- **최종 2축 결론**:
  - **정확도 최우선 (서버·정밀 분석)**: **`Swin-B`** (`F1 0.8527`, 양 도메인 1위, `3.44 ms/img`, 86.7M)
  - **실시간·엣지/차량 탑재 (효율 최강)**: **`YOLO11m-seg`** (`F1 0.8214`, 소형 Recall `73.3%` 공동 1위, **`0.90 ms/img`**, `18.65M`)
