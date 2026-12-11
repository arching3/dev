<!-- knowledge: {"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","status":"확정","checked":"2026-12-10","sources":["DATASETS.md","DECISIONS.md","results.csv"],"aliases":["실험 로그","experiment log","results"],"supersedes":[],"references":[{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"links_to"}]} -->
# 실험 로그 (Experiment Log)

확인일: 2026-12-11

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
| 1 | `vit_b16_linear_probe` | P3 | ViT-B/16 (`0`) | 224 | A1 | CVSUB2 | - | - | - | - | 학습중 |
| 2 | `vit_b16_last4` | P3 | ViT-B/16 (`4`) | 224 | A1 | CVSUB2 | - | - | - | - | 학습중 |
| 3 | `vit_b16_full` | P1·P2·P3 | ViT-B/16 (Full) | 224 | A1 | CVMAIN | - | - | - | - | 학습중 |
| 4 | `vgg16_bn_full` | P1 | VGG16-BN (GAP) | 224 | A1 | CVSUB1 | - | - | - | - | 학습중 |
| 5 | `resnet50_full` | P1 | ResNet-50 (V2) | 224 | A1 | CVSUB1 | - | - | - | - | 학습중 |
| 6 | `mixer_b16_full` | P1 | MLP-Mixer-B/16 | 224 | A1 | CVSUB1 | - | - | - | - | 학습중 |
| 7 | `swin_base_full` | P2 | Swin-B | 224 | A1 | CVSUB1 | - | - | - | - | 학습중 |
| 8 | `dinov2_vitb14_full` | P2 | DINOv2-B/14 | 224 | A1 | CVSUB2 | - | - | - | - | 학습중 |
| 9 | `vit_b16_384` | P3 | ViT-B/16 (Full) | 384 | A1 | CVMAIN | - | - | - | - | 학습중 |
| 10 | `vit_b16_full_bbox_crop` | P4 | ViT-B/16 *(or 1위)* | 224 | A1+BBox | CVSUB2 | - | - | - | - | 학습중 |
| 11 | `unet_resnet50_full` | P5 | U-Net (ResNet-50) | 224 | A1 | 유휴 PC | - | - | - | - | 대기 |
| 12 | `deeplabv3_resnet50_full` | P5 | DeepLabV3-R50 (COCO) | 224 | A1 | 유휴 PC | - | - | - | - | 대기 |
| 13 | `yolo11m_seg_full` | P5 | YOLO11m-seg (COCO) | 224 | A1 | 유휴 PC | - | - | - | - | 대기 |
