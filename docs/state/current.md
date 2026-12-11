<!-- knowledge: {"id":"doc_4b4be1e7-54e7-43bf-b913-9d9b95f8ff41","status":"확정","checked":"2026-12-10","sources":["open-items.md","../INDEX.md","../research/DATASETS.md","../research/DECISIONS.md","../research/EXPERIMENT_LOG.md"],"aliases":["현재 상태","current state"],"supersedes":[],"references":[{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"based_on"},{"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","relation":"based_on"},{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"links_to"},{"id":"doc_359f8cbc-5edd-4f4e-801c-582fc00013b2","relation":"links_to"},{"id":"doc_f6df7308-029f-41e7-bd9b-5f26cd8cea12","relation":"links_to"}]} -->
# RoadCls 현재 상태

기준일: 2026-12-12

이 파일은 6 KiB 이하로 유지합니다. 과거 이력은 `docs/logs/` 또는 `docs/archive/`로 옮깁니다.

## 요약

- 파이프라인(`roadcls/`, `build.py`, `jobs.py`, Windows 자동 재개, 중단 재개·진행률) 구현 및 RTX 3060 연구 PC 실기 검증 완료.
- **Stage 2 기준 데이터셋(DS-02) 확정 및 번들 생성 완료**: 총 62,951장 (`train` 44,065 / `val` 9,443 / `test` 9,443; AIHub 28,242 [44.9%] + RDD2022 34,709 [55.1%]), `dataset_id=a8fb76ea07fe125dd5ba6c1b864585b280a7f57ff5b457d65423c25b0806955e`, 번들 `roadcls_stage2.tar` (5.45 GB, 62,954파일).
- 파일럿 1에폭 ViT-B/16 Linear Probe 검증 완료(전체 F1 `0.6397`, RDD2022 F1 `0.6437`, AIHub F1 `0.6047` / Normal FPR `76.1%`).
- Doc Memory 기반 로컬 문서·연구 관리 체계(`scripts/*.cjs`, `scripts/record_run.py`, `docs/research/`) 설치 완료.
- **1차 본 연구 설계·구현 완료 ([D03~D11](../research/DECISIONS.md), [EXPERIMENT_PLAN.md](../research/EXPERIMENT_PLAN.md), [IMPLEMENTATION_PLAN.md](../research/IMPLEMENTATION_PLAN.md))**:
  - 전 모델 pretrained + `CommonHead`, `15 epochs`, `1ep Warmup + Cosine (min 1e-6)`, 파인튜닝 공통 LR `3e-5` (`Linear Probe`만 `1e-3`), `A1` 증강, `bs=32`, **전체 통합 F1 단일 기준**.
  - WS 1~5 전체 구현(`CombinedRoadDataset`, `SymmetricBBoxCropper`, 9종 백본·XAI, 11+1종 통합 Subplot, `bboxes.json` 번들 편입, `jobs.py logs -f`, `eval_ood.py`, 레거시 6파일 정리) 및 로컬·연구 PC 테스트 통과.
- **1차 본 실험 13/13 전체 완료 및 시각화(`fig01`~`fig11`, 9모델 XAI·t-SNE) 생성 완료 ([EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md), [results.csv](../research/results.csv))**:
  - **DS-02 정확도 1위**: `swin_base_full` (**Test F1 `0.8527`**, AIHub `0.8765`/FPR `6.7%`, RDD `0.8150`/FPR `4.1%`, `<0.1%` 소형 Recall `73.3%`, `3.44 ms/img`).
  - **DS-02 효율 파레토 1위**: `yolo11m_seg_full` (**Test F1 `0.8214` 4위**, `18.65M`, **전체 최속 `0.90 ms/img`**, 소형 Recall `73.3%` 공동 1위).
- **1차 외부 현장 OOD 평가 완료 (`U04` 종료, `images/` 정제 93장, `ood_summary.csv`, `fig12_ood_evaluation.png`)**:
  - 구성: 블랙박스 정상 25 + 캠퍼스 우천 스마트폰 28(정상 21 / 포트홀 7) + 웹 포장 포트홀 40 (`normal` 46 / `pothole` 47, Opus 5.5 High 100장 전수 감사 후 비포장 4·모호 7 삭제 + 사용자 확정 7장 반영).
  - **OOD 고정 `t=0.5` 1위**: `ViT-B/16 384px` (`0.6747`), **2위**: `ViT-B/16 BBox-Crop` (`0.6437`, val `t*` `0.7027` 1위, Δ`-0.056` 최소 — 양방향 스케일 시프트 입증).
  - **OOD 분리력(ROC/PR-AUC) 1위**: `Swin-B` (ROC `0.812`, PR `0.815`, Oracle `0.7957 @ t=0.0005` — 캘리브레이션 시프트).
  - **한국 캠퍼스(`school_phone` 28장) 1·2위**: `YOLO11m-seg` (F1 `0.500`, FPR `9.5%`) / `Swin-B` (F1 `0.462`, FPR `14.3%`).
- **2차 실험 설계 확정 및 코드 구현 완료 ([D12](../research/DECISIONS.md), [EXPERIMENT_PLAN.md](../research/EXPERIMENT_PLAN.md))**:
  - 상위 3백본(`Swin-B`, `ViT-B/16 384px`, `YOLO11m-seg`) · Stage 2A(`scripts/eval_phase2a.py`: Temp Scaling, 4-View TTA, 이종 앙상블) + Stage 2B(`Exp 14~17`: `A2_ood`, `Mixed-Scale p=0.25`, `Label Smoothing 0.1`, `WD 0.05`, `head_dropout 0.2`, `best_valloss.pth` 이중 저장, `scripts/eval_wise_ft.py`); Stage 2C 기각(`images/` 93장 동결).

## 다음 작업

1. **`CVMAIN`에서 Stage 2A 즉시 실행**(`scripts/eval_phase2a.py` — 1차 가중치로 Temperature Scaling·TTA·앙상블 ~5분 검증).
2. **연구 PC 3대에서 Stage 2B(`Exp 14~17`) 병렬 학습** (`CVSUB1` 14, `CVMAIN` 15·16, `CVSUB2` 17) → `eval_ood.py`·`eval_wise_ft.py`·`eval_phase2a.py` 실행 및 기록([U06](open-items.md)).
3. 웹 시연 앱(`roadcls/demo.py`·`web/`, [demo-web.md](../workflows/demo-web.md)) GPU·ngrok 실기 검증 및 최종 보고서·발표 작성.

## 미확인·미결정 항목

- 자세한 목록은 [미해결 항목](open-items.md)을 확인하세요.

## 참고

- [문서 인덱스](../INDEX.md)
- [데이터셋 이력](../research/DATASETS.md)
- [의사결정 로그](../research/DECISIONS.md)
- [실험 로그](../research/EXPERIMENT_LOG.md)
