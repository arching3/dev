<!-- knowledge: {"id":"doc_4b4be1e7-54e7-43bf-b913-9d9b95f8ff41","status":"확정","checked":"2026-12-10","sources":["open-items.md","../INDEX.md","../research/DATASETS.md","../research/DECISIONS.md","../research/EXPERIMENT_LOG.md"],"aliases":["현재 상태","current state"],"supersedes":[],"references":[{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"based_on"},{"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","relation":"based_on"},{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"links_to"},{"id":"doc_359f8cbc-5edd-4f4e-801c-582fc00013b2","relation":"links_to"},{"id":"doc_f6df7308-029f-41e7-bd9b-5f26cd8cea12","relation":"links_to"}]} -->
# RoadCls 현재 상태

기준일: 2026-12-11

이 파일은 6 KiB 이하로 유지합니다. 과거 이력은 `docs/logs/` 또는 `docs/archive/`로 옮깁니다.

## 요약

- 파이프라인(`roadcls/`, `build.py`, `jobs.py`, Windows 자동 재개, 중단 재개·진행률) 구현 및 RTX 3060 연구 PC 실기 검증 완료.
- **Stage 2 기준 데이터셋(DS-02) 확정 및 번들 생성 완료**: 총 62,951장 (`train` 44,065 / `val` 9,443 / `test` 9,443; AIHub 28,242 [44.9%] + RDD2022 34,709 [55.1%]), `dataset_id=a8fb76ea07fe125dd5ba6c1b864585b280a7f57ff5b457d65423c25b0806955e`, 번들 `roadcls_stage2.tar` (5.45 GB, 62,954파일).
- 파일럿 1에폭 ViT-B/16 Linear Probe 검증 완료(전체 F1 `0.6397`, RDD2022 F1 `0.6437`, AIHub F1 `0.6047` / Normal FPR `76.1%`).
- Doc Memory 기반 로컬 문서·연구 관리 체계(`scripts/*.cjs`, `scripts/record_run.py`, `docs/research/`) 설치 완료.
- **본 연구 설계 전체 확정 완료 ([D03~D08](../research/DECISIONS.md), [EXPERIMENT_PLAN.md](../research/EXPERIMENT_PLAN.md))**:
  - 전 모델 pretrained, 10개 실험(Part 1 4대 아키텍처 / Part 2 Swin-B·DINOv2-B/14 / Part 3 ViT 전이범위·384px / Part 4 온라인 대칭 BBox 1.5~6× 크롭 `M1`+`E1`).
  - 학습: `15 epochs`, **`1ep Linear Warmup + Cosine Annealing (min 1e-6)`**, **파인튜닝(`Exp 2~10`) 공통 초기 LR `3e-5` 통일**(`Exp 1 Linear Probe`만 `1e-3`), `A1` 안전 증강, `CrossEntropyLoss`, `AdamW(wd=0.01)`, `GradClip 1.0`, 유효 배치 `32`, EarlyStopping 미사용.
  - 평가·시각화: **전체 통합 F1 단일 평가 기준**, 나머지 지표·통계 신뢰도는 측정·시각화 전용; **총 11개 주제별 통합 Subplot + 6모델 전체 XAI**(CNN·비-CNN 공통 공간 시선 및 내부 필터/가중치/어텐션).

- **상세 구현 계획(WS 1~5) 전체 코드 구현 및 로컬 검증 완료 ([IMPLEMENTATION_PLAN.md](../research/IMPLEMENTATION_PLAN.md), [D09](../research/DECISIONS.md))**:
  - WS 1: `roadcls/bboxes.py`, `scripts/extract_bboxes.py`, `roadcls/data.py` (`CombinedRoadDataset`, `SymmetricBBoxCropper`, `val`/`test` 크롭 차단).
  - WS 2+3: `requirements.txt`(`timm`), 6 pretrained 백본 + `CommonHead`, `EXPERIMENTS[1..10]`, Warmup+Cosine 스케줄러, `GradClip(1.0)`, `grad_accum_steps`, 체크포인트 재개, `test_predictions.csv` 및 `infer_ms`.
  - WS 4: `roadcls/metrics.py`(PR-AUC/ROC-AUC/ECE/슬라이스/부트스트랩 95% CI/McNemar), `scripts/record_run.py`, `notebooks/analyze.ipynb`, 신규 테스트 3종.
  - WS 5: `roadcls/xai.py`(6모델 통합 XAI·`viz_anchors.json`·`extract_embeddings`), `roadcls/viz.py`(11개 주제별 통합 Subplot), `scripts/generate_figures.py`.
  - 로컬 검증: `.venv` `pytest` **`175 passed, 15 skipped`**(`timm` 미설치 분만 스킵), `roadcls.__all__` 82개 심볼 로드, `py_compile`, `git diff --check` 통과; 연구 PC 전체 검증(`timm` 포함) 통과 완료.
- **추가 결정 ([D10](../research/DECISIONS.md))**: `roadcls/bundle.py`·`scripts/extract_bboxes.py`·`build.py` 확장(`bboxes.json` 번들 편입, 기존 `.tar` 자동 탐지·해제), `jobs.py logs -f`/`status --watch` 추가, 발표용 학습과정 스크린샷(`logs_images/`) 커밋, 레거시 루트 6개 스크립트 삭제 완료(`U01`~`U03` 해결).
- **실전 GPU 스모크 통과 및 3대 연구 PC 본 실험 가동 중 ([EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md))**:
  - 10개 실험 pretrained 1-step `bf16` VRAM 피크 전부 통과(최대 `4.96 GB` Swin-B / `3.94 GB` ViT-384).
  - 1-epoch E2E(`vit_b16_full_bbox_crop`): Overall F1 `0.7408`, PR-AUC `0.8279`, ROC-AUC `0.9303`, ECE `0.0221`, AIHub Normal FPR `5.45%`(맨홀 `2.29%`, 보수 `21.89%`), 7종 산출물 + XAI/Subplot 검수 완료.
  - 현재 3대 PC에서 15 epochs 본 실험 병렬 학습 진행 중 (`CVMAIN`: `3 9`, `CVSUB1`: `4 5 6 7`, `CVSUB2`: `1 2 8 10`).
- **Part 5 추가 실험 구현 완료 ([D11](../research/DECISIONS.md))**: `11 unet_resnet50_full`, `12 deeplabv3_resnet50_full`, `13 yolo11m_seg_full` 백본·XAI·시각화·레코더·오프라인 테스트(`98 passed, 20 skipped`).

## 다음 작업

0. 웹 시연 앱 구현: `roadcls/demo.py`·`web/`, 모델 선택·업로드·추론 시간·XAI·Weight map·레이어 흐름·가림 실험·Extreme A/B 비교. 실제 이미지 445장(임의 라벨)과 저장소 `runs/` 사용, VGG16-BN·ViT full CPU 추론 확인. 실행과 검증 범위는 [웹 시연 안내](../workflows/demo-web.md) 참고. 연구 PC GPU·전체 모델·ngrok 접속 검증은 남아 있다.
1. *(유휴 PC 발생 시)* `git pull` + `pip install ultralytics` 후 Part 5 추가 실험 `11`, `12`, `13` 실행.
2. *(학습 중 병행 가능)* 직접 촬영 OOD 평가셋(`학교.zip` 64장 + `data.zip/crack` 69장) 라벨 확정 및 `scripts/eval_ood.py` 준비([U04](open-items.md)).
3. *(학습 완료 후)* `record_run.py --all --include-predictions` 취합 + `best.pth` `CVMAIN` 집결 후 `generate_figures.py --suites all` 생성, DS-02 vs OOD 비교 및 [EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md) 최종 결론 작성.

## 미확인·미결정 항목

- 자세한 목록은 [미해결 항목](open-items.md)을 확인하세요.

## 참고

- [문서 인덱스](../INDEX.md)
- [데이터셋 이력](../research/DATASETS.md)
- [의사결정 로그](../research/DECISIONS.md)
- [실험 로그](../research/EXPERIMENT_LOG.md)
