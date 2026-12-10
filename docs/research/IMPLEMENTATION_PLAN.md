<!-- knowledge: {"id":"doc_359f8cbc-5edd-4f4e-801c-582fc00013b2","status":"확정","checked":"2026-12-10","sources":["EXPERIMENT_PLAN.md","DECISIONS.md","DATASETS.md","../../SPEC.md"],"aliases":["구현 계획서","implementation plan","워크스트림"],"supersedes":[],"references":[{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_9ccc7230-ce97-48c8-959f-00dc712fde47","relation":"based_on"},{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"links_to"}]} -->
# 상세 구현 계획서 (Implementation Plan)

확인일: 2026-12-10

확정된 본 실험 설계서([EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)) 및 의사결정([D01~D09](DECISIONS.md))을 코드로 구현하기 위한 5개 워크스트림(WS 1~5)과 공통 계약을 정의합니다.

## 1. 아키텍처 및 공통 계약

- **3계층 Dataset (`CombinedRoadDataset`)**:
  - `ManifestDataset(..., source="aihub")`와 `ManifestDataset(..., source="rdd2022")`를 내부에 보관하고, 학습 시 통합 `Dataset`으로 단일 `DataLoader`·`EpochSampler`·10분 체크포인트 재개를 그대로 유지한다.
  - 시각화·분석 시 `dataset.aihub`, `dataset.rdd`, `dataset.make_loader(source=...)`, `dataset.get_by_path(path)`, `dataset.subset_by_paths(paths)`로 출처별·고정 이미지별 결정론적 접근을 지원한다.
  - 향후 직접 촬영 사진 등 신규 출처 추가 시 `dataset.datasets[source_name]`으로 확장 가능하다(현재 ~700장 직접 촬영 사진 통합은 [U04](../state/open-items.md)로 보류).
- **XAI 동일 이미지 고정 앵커 (`viz_anchors.json`)**:
  - `test` split에서 대표 포트홀(AIHub/RDD), 맨홀, 보수 포트홀, 크랙, 일반 노면 경로를 결정론적으로 선정해 `viz_anchors.json`에 고정 저장하고, 6개 모델 XAI 비교 시 `subset_by_paths`로 완전히 동일한 이미지를 로드한다.
- **공통 헤드 및 백본 규격**:
  - 전 백본 공통 헤드: `CommonHead(D, 2) = LayerNorm(D) -> Dropout(0.1) -> Linear(D, 2)`.
  - `BackboneClassifier` 및 `ViTClassifier` 모두 `forward_features(x) -> (B, D)`와 `forward(x) -> (B, 2)`를 제공한다.
  - 백본별 정규화(`mean`/`std`): `vit_b16`·`vit_tiny_smoke`·`mixer_b16`은 `(0.5, 0.5, 0.5)`, `vgg16_bn`·`resnet50`·`swin_base`·`dinov2_vitb14`는 ImageNet `(0.485, 0.456, 0.406) / (0.229, 0.224, 0.225)`.

## 2. 워크스트림별 구현 범위 (WS 1~5)

| 워크스트림 | 대상 파일 | 핵심 구현 내용 |
| :---: | --- | --- |
| **WS 1** | `roadcls/bboxes.py`, `scripts/extract_bboxes.py`, `roadcls/data.py` | 원본 라벨 기반 `data/bboxes.json` 추출(`train`-only 포트홀 크기 분포), `SymmetricBBoxCropper`(1.5~6×, 100% 포함, `min_crop_px=64`, Normal 대칭 크롭), `CombinedRoadDataset` 및 `val`/`test` 크롭 차단 가드, `--preview-grid` 검수 |
| **WS 2** | `requirements.txt`, `roadcls/model.py`, `roadcls/experiments.py`, `roadcls/predict.py` | `timm` 추가, 6개 pretrained 백본(`vit_b16`, `vgg16_bn`, `resnet50`, `mixer_b16`, `swin_base`, `dinov2_vitb14`) + `CommonHead`, `safe_augment_transform`(`A1`), `bbox_post_transform`, `EXPERIMENTS[1..10]` 등록, `predict.py` 다중 백본 호환 |
| **WS 3** | `roadcls/config.py`, `roadcls/checkpoint.py`, `roadcls/trainer.py`, `roadcls/jobs_runner.py`, `jobs.py`, `roadcls/__init__.py` | `epochs=15`, step-level `1ep Linear Warmup -> Cosine Annealing (eta_min=1e-6)`, `GradClip(1.0)`, `grad_accum_steps`, `lr=3e-5` 통일(`Exp 1`만 `1e-3`), 스케줄러 상태 체크포인트 저장·복원, `test_predictions.csv` 및 `infer_ms` 저장, CLI 옵션 확장 |
| **WS 4** | `roadcls/metrics.py`, `scripts/record_run.py`, `notebooks/analyze.ipynb`, `tests/test_*.py` | `compute_prob_metrics`(PR-AUC/ROC-AUC/ECE), `compute_slice_metrics`(맨홀·보수·크랙/면적·개수/환경/7개국), `bootstrap_f1_ci`, `mcnemar_test` 추가(선정 기준은 전체 F1 단일 유지), `record_run.py` 컬럼 확장, 오프라인 신규 테스트 3종 |
| **WS 5** | `roadcls/xai.py`, `roadcls/viz.py`, `scripts/generate_figures.py` | 6모델 통합 XAI(CNN·MLP-Mixer·ViT·Swin·DINOv2 공간 시선 + 내부 커널/필터/어텐션/Token-Mixing 가중치 + `extract_embeddings` + `viz_anchors.json`), 11개 주제별 통합 Subplot(`fig01`~`fig11`, 300 dpi) 및 일괄 생성 CLI |

## 3. 검증 분담 및 현황

- **로컬 워크스페이스(구현 PC — 완료)**: 전체 Python 파일 `py_compile`, `roadcls.__all__` 82개 심볼 로드, `notebooks/analyze.ipynb` JSON 검증, `.venv` `pytest` **175 passed / 15 skipped** (`timm` 미설치 항목만 스킵), Doc Memory 동기화·무결성 검사(`document-sync.cjs check`, `memory.cjs check`), `git diff --check` 통과.
- **연구 PC (RTX 3060, `.venv` — 대기)**: `pip install timm`, 전체 `pytest`(190건), `scripts/extract_bboxes.py --preview-grid` 검수, 6개 백본 pretrained 1-step 스모크, PC A/B 본 실험 실행 및 `scripts/record_run.py` + `scripts/generate_figures.py` 구동.
