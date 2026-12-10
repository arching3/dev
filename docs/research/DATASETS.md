<!-- knowledge: {"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","status":"확정","checked":"2026-12-10","sources":["../../PROJECT_PLAN.md","../../SPEC.md","../../data/README.md"],"aliases":["데이터셋 이력","datasets","stage2"],"supersedes":[],"references":[{"id":"doc_2f9542a5-00fa-4de7-aaa3-3cc389e5ea35","relation":"based_on"},{"id":"doc_9ccc7230-ce97-48c8-959f-00dc712fde47","relation":"based_on"}]} -->
# 데이터셋 버전 이력 (Datasets)

확인일: 2026-12-10

모든 실험은 동일 `dataset_id` 위에서 공정 비교하는 것을 원칙으로 합니다. 원본 데이터와 번들 파일은 Git 제외(`data/`)이며 Google Drive로 배포합니다.

## DS-02: Stage 2 기준 데이터셋 (현재 주력, 확정)

- **생성·검증일**: 2026-12-10 (연구 PC `D:\dev`, `build.py --data-only --verify-data` 통과)
- **`dataset_id`**: `a8fb76ea07fe125dd5ba6c1b864585b280a7f57ff5b457d65423c25b0806955e`
- **`manifest_sha256`**: `ae8fc811fcde73148531fc538f122429e1e1e5e8b6dcb73bd09a5d48cb6ccbc5`
- **번들**: `roadcls_stage2.tar` (`5,453,527,040 bytes` ≈ 5.45 GB / 5.08 GiB, `62,954`파일 = 이미지 62,951 + 메타 3; `D10`에 따라 `data/bboxes.json` 추출 후 재번들링 시 `bboxes.json`과 갱신된 `checksums.sha256`이 함께 포함되며 `dataset_id`는 불변)
- **전처리 정책**: 짧은 변 448px JPEG Q92, 소형 미확대(`upscale_small=False`), `seed=123`, `ratios=(0.70, 0.15, 0.15)`, AIHub Stage 2 (30 ZIP, `scripts/aihub_stage_order.json`) + RDD2022 전체, `max_per_drive=None`
- **무결성**: `checked_files=62,951`, 누락·해시 불일치·읽기 불가 모두 `0`건
  - `aihub`: 28,242장, 크기 min/med/max = `39.0 / 93.1 / 174.0 KB`, 표본 해상도 `796×448`
  - `rdd2022`: 34,709장, 크기 min/med/max = `9.5 / 72.6 / 179.2 KB`, 표본 해상도 `448×448`

| 출처 | Train (70.0%) | Val (15.0%) | Test (15.0%) | 합계 (비중) | 양성비 (`pothole`) | 그룹 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AIHub (KR)** | 19,770 (`12,429` / `7,341`) | 4,236 (`2,663` / `1,573`) | 4,236 (`2,663` / `1,573`) | 28,242 (44.9%) | 37.13% | 1,829 drives |
| **RDD2022 (7개국)** | 24,295 (`19,645` / `4,650`) | 5,207 (`4,210` / `997`) | 5,207 (`4,210` / `997`) | 34,709 (55.1%) | 19.15% | 34,709 |
| **전체** | **44,065** | **9,443** | **9,443** | **62,951 (100%)** | **27.21%** (`45,820` / `17,131`) | **36,538** |

- **RDD2022 국가별**: Japan 9,115 · Norway 7,905 · India 6,176 · United_States 4,688 · Czech 2,675 · China_Drone 2,337 · China_MotorBike 1,813.

## DS-01: Pilot 데이터셋 (파이프라인 검증 완료, 대체됨)

- **생성·검증일**: 2026-12-07 (연구 PC `D:\dev`)
- **`dataset_id`**: `6790745b191edbd14e8af8fda2c4f005cb0ca9e2a0c8b1a52f5d0295a1ccf7ce`
- **`manifest_sha256`**: `00103895da8e8e90e813e5479c04c3931f99a375aa294bf5805cf7186bf6ba93`
- **규모**: 총 35,784장 (`train` 25,048 / `val` 5,368 / `test` 5,368) = AIHub 1,075장 (3.0%, 126 drives, 양성비 71.4%) + RDD2022 34,709장 (97.0%, 양성비 19.1%)
- **비고**: Kaggle `aliabdelmenam/rdd-2022`의 `orig_split=test`에도 `label=1` 995건(19.0%)이 포함되어 라벨 없는 테스트 오염이 없음을 확인. 도메인 불균형(3% vs 97%)으로 본 실험은 DS-02(Stage 2)로 전환.
