<!-- knowledge: {"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","status":"확정","checked":"2026-12-10","sources":["current.md"],"aliases":["미해결 항목","open items","unknowns"],"supersedes":[],"references":[{"id":"doc_4b4be1e7-54e7-43bf-b913-9d9b95f8ff41","relation":"based_on"}]} -->
# 미해결 항목 (Open Items)

아직 확인되지 않았거나 결정이 필요한 항목입니다. 확인 전까지 사실로 취급하지 않으며, 확정·기록이 끝나면 해당 행을 제거합니다.

확인일: 2026-12-10

| ID | 항목 | 중요한 이유 | 확인·결정 방법 | 담당 | 상태 |
| --- | --- | --- | --- | --- | --- |
| U01 | `roadcls_stage2.tar` Google Drive 업로드 및 타 연구 PC 복원(`--import-dataset`) 실기 확인 | 2대 연구 PC에서 동일 데이터셋(`a8fb76ea...`) 보장 | Drive 업로드 후 타 PC에서 `--expected-dataset-id`로 검증 | 박하원 | open |
| U02 | 연구 PC `.venv`에 `timm` 설치 및 `mixer_b16` / `swin_base` / `dinov2_vitb14` 로드 실기 확인 | Part 1·2 모델 학습 가능 여부 확인 | `requirements.txt` 추가 후 연구 PC에서 사전 로드 검증 | 박하원 | open |
| U03 | 레거시 루트 스크립트(`config.py`, `dataset.py`, `experiments.py`, `net.py`, `train.py`, `utils.py`) 최종 삭제 시점 | 저장소 정리 및 혼동 방지 | 사용자 승인 후 삭제 | 박하원 | open |
| U04 | 외부 현장 OOD 평가셋(`학교.zip` 64장 + `data.zip` 381장) 최종 라벨 확정 및 OOD 평가 실행 | `D10`에 따라 DS-02 F1 vs 현장 OOD 점수 비교 후 후속 도메인 적응 실험 여부 결정 필요 | `학교.zip` 64장·`data.zip/crack` 69장 라벨 확정 후 OOD 평가 매니페스트 생성 | 박하원 | open |

돌아가기: [현재 상태](current.md)
