<!-- knowledge: {"id":"doc_4b4be1e7-54e7-43bf-b913-9d9b95f8ff41","status":"확정","checked":"2026-12-10","sources":["open-items.md","../INDEX.md","../research/DATASETS.md","../research/DECISIONS.md","../research/EXPERIMENT_LOG.md"],"aliases":["현재 상태","current state"],"supersedes":[],"references":[{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"based_on"},{"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","relation":"based_on"},{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"based_on"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"based_on"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"based_on"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"links_to"},{"id":"doc_359f8cbc-5edd-4f4e-801c-582fc00013b2","relation":"links_to"},{"id":"doc_f6df7308-029f-41e7-bd9b-5f26cd8cea12","relation":"links_to"},{"id":"doc_8d5b3a72-9e14-4c68-b4a2-1f9c6e803d21","relation":"links_to"}]} -->
# RoadCls 현재 상태

기준일: 2026-12-13

이 파일은 6 KiB 이하로 유지합니다. 과거 이력은 `docs/logs/` 또는 `docs/archive/`로 옮깁니다.

## 요약

- 파이프라인(`roadcls/`, `build.py`, `jobs.py`, Windows 자동 재개, 중단 재개·진행률) 구현 및 RTX 3060 연구 PC 3대 실기 완료.
- **기준 데이터셋(DS-02)**: 62,951장 (`train` 44,065 / `val` 9,443 / `test` 9,443; AIHub 28,242 + RDD2022 34,709), `dataset_id=a8fb76ea...`, 번들 `roadcls_stage2.tar` (5.45 GB).
- **외부 현장 OOD 평가셋(`images/`, 학습 완전 미노출)**: 93장 (`normal` 46 / `pothole` 47 = 블랙박스 정상 25 + 캠퍼스 우천 스마트폰 28[정상 21/포트홀 7] + 웹 포장 포트홀 40).
- **1차 본 실험 13/13 + 9모델 XAI(`fig01`~`fig11`) 완료 ([EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md), [results.csv](../research/results.csv))**:
  - DS-02 #1 `Swin-B` (`0.8527`), 효율 #1 `YOLO11m-seg` (`0.8214`, `0.90 ms/img`), 1차 OOD `t=0.5` #1 `ViT-384` (`0.6747`), `Swin-B` OOD ROC-AUC `0.812` #1(과신 시프트).
- **2차 실험(Stage 2A + Stage 2B `Exp 14~17` + WiSE-FT + 2B+2A) 전체 완료 (`U06` 종료, `fig12`~`fig15`)**:
  - **Stage 2A(무학습)**: `ViT-384 + Temp(2.41) + TTA(Hybrid)` OOD `0.7126`, `Swin-B + Temp(4.54) + TTA(Hybrid)` OOD `0.6667` (`+10.3%p`), `All-3 Ens` DS-02 `0.8621`.
  - **Stage 2B(`Exp 14~17`) DS-02 전원 경신**: `Exp 14` `0.8617`, `Exp 15` `0.8579` (`PR-AUC 0.931`), `Exp 16` `0.8549` (`+1.68%p`), `Exp 17 YOLO11m-seg` `0.8454` (`+2.40%p`, `ECE 0.0345` #1, `0.93 ms/img`); 2B `All-3 Ens` DS-02 **`0.8680`** 신기록.
  - **Zero-Shot OOD 돌파 (`Swin-B OOD-Full`)**: Raw `0.7532` (`+19.0%p`, `Dash FPR 0%`, `School FPR 4.8%`) → `+TTA` `0.7750` (`t* 0.805`) → **`+WiSE-FT α=0.70` (DS-02 `0.8628` + OOD `0.8434`, `ECE 0.115`)** → **`+WiSE-FT α=0.50` (OOD `0.8791`, `+31.6%p`, `PR-AUC 0.956`, 캠퍼스 F1 `0.533`, Web Rec `90.0%`)**.
- **보고서 초안 완성 ([REPORT_DRAFT.md](../research/REPORT_DRAFT.md))**: 1·2차 전 수치·시각화 해석·참고문헌 28편 반영 완료.

## 다음 작업

1. 2차 전체 결과(`docs/research/runs/`, `ood/`, `phase2a/`, `phase2b/`, `phase2b_post/`, `figures/fig12~15`, `REPORT_DRAFT.md`, Doc Memory) 커밋·푸시.
2. 웹 시연 앱(`roadcls/demo.py`·`web/`, [demo-web.md](../workflows/demo-web.md))에 최종 선정 모델(`Swin-B OOD-Full` WiSE-FT 또는 `YOLO11m-seg OOD`) 탑재 및 GPU·ngrok 실기 검증.
3. [REPORT_DRAFT.md](../research/REPORT_DRAFT.md) 기반 최종 발표 슬라이드 및 제출 보고서 마감.

## 미확인·미결정 항목

- 자세한 목록은 [미해결 항목](open-items.md)을 확인하세요.

## 참고

- [문서 인덱스](../INDEX.md)
- [데이터셋 이력](../research/DATASETS.md)
- [의사결정 로그](../research/DECISIONS.md)
- [실험 로그](../research/EXPERIMENT_LOG.md)
