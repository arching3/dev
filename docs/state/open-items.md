<!-- knowledge: {"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","status":"확정","checked":"2026-12-10","sources":["current.md"],"aliases":["미해결 항목","open items","unknowns"],"supersedes":[],"references":[{"id":"doc_4b4be1e7-54e7-43bf-b913-9d9b95f8ff41","relation":"based_on"}]} -->
# 미해결 항목 (Open Items)

아직 확인되지 않았거나 결정이 필요한 항목입니다. 확인 전까지 사실로 취급하지 않으며, 확정·기록이 끝나면 해당 행을 제거합니다.

확인일: 2026-12-12

| ID | 항목 | 중요한 이유 | 확인·결정 방법 | 담당 | 상태 |
| --- | --- | --- | --- | --- | --- |
| U06 | 2차 실험(`D12`: Stage 2A 무학습 검증 + Stage 2B `Exp 14~17` 학습 + WiSE-FT) 연구 PC 실행 및 결과 기록 | 1차 대비 DS-02 유지 및 외부 현장 OOD(`images/` 93장) 개선폭을 실측해야 최종 시연·보고서 모델 확정 가능 | `CVMAIN`에서 `eval_phase2a.py` 즉시 실행 → 3대 PC에서 `Exp 14~17` 학습 → `eval_ood.py`·`eval_wise_ft.py` 실행 및 기록 | 박하원 | open |

> 해결 완료: `U01`~`U03`(2026-12-11), `U04` 1차 OOD 93장 정제·평가(2026-12-12), `U05` 2차 상세 설계 확정 및 코드 구현(2026-12-12).

돌아가기: [현재 상태](current.md)
