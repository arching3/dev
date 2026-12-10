<!-- knowledge: {"id":"doc_fac6118e-f537-4ab3-8b3a-c540d08c0e8c","references":[{"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","relation":"links_to"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"links_to"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"links_to"},{"id":"doc_2209b8b4-e50e-4585-84d2-72f2d7df6670","relation":"links_to"},{"id":"doc_bf8a6b14-5bd6-4b82-8914-aa1657732f04","relation":"links_to"},{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"links_to"}]} -->
# AGENTS.md — RoadCls (포트홀 이진 분류 연구)

이 저장소의 모든 코딩·연구 에이전트가 공유하는 진입 규칙입니다.

## Document Memory

이 저장소는 외부 의존성 없는 로컬 문서 메모리(Node.js 22.5+, `rg`)를 사용합니다. 계층적으로 읽고 충분한 문맥을 얻으면 멈춥니다.

1. 작업 재개 순서: [docs/INDEX.md](docs/INDEX.md) -> [docs/state/current.json](docs/state/current.json) -> 작업에 필요한 원본 문서만 열기. 로그·아카이브는 과거 근거가 필요할 때만 조회합니다.
2. 파일 전체를 열기 전에 먼저 검색합니다: `node scripts/knowledge.cjs search <키워드>`, 이후 `node scripts/knowledge.cjs read <doc_ID|path.md> --section "<제목>"`.
3. 사실과 가정을 구분합니다: 각 문서 첫 줄 `<!-- knowledge: {...} -->` 주석에 상태(`확정`, `가정`, `미확인`, `폐기`), `checked`(확인일), `sources`를 표기합니다. 측정하지 않은 값은 0이나 성공이 아닙니다.
4. 문서 생성·수정 후 반드시 동기화합니다: `node scripts/document-sync.cjs sync`, 이후 `node scripts/memory.cjs check`.
5. 진입 파일 크기 예산 준수: `AGENTS.md` <= 6 KiB, `docs/INDEX.md` <= 5 KiB, `docs/state/current.md` <= 6 KiB, `docs/state/current.json` <= 4 KiB.
6. `.cache/`는 수동 편집 금지입니다. SQLite 인덱스는 워크트리별 파생 파일이며 Git 병합·브랜치 전환 후 `node scripts/documents.cjs rebuild`로 재생성합니다.
7. 비밀값(`.env`, API 키, 토큰)과 대용량 가중치(`.pth`)·원본 데이터(`data/`)는 절대 커밋하지 않습니다. 사용자 명시 승인 없이 `git push`하지 않습니다.

## 연구 기록 규칙

- 학습 실행 완료 후 `python scripts/record_run.py <run_id>`로 가중치(`.pth`)를 제외한 경량 결과(`config.json`, `host.json`, `metrics.json`, `history.csv`)를 `docs/research/runs/`와 `docs/research/results.csv`에 적재합니다.
- 해석과 의사결정은 [실험 로그](docs/research/EXPERIMENT_LOG.md)와 [의사결정 로그](docs/research/DECISIONS.md)에 근거와 함께 남깁니다.

자세한 절차: [메모리 유지관리](docs/workflows/memory-maintenance.md), [지식 검색](docs/workflows/knowledge-search.md), 미확인 항목은 [미해결 항목](docs/state/open-items.md).
