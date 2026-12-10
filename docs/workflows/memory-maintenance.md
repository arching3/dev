<!-- knowledge: {"id":"doc_2209b8b4-e50e-4585-84d2-72f2d7df6670","status":"확정","checked":"2026-12-10","sources":["../../AGENTS.md","../../scripts/document-sync.cjs","../../scripts/memory.cjs"],"aliases":["메모리 유지관리","memory maintenance"],"supersedes":[],"references":[{"id":"doc_fac6118e-f537-4ab3-8b3a-c540d08c0e8c","relation":"based_on"},{"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","relation":"links_to"},{"id":"doc_bf8a6b14-5bd6-4b82-8914-aa1657732f04","relation":"links_to"},{"id":"doc_4b4be1e7-54e7-43bf-b913-9d9b95f8ff41","relation":"links_to"},{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"links_to"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"links_to"}]} -->
# 메모리 유지관리 (Memory Maintenance)

확인일: 2026-12-10

## 읽기 원칙

1. [AGENTS.md](../../AGENTS.md) -> [INDEX](../INDEX.md) -> [current.json](../state/current.json) -> 필요한 원본 문서만 열기.
2. 문서 전체를 열기 전에 [지식 검색](knowledge-search.md)으로 키워드 검색 후 해당 섹션만 읽습니다. 로그·아카이브는 과거 근거가 필요할 때만 조회합니다.
3. 요약과 원본이 충돌하면 **원본 문서와 최신 사용자 결정**이 우선합니다.

## 쓰기 원칙

- 하나의 사실은 한 원본 문서에만 기록하고 다른 문서에서는 링크로 참조합니다.
- 모든 문서는 첫 줄에 `<!-- knowledge: {...} -->` 메타데이터를 둡니다(`status`: `확정`|`가정`|`미확인`|`폐기`, `checked`: `YYYY-MM-DD`, `sources`, 선택 `aliases`·`supersedes`).
- 사실·관측·가정·미확인을 구분하고 출처와 날짜를 명시합니다.
- 프로젝트 상태가 바뀌면 [current.md](../state/current.md)와 [open-items.md](../state/open-items.md)를 갱신하고 `current.json`을 일치시킵니다.
- 실험 완료 시 `python scripts/record_run.py <run_id>`로 경량 결과를 `docs/research/`에 적재한 뒤 [EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md)에 해석을 추가합니다.

## 동기화

```powershell
node scripts/document-sync.cjs sync     # ID, 관계, SQLite 인덱스, 해시 갱신
node scripts/memory.cjs check           # 크기 예산, 오래된 요약, 상태 일관성 검사
```

`sync`는 SHA-256 해시만 갱신하며 의미를 검토하지 않습니다. 원본이 바뀌었다면 의존 요약(`docs/state/current.*`)을 사람이 직접 검토·수정한 뒤에 동기화합니다. 모든 변경을 검토한 경우에만 `--refresh-all-hashes`를 사용하며, 종료 코드가 3이면 `sync`를 다시 실행합니다.

## 크기 예산 (UTF-8 바이트)

기본값: `AGENTS.md` 6144, `docs/INDEX.md` 5120, `docs/state/current.md` 6144, `docs/state/current.json` 4096. 유효한 `id`와 `references` 오버헤드(최대 64 KiB)는 제외됩니다. 예산을 초과하면 예산을 올리지 말고 세부 내용을 링크 문서로 분리합니다.

## Git 규칙

`.cache/`의 SQLite 인덱스는 워크트리별 파생 파일이며 병합·커밋하지 않습니다. Git 병합이나 브랜치 전환 후 `node scripts/documents.cjs rebuild`를 실행합니다. 사용자 승인 없이 `git push`하지 않습니다.
