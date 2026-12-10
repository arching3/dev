<!-- knowledge: {"id":"doc_bf8a6b14-5bd6-4b82-8914-aa1657732f04","status":"확정","checked":"2026-12-10","sources":["../../scripts/knowledge.cjs","../../scripts/documents.cjs","../../scripts/document-sync.cjs"],"aliases":["지식 검색","knowledge search"],"supersedes":[],"references":[{"id":"doc_2209b8b4-e50e-4585-84d2-72f2d7df6670","relation":"links_to"},{"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","relation":"links_to"}]} -->
# 지식 검색 (Knowledge Search)

확인일: 2026-12-10

## 주요 명령

```powershell
node scripts/knowledge.cjs doctor
node scripts/knowledge.cjs search <키워드> [--kind K] [--path PREFIX] [--limit N] [--max-chars N] [--history]
node scripts/knowledge.cjs read <doc_ID|path.md> [--section 제목] [--occurrence N] [--offset N] [--max-chars N]
node scripts/knowledge.cjs audit [--strict]
```

기계 출력이 필요하면 `--json`을 추가합니다. 과거 이력(`docs/logs/`, `docs/archive/`, `docs/sources/`)은 `--history`를 주지 않으면 기본 검색에서 제외됩니다.

## 조회 절차

1. 구체적인 키워드 2~4개로 `search`를 실행합니다.
2. 가장 적합한 문서의 특정 섹션만 `--section`과 `--max-chars`로 읽고, 이어 읽을 때 `--offset`을 사용합니다.
3. 내용을 신뢰하기 전에 문서 머리의 `status`와 `checked` 날짜를 확인합니다.

## 메타데이터와 ID·관계 그래프

- 머리 주석 형식: `<!-- knowledge: {"status":"확정","checked":"YYYY-MM-DD","sources":["path.md"],"aliases":[],"supersedes":[]} -->`.
- `id`(`doc_<uuid>`)와 `references`는 `document-sync.cjs sync`가 자동 생성합니다. 직접 지어내거나 복사하지 마세요.
- 관계 유형: `based_on`(`sources`), `supersedes`, `links_to`(본문 링크). `node scripts/documents.cjs relations <id|path>`로 그래프를 조회합니다.

## 동기화

문서 편집 후 `node scripts/document-sync.cjs sync`, 이어서 `node scripts/memory.cjs check`를 실행합니다. 자세한 규칙은 [메모리 유지관리](memory-maintenance.md)와 [문서 인덱스](../INDEX.md)를 참고하세요.
