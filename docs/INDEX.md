<!-- knowledge: {"id":"doc_e113ac18-5c81-46be-aca5-5b0d5d254c23","status":"확정","checked":"2026-12-10","sources":["state/current.md","state/open-items.md"],"aliases":["인덱스","index","시작"],"supersedes":[],"references":[{"id":"doc_4b4be1e7-54e7-43bf-b913-9d9b95f8ff41","relation":"based_on"},{"id":"doc_b759ff7a-5b02-48f7-acdd-9daed19fa782","relation":"based_on"},{"id":"doc_fac6118e-f537-4ab3-8b3a-c540d08c0e8c","relation":"links_to"},{"id":"doc_4781d68e-c3a0-4b0f-8a6d-9b64443b2240","relation":"links_to"},{"id":"doc_70ff1d21-9ed8-42d6-84ef-97851bfde64b","relation":"links_to"},{"id":"doc_12b0bc42-412f-4569-8439-b2003bd337aa","relation":"links_to"},{"id":"doc_2209b8b4-e50e-4585-84d2-72f2d7df6670","relation":"links_to"},{"id":"doc_bf8a6b14-5bd6-4b82-8914-aa1657732f04","relation":"links_to"},{"id":"doc_2f9542a5-00fa-4de7-aaa3-3cc389e5ea35","relation":"links_to"},{"id":"doc_9ccc7230-ce97-48c8-959f-00dc712fde47","relation":"links_to"},{"id":"doc_7d95bfab-b7b3-41f8-a625-7aa7bc69d853","relation":"links_to"},{"id":"doc_359f8cbc-5edd-4f4e-801c-582fc00013b2","relation":"links_to"},{"id":"doc_f6df7308-029f-41e7-bd9b-5f26cd8cea12","relation":"links_to"},{"id":"doc_b0e7291f-d749-4413-8dc9-7b77265dbd45","relation":"links_to"},{"id":"doc_8d5b3a72-9e14-4c68-b4a2-1f9c6e803d21","relation":"links_to"},{"id":"doc_c3a92e1f-6b14-4d8a-9f31-7e82c41a50b2","relation":"links_to"}]} -->
# RoadCls 문서 인덱스

탐색 허브입니다. 이 문서를 먼저 읽고 작업에 필요한 원본 문서만 열어 확인하세요.

## 시작점

- [에이전트 규칙](../AGENTS.md): 모든 코딩·연구 에이전트 공통 규칙.
- [현재 상태](state/current.md): 현재 진행 상황과 다음 작업 (기계 요약: [current.json](state/current.json)).
- [미해결 항목](state/open-items.md): 아직 미확인이거나 결정이 필요한 항목.

## 연구 기록

- [실험 설계서](research/EXPERIMENT_PLAN.md): 확정된 10개 모델 비교 실험 계획, 사전학습 전제 및 학습 전략.
- [상세 구현 계획서](research/IMPLEMENTATION_PLAN.md): 워크스트림(WS 1~5), 3계층 Dataset 및 XAI 고정 앵커 구현 계약.
- [데이터셋 이력](research/DATASETS.md): 파일럿 및 Stage 2 확정 데이터셋(`dataset_id`, 분포, 번들).
- [의사결정 로그](research/DECISIONS.md): 주요 데이터·모델·운영 의사결정과 수치 근거.
- [실험 로그](research/EXPERIMENT_LOG.md): 실험 단계별 가설·결과·해석 (집계표: [results.csv](research/results.csv)).
- [학술 논문 원고](research/REPORT_DRAFT.md): KIIT 2단 학술 논문 최종본 (PDF: [RoadCls_Paper.pdf](research/RoadCls_Paper.pdf), 빌드: [build_paper_pdf.py](../scripts/build_paper_pdf.py)).
- [비전공자용 해설서](research/PLAIN_GUIDE.md): 전체 연구 내용과 핵심 성과를 비전공자 눈높이로 풀어쓴 요약 가이드.

## 워크플로

- [웹 시연 실행](workflows/demo-web.md): React·FastAPI·ngrok, 모델 선택, 이미지 정답, XAI·가림 실험.
- [모델 구조 영상(Manim)](workflows/architecture-videos.md): 실제 체크포인트 구조 추출 → 별도 환경 렌더링.
- [메모리 유지관리](workflows/memory-maintenance.md): 읽기·쓰기·동기화·예산·Git 규칙.
- [지식 검색](workflows/knowledge-search.md): 검색·섹션 읽기·메타데이터·ID·관계 조회 명령.

## 프로젝트 문서

- [프로젝트 기획서](../PROJECT_PLAN.md): 프로젝트 목적, 데이터 전략, 초기 실험 계획 및 역할 분담.
- [시스템 명세](../SPEC.md): `build.py`·`jobs.py`·`roadcls/` 동작 계약 및 인수 기준.
- [데이터 준비 안내](../data/README.md): 데이터 준비·중단 재개·번들 내보내기 CLI 사용법.
