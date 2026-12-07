# 데이터 준비 실행과 재개

프로젝트 루트에서 실행합니다. 기존 데이터와 중간 파일을 보존한 채 같은
명령을 다시 실행하면 검증된 결과를 재사용합니다.

```powershell
python build.py --data-only --prepare --aihub-stage 1 --rdd-download --workers 4
```

`--aihub-stage`에 필요한 다운로드 계획 파일과 인증 설정은 기존 준비 절차를
따릅니다. 이미 원본이 있다면 `--aihub-labels-dir`, `--aihub-zips-dir`,
`--rdd-dir`로 직접 지정할 수 있습니다.

- 기본 출력: 단계, 파일키 `[현재/전체]`, 다운로드 용량·속도, 해제·병합·변환·검증 진행 상황
- `-v` / `--verbose`: 개별 캐시 사용 등 상세 로그
- `-q` / `--quiet`: 데이터 중간 출력을 생략하고 최종 JSON 결과와 오류 표시
- `--workers 0`: CPU 기준 자동 설정, 최대 8개 로컬 이미지 작업 스레드
- `--workers 1`: 이미지 변환을 한 스레드로 실행
- `--no-prefetch`: 다음 다운로드와 현재 파일 처리를 겹치지 않음

AIHub 다운로드는 한 연결로 진행합니다. 현재 파일의 해제·병합·이미지 변환·정리와
다음 TAR 한 개의 다운로드를 겹칩니다. 디스크 여유 공간이 부족하면 다음 다운로드를
현재 처리와 정리 이후로 미룹니다. 이미지 변환 결과는 정해진 순서로 모으므로
워커 수에 따라 manifest나 데이터셋 ID가 달라지지 않습니다.

## 중단 후 다시 실행할 때

- `data/aihub/labels`: 예정 목록의 ZIP을 각각 대조합니다. 일부만 있어도 누락된
  ZIP을 추가로 받으며, `.done` 표시만 있고 실제 ZIP이 없거나 손상되면 다시 받습니다.
- `data/aihub/`: 기존 이미지 ZIP을 탐색하고 내부 이미지 및 ZIP CRC를 검증해 사용합니다.
  `download_<filekey>.tar`와 `.tar.part`도 재사용 후보로 찾습니다.
- `data/.prep_tmp/key_<filekey>/`: 완료된 TAR 또는 기대한 이름의 완전한 병합 ZIP을
  재사용합니다. TAR 전송 중 남은 `.part`는 HTTP Range로 이어받습니다.
- `data/.prep_state.json`: 변환 JPEG의 SHA-256을 대조합니다. 한 ZIP의 선택된
  이미지가 모두 검증되면 원본 다운로드를 생략합니다. 같은 원본·변환 설정에서
  파일키 목록만 늘리는 경우에도 기존 JPEG 캐시를 유지합니다.
- `data/rdd2022/.kaggle_download/`: 해제 중 중단되면 완료된 Kaggle ZIP을 보존합니다.
  재실행 시 재해제하며 성공 후 임시 ZIP을 정리합니다. 불완전한 Kaggle ZIP은
  공식 SDK를 통해 다시 받습니다(AIHub Range 재개와는 다릅니다).
- RDD2022 완료 표시는 추출 파일 목록·크기로 확인합니다. 일부 파일이 삭제되거나
  크기가 달라지면 완료 상태로 간주하지 않습니다. 이전 버전의 목록 없는 완료
  표시는 한 번 다시 다운로드할 수 있습니다.

AIHub의 HTTP 408/429/500/502/503/504와 연결 중단은 제한된 지수 백오프로 재시도합니다.
중단 시 다음 다운로드에도 취소를 전달하며, 이미 쓰인 `.part`는 유지합니다.
네트워크 읽기가 막힌 경우 취소 완료까지 해당 요청의 타임아웃을 기다릴 수 있습니다.
`--force-stage`는 JPEG 캐시 재사용을 끄므로 일반 재개에는 지정하지 마세요.

```powershell
python build.py --data-only --verify-data
python build.py --data-only --export-bundle D:\share\roadcls_dataset.tar
```
