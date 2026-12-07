"""AIHub OpenAPI로 '도로장애물/표면 인지 영상(수도권)'(datasetkey=179) 파일을 골라 받는다.

aihubshell(bash)과 같은 API를 Python 표준 라이브러리로 호출하므로 Windows에서도 동작한다.
  - 파일 트리: GET https://api.aihub.or.kr/info/<datasetkey>.do        (키 불필요)
  - 다운로드:  GET https://api.aihub.or.kr/down/0.6/<datasetkey>.do?fileSn=<filekey>
               헤더 apikey: <AIHub API 키>  → tar 안에 <파일>.zip.partN 조각

API 키는 환경변수 AIHUB_APIKEY 또는 프로젝트 루트의 .env(AIHUB_APIKEY=...)에서 읽는다.
데이터셋 다운로드 승인이 끝난 계정의 키여야 한다.

예)
  python scripts/aihub.py list                         # 전체 파일 목록
  python scripts/aihub.py list --filter Annotations    # 경로에 정규식이 맞는 파일만
  python scripts/aihub.py get --filter Annotations     # 어노테이션 zip 전부 받기
  python scripts/aihub.py get --keys 36979,36980       # filekey로 받기
  python scripts/aihub.py get --filter Annotations --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls import aihub_client  # noqa: E402
from roadcls.aihub_client import (  # noqa: E402
    API_VERSION,
    DATASET_KEY,
    DEFAULT_OUT,
    DOWNLOAD_URL,
    INFO_URL,
    USER_AGENT,
    RemoteFile,
    check_disk_space,
    extract_and_merge,
    human_bytes as human,
    parse_tree,
    select_files,
)

TREE_CACHE = Path(__file__).with_name(f"aihub_{DATASET_KEY}_tree.txt")


def fetch_tree(dataset_key: int = DATASET_KEY) -> str:
    """파일 트리를 API로 받는다. 실패하면(서버가 502를 자주 냄) 저장된 캐시를 쓴다."""
    cache_path = TREE_CACHE if dataset_key == DATASET_KEY else None
    text, source_kind, http_status = aihub_client.fetch_tree(
        dataset_key,
        allow_cache=True,
        cache_path=cache_path,
    )
    if source_kind == "cache":
        detail = f"HTTP {http_status}" if http_status is not None else "네트워크/파싱 오류"
        print(f"파일 트리 API 실패({detail}); 캐시 사용: {TREE_CACHE.name}", file=sys.stderr)
    elif source_kind == "api_error_body":
        print(
            f"파일 트리 API HTTP {http_status} 응답의 트리 본문을 사용합니다.",
            file=sys.stderr,
        )
    return text


def load_api_key() -> str:
    """프로젝트 루트의 .env 또는 환경변수 AIHUB_APIKEY에서 API 키를 읽는다."""
    return aihub_client.load_api_key(ROOT)


def download_tar(remote: RemoteFile, api_key: str, dest: Path, dataset_key: int = DATASET_KEY) -> Path:
    """filekey 하나를 dest(tar)로 받는다. 중단된 파일이 있으면 이어 받는다."""
    return aihub_client.download_tar(remote, api_key, dest, dataset_key=dataset_key)


def cmd_list(args: argparse.Namespace) -> None:
    try:
        files = select_files(parse_tree(fetch_tree()), args.filter, args.keys)
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    for f in files:
        print(f"{f.filekey:>6}  {f.size:>7}  {f.path}")
    print(f"\n{len(files)}개 파일, 약 {human(sum(f.size_bytes for f in files))}")


def cmd_get(args: argparse.Namespace) -> None:
    try:
        files = select_files(parse_tree(fetch_tree()), args.filter, args.keys)
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if not files:
        raise SystemExit("선택된 파일이 없습니다.")
    print(f"{len(files)}개 파일, 약 {human(sum(f.size_bytes for f in files))} -> {args.out}")
    if args.dry_run:
        for f in files:
            print(f"{f.filekey:>6}  {f.size:>7}  {f.path}")
        return
    try:
        api_key = load_api_key()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    args.out.mkdir(parents=True, exist_ok=True)
    marker_dir = args.out / ".done"
    marker_dir.mkdir(exist_ok=True)
    for index, remote in enumerate(files, 1):
        marker = marker_dir / str(remote.filekey)
        if marker.exists():
            print(f"[{index}/{len(files)}] 건너뜀(이미 받음): {remote.path}")
            continue
        needed = max(1, int(remote.size_bytes * 2.5))
        ok, free = check_disk_space(args.out, needed)
        if not ok:
            raise SystemExit(
                f"디스크 공간 부족 ({remote.path}): 필요 약 {human(needed)}, 여유 {human(free)}"
            )
        print(f"[{index}/{len(files)}] {remote.size:>7}  {remote.path}", flush=True)
        tar_path = args.out / f"download_{remote.filekey}.tar"
        try:
            download_tar(remote, api_key, tar_path)
            outputs = extract_and_merge(tar_path, args.out)
        except (ValueError, RuntimeError, OSError) as exc:
            raise SystemExit(str(exc)) from exc
        tar_path.unlink(missing_ok=True)
        marker.write_text(
            "\n".join(str(p.relative_to(args.out)) for p in outputs) + "\n",
            encoding="utf-8",
        )
        for path in outputs:
            print(f"    -> {path.relative_to(args.out)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("list", cmd_list), ("get", cmd_get)):
        p = sub.add_parser(name)
        p.add_argument("--filter", help="경로에 대한 정규식 (예: 'Annotations', 'Validation/.*CRACK')")
        p.add_argument(
            "--keys",
            type=lambda s: [int(k) for k in s.split(",") if k],
            help="쉼표로 구분한 filekey 목록",
        )
        p.set_defaults(func=func)
        if name == "get":
            p.add_argument(
                "--out",
                type=Path,
                default=DEFAULT_OUT,
                help=f"저장 폴더 (기본: {DEFAULT_OUT.relative_to(ROOT)})",
            )
            p.add_argument("--dry-run", action="store_true", help="받을 목록만 출력")
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
