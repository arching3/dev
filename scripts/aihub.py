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

import argparse
import os
import re
import shutil
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATASET_KEY = 179
API_VERSION = "0.6"
INFO_URL = "https://api.aihub.or.kr/info/{key}.do"
DOWNLOAD_URL = "https://api.aihub.or.kr/down/{ver}/{key}.do?fileSn={filekeys}"
DEFAULT_OUT = ROOT / "data" / "aihub"
# aihubshell(curl)과 같은 형태의 User-Agent를 보낸다.
USER_AGENT = "curl/8.0"

ENTRY_RE = re.compile(r"^(?P<prefix>.*?)[├└]─(?P<name>.+?)\s*$")
FILE_RE = re.compile(r"^(?P<name>.+?)\s*\|\s*(?P<size>[\d.]+\s*[KMGT]?B)\s*\|\s*(?P<key>\d+)$")
UNITS = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4}


@dataclass(frozen=True)
class RemoteFile:
    path: str      # 데이터셋 루트 아래 상대 경로 (예: 2.Validation/1.Annotations/2.CRACK/.../x.zip)
    size: str      # 트리에 표시된 크기 (예: "23 MB")
    filekey: int

    @property
    def size_bytes(self):
        number, unit = self.size.split()
        return float(number) * UNITS[unit]


TREE_CACHE = Path(__file__).with_name(f"aihub_{DATASET_KEY}_tree.txt")


def fetch_tree(dataset_key=DATASET_KEY):
    """파일 트리를 API로 받는다. 실패하면(서버가 502를 자주 냄) 저장된 캐시를 쓴다."""
    request = Request(INFO_URL.format(key=dataset_key), headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=60) as response:
            text = response.read().decode("utf-8")
        parse_tree(text)  # 형식 확인
    except (OSError, RuntimeError) as exc:
        if dataset_key != DATASET_KEY or not TREE_CACHE.is_file():
            raise
        print(f"파일 트리 API 실패({exc}); 캐시 사용: {TREE_CACHE.name}", file=sys.stderr)
        return TREE_CACHE.read_text(encoding="utf-8")
    if dataset_key == DATASET_KEY:
        TREE_CACHE.write_text(text, encoding="utf-8")
    return text


def parse_tree(text):
    """aihubshell -mode l 형식의 트리를 RemoteFile 목록으로 바꾼다.

    들여쓰기 폭이 단계마다 일정하지 않아 '├─/└─'의 열 위치로 부모를 찾는다.
    맨 위 두 단계(데이터셋 이름, 01.데이터)는 경로에서 뺀다.
    """
    stack = []  # (column, name)
    files = []
    for line in text.splitlines():
        match = ENTRY_RE.match(line)
        if not match:
            continue
        column = len(match.group("prefix"))
        name = match.group("name")
        while stack and stack[-1][0] >= column:
            stack.pop()
        file_match = FILE_RE.match(name)
        if file_match:
            parts = [n for _, n in stack[2:]] + [file_match.group("name")]
            files.append(RemoteFile("/".join(parts), file_match.group("size"),
                                    int(file_match.group("key"))))
        else:
            stack.append((column, name))
    if not files:
        raise RuntimeError("파일 트리를 해석하지 못했습니다. API 응답 형식이 바뀌었는지 확인하세요.")
    return files


def select_files(files, pattern=None, keys=None):
    selected = files
    if pattern:
        regex = re.compile(pattern)
        selected = [f for f in selected if regex.search(f.path)]
    if keys:
        wanted = set(keys)
        known = {f.filekey for f in files}
        missing = wanted - known
        if missing:
            raise SystemExit(f"트리에 없는 filekey: {sorted(missing)}")
        selected = [f for f in selected if f.filekey in wanted]
    return selected


def human(nbytes):
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def load_api_key():
    key = os.environ.get("AIHUB_APIKEY")
    env_file = ROOT / ".env"
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "AIHUB_APIKEY":
                key = value.strip().strip("'\"")
    if not key:
        raise SystemExit("AIHub API 키가 없습니다. .env에 AIHUB_APIKEY=... 를 적거나 환경변수로 지정하세요.")
    return key


def download_tar(remote, api_key, dest, dataset_key=DATASET_KEY):
    """filekey 하나를 dest(tar)로 받는다. 중단된 파일이 있으면 이어 받는다."""
    url = DOWNLOAD_URL.format(ver=API_VERSION, key=dataset_key, filekeys=remote.filekey)
    done = dest.stat().st_size if dest.exists() else 0
    headers = {"apikey": api_key, "User-Agent": USER_AGENT}
    if done:
        headers["Range"] = f"bytes={done}-"
    try:
        response = urlopen(Request(url, headers=headers), timeout=120)
    except HTTPError as exc:
        if exc.code == 416:  # 이미 다 받음
            return
        body = exc.read().decode("utf-8", "replace")[:500]
        raise SystemExit(f"다운로드 실패 (HTTP {exc.code}) {remote.path}: {body}")
    with response:
        if done and response.status != 206:  # 서버가 이어받기를 지원하지 않으면 처음부터
            done = 0
        total = response.headers.get("Content-Length")
        total = int(total) + done if total else None
        try:
            from tqdm import tqdm
            bar = tqdm(total=total, initial=done, unit="B", unit_scale=True,
                       desc=Path(remote.path).name, leave=False)
        except ImportError:
            bar = None
        with open(dest, "ab" if done else "wb") as fh:
            while chunk := response.read(1 << 20):
                fh.write(chunk)
                if bar is not None:
                    bar.update(len(chunk))
        if bar is not None:
            bar.close()
    if dest.stat().st_size < 1024 and not tarfile.is_tarfile(dest):
        message = dest.read_text("utf-8", "replace")
        dest.unlink()
        raise SystemExit(f"다운로드 응답이 tar가 아닙니다 ({remote.path}): {message}")


def extract_and_merge(tar_path, out_dir):
    """tar를 풀고 <이름>.partN 조각을 번호순으로 이어 붙여 원래 파일을 만든다. 만든 파일 목록 반환."""
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp = Path(tmp)
        with tarfile.open(tar_path) as tar:
            tar.extractall(tmp, filter="data")  # 경로 조작(../, 절대경로) 차단
        groups = {}
        for part in tmp.rglob("*"):
            match = re.match(r"^(?P<base>.+)\.part(?P<n>\d+)$", part.name)
            if part.is_file() and match:
                groups.setdefault(part.with_name(match.group("base")), []).append(
                    (int(match.group("n")), part))
            elif part.is_file():
                groups.setdefault(part, [])
        results = []
        for target, parts in groups.items():
            final = out_dir / target.relative_to(tmp)
            final.parent.mkdir(parents=True, exist_ok=True)
            if parts:
                with open(final, "wb") as fh:
                    for _, part in sorted(parts):
                        with open(part, "rb") as src:
                            shutil.copyfileobj(src, fh, 1 << 20)
            else:
                shutil.move(str(target), final)
            results.append(final)
    return results


def cmd_list(args):
    files = select_files(parse_tree(fetch_tree()), args.filter, args.keys)
    for f in files:
        print(f"{f.filekey:>6}  {f.size:>7}  {f.path}")
    print(f"\n{len(files)}개 파일, 약 {human(sum(f.size_bytes for f in files))}")


def cmd_get(args):
    files = select_files(parse_tree(fetch_tree()), args.filter, args.keys)
    if not files:
        raise SystemExit("선택된 파일이 없습니다.")
    print(f"{len(files)}개 파일, 약 {human(sum(f.size_bytes for f in files))} -> {args.out}")
    if args.dry_run:
        for f in files:
            print(f"{f.filekey:>6}  {f.size:>7}  {f.path}")
        return
    api_key = load_api_key()
    args.out.mkdir(parents=True, exist_ok=True)
    marker_dir = args.out / ".done"
    marker_dir.mkdir(exist_ok=True)
    for index, remote in enumerate(files, 1):
        marker = marker_dir / str(remote.filekey)
        if marker.exists():
            print(f"[{index}/{len(files)}] 건너뜀(이미 받음): {remote.path}")
            continue
        print(f"[{index}/{len(files)}] {remote.size:>7}  {remote.path}", flush=True)
        tar_path = args.out / f"download_{remote.filekey}.tar"
        download_tar(remote, api_key, tar_path)
        outputs = extract_and_merge(tar_path, args.out)
        tar_path.unlink()
        marker.write_text("\n".join(str(p.relative_to(args.out)) for p in outputs) + "\n",
                          encoding="utf-8")
        for path in outputs:
            print(f"    -> {path.relative_to(args.out)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("list", cmd_list), ("get", cmd_get)):
        p = sub.add_parser(name)
        p.add_argument("--filter", help="경로에 대한 정규식 (예: 'Annotations', 'Validation/.*CRACK')")
        p.add_argument("--keys", type=lambda s: [int(k) for k in s.split(",") if k],
                       help="쉼표로 구분한 filekey 목록")
        p.set_defaults(func=func)
        if name == "get":
            p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                           help=f"저장 폴더 (기본: {DEFAULT_OUT.relative_to(ROOT)})")
            p.add_argument("--dry-run", action="store_true", help="받을 목록만 출력")
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
