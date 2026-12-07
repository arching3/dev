"""받아 둔 어노테이션 zip만으로 프레임별 레이블을 만들고 통계를 낸다 (이미지 불필요).

과제: 포트홀 탐지 이진 분류 (프레임 단위)
  pothole(1)    : TOA의 'Pothole on road' bbox가 1개 이상
  non_pothole(0): 포트홀은 없고 'Filled pothole', 'Manhole' bbox 또는 'Crack' polyline이 있음
  사용 범위     : TOA 어노테이션이 있는 프레임만. CRACK 세트에만 있는 프레임은 맨홀·포트홀이
                  표시되어 있지 않아(표시된 크랙 프레임의 57%에 맨홀·포트홀 동반) 레이블을 믿을 수 없다.
  장애물(동적·정적 객체)만 있는 프레임은 사용하지 않는다.

출력
  data/aihub/frames.csv : 사용할 프레임 목록 (레이블, 하위 유형, 이미지 zip filekey, 영상 id, bbox 등)
  화면: 레이블·하위 유형·도로유형·날씨별 개수, 224 축소 시 객체 크기, 이미지 zip별 프레임 수

예)
  python scripts/analyze_labels.py
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aihub  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INPUT_SIZE = 224
DEFAULT_WIDTH = 1280  # 거의 모든 프레임이 1280(1281)×720
TOA_POTHOLE, TOA_FILLED, TOA_MANHOLE = "Pothole on road", "Filled pothole", "Manhole"
CRACK = "Crack"

# V2F_HY_1237_20210128_075105_E_CH2_Seoul_Sun_Highway_Day_42436
NAME_RE = re.compile(
    r"^(?P<vehicle>[^_]+)_(?P<device>[A-Z]+_\d+)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<deid>[A-Z])_"
    r"(?P<camera>CH\w+?)_(?P<region>[A-Za-z]+)_(?P<weather>[A-Za-z]+)_(?P<road>[A-Za-z]+)_"
    r"(?P<daytime>[A-Za-z]+)_(?P<frame>\d+)$")


def parse_name(stem):
    match = NAME_RE.match(stem)
    return match.groupdict() if match else {}


def image_zip_for(annotation_path, image_index):
    """어노테이션 zip 경로에 짝이 되는 이미지 zip(RemoteFile)을 찾는다."""
    parts = annotation_path.split("/")
    split, kind, road, name = parts[0], parts[2], parts[3], parts[-1]
    candidates = image_index.get((split, kind, name), [])
    if len(candidates) == 1:
        return candidates[0]
    same_road = [f for f in candidates if f.path.split("/")[3] == road]
    return same_road[0] if len(same_road) == 1 else None


def polyline_stats(polylines):
    """(전체 길이 px, 가장 긴 변의 extent px) — 원본 해상도 기준."""
    length, xs, ys = 0.0, [], []
    for line in polylines:
        # 일부 polyline에 None 좌표가 섞여 있어(어노테이션 오류) 유효한 점만 쓴다.
        points = [(x, y) for x, y in zip(line[0::2], line[1::2])
                  if x is not None and y is not None]
        xs += [p[0] for p in points]
        ys += [p[1] for p in points]
        length += sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    extent = max(max(xs) - min(xs), max(ys) - min(ys)) if xs else 0.0
    return length, extent


class Scan:
    """메모리를 아끼기 위해 결함·보수완료 포트홀이 있는 프레임만 dict로 보관한다.

    크랙 polyline 좌표는 저장하지 않고 (선 개수, 길이, extent)만 남긴다.
    """

    def __init__(self):
        self.frames = {}               # 이미지 파일명 -> dict (사용 후보 프레임만)
        self.crack_checked = set()     # CRACK 세트에 어노테이션이 있는 이미지 파일명(크랙 유무 확인됨)
        self.toa_names = set()
        self.total = 0                 # 어노테이션 JSON 수
        self.other_only = 0            # 장애물·맨홀만 있는 TOA 프레임(중복 포함)
        self.empty = 0                 # 어노테이션 없는 JSON(중복 포함)


def scan(root, files):
    image_index = defaultdict(list)
    for f in files:
        parts = f.path.split("/")
        if parts[1].startswith("2.Images"):
            image_index[(parts[0], parts[2], parts[-1])].append(f)
    local_zips = {p.relative_to(root).as_posix().split("01.데이터/", 1)[-1]: p
                  for p in root.rglob("*.zip")}

    result = Scan()
    annotations = [f for f in files if f.path.split("/")[1] == "1.Annotations"]
    for index, remote in enumerate(annotations, 1):
        parts = remote.path.split("/")
        local = local_zips.get(remote.path)
        if local is None:
            print(f"없음(먼저 aihub.py get --filter Annotations): {remote.path}", file=sys.stderr)
            continue
        print(f"\r[{index}/{len(annotations)}] {remote.path[-60:]:60s}", end="",
              file=sys.stderr, flush=True)
        kind = "TOA" if parts[2].endswith("TOA") else "CRACK"
        image_zip = image_zip_for(remote.path, image_index)
        zip_entry = (image_zip.filekey, image_zip.path, image_zip.size) if image_zip else None
        split = "train" if parts[0].startswith("1.") else "test"
        with zipfile.ZipFile(local) as zf:
            for member in zf.namelist():
                if not member.endswith(".json"):
                    continue
                data = json.loads(zf.read(member))
                result.total += 1
                image = data["images"]
                file_name = image["file_name"]
                names = {c["id"]: c["name"] for c in data.get("categories", [])}
                potholes, filled, manholes, cracks, other = [], [], [], [], 0
                for ann in data.get("annotations", []):
                    name = names.get(ann["category_id"], str(ann["category_id"]))
                    if name == TOA_POTHOLE:
                        potholes.append([round(v, 1) for v in ann["bbox"]])
                    elif name == TOA_FILLED:
                        filled.append([round(v, 1) for v in ann["bbox"]])
                    elif name == TOA_MANHOLE:
                        manholes.append([round(v, 1) for v in ann["bbox"]])
                    elif name == CRACK and ann.get("polyline"):
                        cracks.extend(ann["polyline"])
                    else:
                        other += 1
                del data
                if kind == "CRACK":
                    result.crack_checked.add(file_name)
                else:
                    result.toa_names.add(file_name)
                if not (potholes or filled or manholes or cracks) and file_name not in result.frames:
                    if other:
                        result.other_only += 1
                    else:
                        result.empty += 1
                    continue
                frame = result.frames.setdefault(file_name, {
                    "file_name": file_name, "width": image["width"], "height": image["height"],
                    "split": split, "sources": set(), "image_zips": set(),
                    "potholes": [], "filled": [], "manholes": [], "n_crack_lines": 0,
                    "crack_length": 0.0, "crack_extent": 0.0,
                    **parse_name(Path(file_name).stem),
                })
                if frame["split"] != split:
                    frame["split_conflict"] = True  # AIHub Training과 Validation에 같은 이미지
                frame["sources"].add(kind)
                if zip_entry:
                    frame["image_zips"].add(zip_entry)
                frame["potholes"] += potholes
                frame["filled"] += filled
                frame["manholes"] += manholes
                if cracks:
                    length, extent = polyline_stats(cracks)
                    frame["n_crack_lines"] += len(cracks)
                    frame["crack_length"] += length
                    frame["crack_extent"] = max(frame["crack_extent"], extent)
    print(file=sys.stderr)
    return result


SUBTYPES = (("pothole", "potholes"), ("manhole", "manholes"), ("filled", "filled"))


def subtypes_of(frame):
    """프레임에 있는 객체 종류 목록 (예: ['pothole', 'crack'])."""
    found = [name for name, key in SUBTYPES if frame[key]]
    return found + (["crack"] if frame["n_crack_lines"] else [])


def label_of(frame):
    if "TOA" not in frame["sources"]:
        return None
    if frame["potholes"]:
        return "pothole"
    if frame["manholes"] or frame["filled"] or frame["n_crack_lines"]:
        return "non_pothole"
    return None


def scaled(value, frame):
    """원본 px 길이를 INPUT_SIZE×INPUT_SIZE로 축소했을 때 길이(긴 변 기준 축소율).

    일부 어노테이션은 width/height가 0으로 기록되어 있어 대표 해상도(1280×720)로 본다.
    """
    return value * INPUT_SIZE / (max(frame["width"], frame["height"]) or DEFAULT_WIDTH)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def describe(title, values):
    if not values:
        print(f"  {title}: 없음")
        return
    print(f"  {title}: n={len(values)}, 중앙값 {statistics.median(values):.1f}, "
          f"p10 {pct(values, .1):.1f}, p90 {pct(values, .9):.1f}")


LABELS = ("non_pothole", "pothole")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=aihub.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=aihub.DEFAULT_OUT / "frames.csv")
    args = parser.parse_args(argv)

    files = aihub.parse_tree(aihub.fetch_tree())
    result = scan(args.root, files)
    frames = result.frames
    used = [f for f in frames.values() if label_of(f)]
    for f in used:
        f["label"] = label_of(f)
        f["subtypes"] = subtypes_of(f)
        f["video"] = "_".join(f.get(k, "?") for k in ("vehicle", "date", "time", "camera"))

    # ---------------------------------------------------------------- 요약
    crack_only = sum(1 for f in frames.values() if "TOA" not in f["sources"])
    print(f"어노테이션 JSON {result.total:,}개 (TOA 이미지 {len(result.toa_names):,}, "
          f"CRACK 이미지 {len(result.crack_checked):,}) 중 사용 프레임 {len(used):,}개")
    print(f"  제외: CRACK에만 있는 프레임 {crack_only:,}, 장애물만 {result.other_only:,}, "
          f"어노테이션 없음 {result.empty:,}")
    conflicts = [f for f in used if f.get("split_conflict")]
    print(f"  AIHub Training과 Validation에 모두 있는 이미지: {len(conflicts):,}")
    unparsed = sum(1 for f in used if "date" not in f)
    if unparsed:
        print(f"  파일명 규칙에 안 맞는 프레임: {unparsed}")

    print("\n[레이블 × AIHub split]")
    table = Counter((f["label"], f["split"]) for f in used)
    for label in LABELS:
        print(f"  {label:12s} train {table[label, 'train']:>7,}  test {table[label, 'test']:>6,}")

    print("\n[레이블별 하위 유형 조합]")
    for label in LABELS:
        combos = Counter("+".join(f["subtypes"]) for f in used if f["label"] == label)
        print(f"  {label}: " + ", ".join(f"{k} {v:,}" for k, v in combos.most_common()))

    for key, title in (("road", "도로유형"), ("weather", "날씨"), ("daytime", "시간대"),
                       ("region", "지역")):
        print(f"\n[{title} × 레이블]")
        counts = Counter((f.get(key, "?"), f["label"]) for f in used)
        for value in sorted({k for k, _ in counts}):
            print(f"  {value:16s} " + "  ".join(f"{label} {counts[value, label]:>7,}" for label in LABELS))

    print("\n[영상 단위]")
    videos = defaultdict(Counter)
    for f in used:
        videos[f["video"]][f["label"]] += 1
    print(f"  영상 수 {len(videos):,}, 영상당 프레임 중앙값 "
          f"{statistics.median(sum(c.values()) for c in videos.values()):.0f}, "
          f"포트홀이 있는 영상 {sum(1 for c in videos.values() if c['pothole']):,}, "
          f"두 레이블이 섞인 영상 {sum(1 for c in videos.values() if len(c) > 1):,}")

    print(f"\n[{INPUT_SIZE}×{INPUT_SIZE}로 줄였을 때 객체 크기 (px, 긴 변 기준 축소)]")
    print(f"  해상도: {dict(Counter((f['width'], f['height']) for f in used).most_common(4))}")
    for title, key in (("포트홀", "potholes"), ("보수완료 포트홀", "filled"), ("맨홀", "manholes")):
        describe(f"{title} bbox 긴 변", [scaled(max(b[2], b[3]), f) for f in used for b in f[key]])
    largest = [scaled(max(max(b[2], b[3]) for b in f["potholes"]), f)
               for f in used if f["label"] == "pothole"]
    describe("포트홀 프레임의 가장 큰 포트홀", largest)
    for limit in (4, 8, 16):
        print(f"    가장 큰 포트홀이 {limit}px 미만인 프레임: "
              f"{sum(1 for v in largest if v < limit) / len(largest):.1%}")

    # ---------------------------------------------------------------- 이미지 zip별
    print("\n[TOA 이미지 zip별 사용 프레임 수 (포트홀 프레임/GB 순)]")
    per_zip = defaultdict(Counter)
    zip_info = {}
    missing_zip = 0
    for f in used:
        toa_zips = [z for z in f["image_zips"] if "/1.TOA/" in z[1]]
        if not toa_zips:
            missing_zip += 1
        for key, path, size in toa_zips:
            per_zip[key][f["label"]] += 1
            zip_info[key] = (path, size)
    rows = []
    for key, counts in per_zip.items():
        path, size = zip_info[key]
        gb = aihub.RemoteFile(path, size, key).size_bytes / 1024 ** 3
        rows.append((counts["pothole"] / max(gb, 0.01), key, path, size, counts))
    rows.sort(reverse=True)
    print(f"  {'filekey':>7} {'크기':>7} {'pothole':>8} {'non_pothole':>11} {'pothole/GB':>10}  경로")
    for density, key, path, size, counts in rows:
        print(f"  {key:>7} {size:>7} {counts['pothole']:>8,} {counts['non_pothole']:>11,} "
              f"{density:>10.0f}  {path}")
    if missing_zip:
        print(f"  짝 TOA 이미지 zip을 찾지 못한 프레임: {missing_zip}")

    # ---------------------------------------------------------------- CSV
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file_name", "label", "subtypes", "aihub_split", "split_conflict",
                         "video", "sources", "image_filekeys", "width", "height", "road",
                         "weather", "daytime", "n_pothole", "n_filled", "n_manhole",
                         "n_crack_lines", "pothole_bboxes", "filled_bboxes", "manhole_bboxes"])
        for f in sorted(used, key=lambda f: f["file_name"]):
            writer.writerow([
                f["file_name"], f["label"], "+".join(f["subtypes"]), f["split"],
                int(f.get("split_conflict", False)), f["video"], "+".join(sorted(f["sources"])),
                " ".join(str(k) for k, p, _ in sorted(f["image_zips"]) if "/1.TOA/" in p),
                f["width"], f["height"], f.get("road", ""), f.get("weather", ""),
                f.get("daytime", ""), len(f["potholes"]), len(f["filled"]), len(f["manholes"]),
                f["n_crack_lines"], json.dumps(f["potholes"]), json.dumps(f["filled"]),
                json.dumps(f["manholes"]),
            ])
    print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()
