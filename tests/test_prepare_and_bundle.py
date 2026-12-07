"""Tests for roadcls.aihub_client, annotation parsing, RDD2022 discovery, prepare_dataset, and bundle."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
import tarfile
import types
from pathlib import Path
from urllib.error import HTTPError, URLError
import zipfile

from PIL import Image, ImageDraw
import pytest

import roadcls.aihub_client as aihub_client
import roadcls.rdd2022 as rdd2022_mod
from roadcls.aihub_client import (
    RemoteFile,
    download_tar,
    fetch_tree,
    load_api_key,
    merge_part_files,
    safe_extract_tar,
    safe_extract_zip,
)
from roadcls.bundle import export_bundle, import_bundle, verify_dataset_integrity
from roadcls.data import load_manifest, validate_manifest
from roadcls.prepare import PrepareConfig, parse_aihub_annotations, prepare_dataset
from roadcls.rdd2022 import discover_rdd2022_samples, download_rdd2022_kaggle


SAMPLE_TREE = """The contents are encoded in UTF-8.
    └─061.도로장애물-표면 인지 영상(수도권)
        └─01.데이터
            ├─1.Training
            │  ├─1.Annotations
            │  │  └─1.TOA
            │  │      └─5.Mainroad
            │  │          └─5.Mainroad_F01.zip | 10 MB | 10001
            │  └─2.Images
            │      └─5.Mainroad
            │          └─5.Mainroad_F01.zip | 50 MB | 10002
"""


def _make_rgb_image(seed_idx: int, size: tuple[int, int] = (480, 360)) -> Image.Image:
    w, h = size
    r = (seed_idx * 53 + 29) % 255
    g = (seed_idx * 97 + 71) % 255
    b = (seed_idx * 139 + 113) % 255
    img = Image.new("RGB", (w, h), (r, g, b))
    draw = ImageDraw.Draw(img)
    for k in range(4):
        x0 = (seed_idx * 17 + k * 43) % max(1, w - 40)
        y0 = (seed_idx * 23 + k * 37) % max(1, h - 40)
        c = ((r + k * 41) % 255, (g + k * 67) % 255, (b + k * 89) % 255)
        draw.rectangle([x0, y0, min(w - 1, x0 + 35 + k * 5), min(h - 1, y0 + 30 + k * 7)], fill=c)
    return img


def _image_bytes(seed_idx: int, size: tuple[int, int] = (480, 360), fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    _make_rgb_image(seed_idx, size=size).save(buf, format=fmt)
    return buf.getvalue()


def _write_image_file(path: Path, seed_idx: int, size: tuple[int, int] = (480, 360), fmt: str = "JPEG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _make_rgb_image(seed_idx, size=size).save(path, format=fmt)


def _coco_toa_json(
    file_name: str,
    width: int,
    height: int,
    objects: list[tuple[str, list[float]]],
) -> bytes:
    cat_names = sorted({name for name, _ in objects})
    cat_map = {name: idx + 1 for idx, name in enumerate(cat_names)}
    payload = {
        "info": {"description": "TOA_BBOX"},
        "images": {"file_name": file_name, "width": width, "height": height},
        "categories": [{"id": cid, "name": name} for name, cid in cat_map.items()],
        "annotations": [
            {"id": idx + 1, "category_id": cat_map[name], "bbox": bbox}
            for idx, (name, bbox) in enumerate(objects)
        ],
    }
    return json.dumps(payload).encode("utf-8")


def _coco_crack_json(file_name: str, width: int, height: int, polylines: list[list[float]]) -> bytes:
    payload = {
        "info": {"description": "CRACK_PLINE"},
        "images": {"file_name": file_name, "width": width, "height": height},
        "categories": [{"id": 1, "name": "Crack"}],
        "annotations": [
            {"id": idx + 1, "category_id": 1, "polyline": [poly]}
            for idx, poly in enumerate(polylines)
        ],
    }
    return json.dumps(payload).encode("utf-8")


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(payload)
        self.status = status
        self.headers = headers or {}

    def getcode(self) -> int:
        return self.status

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


# ---------------------------------------------------------------------------
# 1. roadcls.aihub_client tests
# ---------------------------------------------------------------------------


def test_load_api_key_env_local_and_no_parent_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_dir = tmp_path / "parent"
    child_dir = parent_dir / "project"
    child_dir.mkdir(parents=True)
    parent_secret = "parent-secret-must-not-leak"
    (parent_dir / ".env").write_text(f"AIHUB_APIKEY={parent_secret}\n", encoding="utf-8")

    monkeypatch.delenv("AIHUB_APIKEY", raising=False)
    with pytest.raises(RuntimeError) as exc_info:
        load_api_key(child_dir)
    assert parent_secret not in str(exc_info.value)

    # Local project_root/.env works.
    local_secret = "local-secret-token"
    (child_dir / ".env").write_text(f"# comment\nAIHUB_APIKEY='{local_secret}'\n", encoding="utf-8")
    assert load_api_key(child_dir) == local_secret

    # Environment variable takes precedence over local .env.
    monkeypatch.setenv("AIHUB_APIKEY", "env-secret-token")
    assert load_api_key(child_dir) == "env-secret-token"


def test_fetch_tree_api_502_body_and_cache_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_path = tmp_path / "tree_cache.txt"

    # HTTP 200 -> "api" and writes cache.
    monkeypatch.setattr(
        aihub_client,
        "urlopen",
        lambda req, timeout=60: _FakeHTTPResponse(SAMPLE_TREE.encode("utf-8"), status=200),
    )
    text, src, code = fetch_tree(179, allow_cache=True, cache_path=cache_path)
    assert src == "api"
    assert code == 200
    assert text == SAMPLE_TREE
    assert cache_path.read_text(encoding="utf-8") == SAMPLE_TREE

    # HTTP 502 with parseable tree body -> "api_error_body".
    def _raise_502_with_tree(req, timeout=60):
        raise HTTPError(
            req.full_url,
            502,
            "Bad Gateway",
            {},
            io.BytesIO(SAMPLE_TREE.encode("utf-8")),
        )

    monkeypatch.setattr(aihub_client, "urlopen", _raise_502_with_tree)
    text502, src502, code502 = fetch_tree(179, allow_cache=True, cache_path=cache_path)
    assert src502 == "api_error_body"
    assert code502 == 502
    assert text502 == SAMPLE_TREE

    # Network failure / unparseable error body -> "cache".
    def _raise_offline(req, timeout=60):
        raise URLError("offline")

    monkeypatch.setattr(aihub_client, "urlopen", _raise_offline)
    text_cache, src_cache, _ = fetch_tree(179, allow_cache=True, cache_path=cache_path)
    assert src_cache == "cache"
    assert text_cache == SAMPLE_TREE


def test_download_tar_rejects_html_and_text_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = RemoteFile(path="1.Training/1.Annotations/test.tar", size="1 KB", filekey=12345)
    dest = tmp_path / "out.tar"

    # Case 1: Content-Type indicates HTML error page.
    monkeypatch.setattr(
        aihub_client,
        "urlopen",
        lambda req, timeout=120: _FakeHTTPResponse(
            b"<html><body>Unauthorized</body></html>",
            status=200,
            headers={"Content-Type": "text/html; charset=utf-8"},
        ),
    )
    with pytest.raises(RuntimeError, match="instead of tar"):
        download_tar(remote, "dummy-key", dest)
    assert not dest.exists()

    # Case 2: Binary content-type header hiding plain-text / HTML error payload.
    monkeypatch.setattr(
        aihub_client,
        "urlopen",
        lambda req, timeout=120: _FakeHTTPResponse(
            b"<!DOCTYPE html><html>Error 403</html>",
            status=200,
            headers={"Content-Type": "application/octet-stream", "Content-Length": "37"},
        ),
    )
    with pytest.raises(RuntimeError, match="not a valid tar archive"):
        download_tar(remote, "dummy-key", dest)
    assert not dest.exists()
    assert not dest.with_name(f"{dest.name}.part").exists()


def test_safe_extract_tar_and_zip_block_escapes(tmp_path: Path) -> None:
    malicious_paths = [
        "../escape.txt",
        "nested/../../escape.txt",
        "/abs/escape.txt",
        "C:\\drive_escape.txt",
    ]

    for idx, bad_name in enumerate(malicious_paths):
        tar_path = tmp_path / f"bad_{idx}.tar"
        with tarfile.open(tar_path, "w") as tf:
            info = tarfile.TarInfo(bad_name)
            data = b"bad"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        with pytest.raises(ValueError):
            safe_extract_tar(tar_path, tmp_path / f"out_tar_{idx}")

        zip_path = tmp_path / f"bad_{idx}.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(bad_name, b"bad")
        with pytest.raises(ValueError):
            safe_extract_zip(zip_path, tmp_path / f"out_zip_{idx}")

    # Escaping symlink inside tar.
    sym_tar = tmp_path / "sym_escape.tar"
    with tarfile.open(sym_tar, "w") as tf:
        info = tarfile.TarInfo("sub/evil_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../outside.txt"
        tf.addfile(info)
    with pytest.raises(ValueError, match="Symlink escapes"):
        safe_extract_tar(sym_tar, tmp_path / "out_sym_tar")

    # Symlink entry inside zip.
    sym_zip = tmp_path / "sym_escape.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zinfo = zipfile.ZipInfo("evil_symlink")
        zinfo.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zinfo, "../../outside.txt")
    with pytest.raises(ValueError, match="Symlink entry"):
        safe_extract_zip(sym_zip, tmp_path / "out_sym_zip")

    # Valid archives extract cleanly.
    ok_zip = tmp_path / "ok.zip"
    with zipfile.ZipFile(ok_zip, "w") as zf:
        zf.writestr("sub/hello.txt", b"hello")
    extracted = safe_extract_zip(ok_zip, tmp_path / "ok_zip_out")
    assert len(extracted) == 1
    assert (tmp_path / "ok_zip_out" / "sub" / "hello.txt").read_bytes() == b"hello"


def test_merge_part_files_numeric_order(tmp_path: Path) -> None:
    src_dir = tmp_path / "parts"
    out_dir = tmp_path / "merged"
    src_dir.mkdir(parents=True)

    # Create .part1 .. .part10 (lexicographic order would misplace .part10 right after .part1).
    expected_chunks = []
    for i in range(1, 11):
        chunk = f"[{i:02d}]".encode("ascii")
        expected_chunks.append(chunk)
        (src_dir / f"data.zip.part{i}").write_bytes(chunk)

    results = merge_part_files(src_dir, out_dir)
    merged_file = out_dir / "data.zip"
    assert merged_file in results
    assert merged_file.read_bytes() == b"".join(expected_chunks)


# ---------------------------------------------------------------------------
# 2. parse_aihub_annotations tests
# ---------------------------------------------------------------------------


def test_parse_aihub_annotations_rules_and_exclusions(tmp_path: Path) -> None:
    toa_dir = tmp_path / "1.Annotations" / "1.TOA" / "1.Training"
    crack_dir = tmp_path / "1.Annotations" / "2.CRACK" / "1.Training"
    toa_dir.mkdir(parents=True)
    crack_dir.mkdir(parents=True)

    toa_zip_1 = toa_dir / "Mainroad_F01.zip"
    toa_zip_2 = toa_dir / "Mainroad_F02.zip"
    crack_zip = crack_dir / "C_Mainroad_F01.zip"

    fn_pothole = "V2F_HY_1237_20210128_075105_E_CH2_Seoul_Sun_Highway_Day_00001.jpg"
    fn_manhole = "V2F_HY_1237_20210128_075205_E_CH2_Seoul_Sun_Highway_Day_00002.jpg"
    fn_filled = "V2F_HY_1237_20210128_075305_E_CH2_Seoul_Sun_Highway_Day_00003.jpg"
    fn_obs_person = "V2F_HY_1237_20210128_075405_E_CH2_Seoul_Sun_Highway_Day_00004.jpg"
    fn_obs_cone = "V2F_HY_1237_20210128_075505_E_CH2_Seoul_Sun_Highway_Day_00005.jpg"
    fn_mixed = "V2F_HY_1237_20210128_075605_E_CH2_Seoul_Sun_Highway_Day_00006.jpg"
    fn_empty = "V2F_HY_1237_20210128_075705_E_CH2_Seoul_Sun_Highway_Day_00007.jpg"
    fn_conflict = "V2F_HY_1237_20210128_075805_E_CH2_Seoul_Sun_Highway_Day_00008.jpg"
    fn_small = "V2F_HY_1237_20210128_075905_E_CH2_Seoul_Sun_Highway_Day_00009.jpg"
    fn_crack_only = "V2F_HY_1237_20210128_080005_E_CH2_Seoul_Sun_Highway_Day_00010.jpg"

    with zipfile.ZipFile(toa_zip_1, "w") as zf:
        zf.writestr("01.json", _coco_toa_json(fn_pothole, 1000, 1000, [("Pothole on road", [100, 100, 200, 200])]))
        zf.writestr("02.json", _coco_toa_json(fn_manhole, 1000, 1000, [("Manhole", [50, 50, 80, 80])]))
        zf.writestr("03.json", _coco_toa_json(fn_filled, 1000, 1000, [("Filled pothole", [60, 60, 90, 90])]))
        zf.writestr(
            "04.json",
            _coco_toa_json(fn_obs_person, 1000, 1000, [("Pothole on road", [10, 10, 200, 200]), ("Person", [300, 300, 100, 200])]),
        )
        zf.writestr(
            "05.json",
            _coco_toa_json(fn_obs_cone, 1000, 1000, [("Pothole on road", [10, 10, 200, 200]), ("Traffic cone", [400, 400, 50, 100])]),
        )
        zf.writestr(
            "06.json",
            _coco_toa_json(fn_mixed, 1000, 1000, [("Pothole on road", [10, 10, 200, 200]), ("Manhole", [500, 500, 80, 80])]),
        )
        zf.writestr("07.json", _coco_toa_json(fn_empty, 1000, 1000, []))
        zf.writestr("08.json", _coco_toa_json(fn_conflict, 1000, 1000, [("Pothole on road", [10, 10, 200, 200])]))
        zf.writestr("09.json", _coco_toa_json(fn_small, 1000, 1000, [("Pothole on road", [10, 10, 10, 10])]))

    with zipfile.ZipFile(toa_zip_2, "w") as zf:
        zf.writestr("08_conflict.json", _coco_toa_json(fn_conflict, 1000, 1000, [("Manhole", [20, 20, 80, 80])]))

    with zipfile.ZipFile(crack_zip, "w") as zf:
        zf.writestr("c_match.json", _coco_crack_json(fn_pothole, 1000, 1000, [[10.0, 10.0, 50.0, 60.0]]))
        zf.writestr("c_only.json", _coco_crack_json(fn_crack_only, 1000, 1000, [[20.0, 20.0, 80.0, 90.0]]))

    samples, excluded = parse_aihub_annotations(
        [toa_zip_1, toa_zip_2, crack_zip],
        min_pothole_area=0.005,
    )

    assert excluded["obstacle_present"] == 2
    assert excluded["pothole_mixed_markers"] == 1
    assert excluded["crack_only"] == 1
    assert excluded["empty_annotation"] == 1
    assert excluded["label_conflict"] == 1
    assert excluded["small_pothole_area"] == 1

    # Small pothole must be excluded, NEVER relabeled to 0.
    kept_by_name = {s["orig_file"]: s for s in samples}
    assert set(kept_by_name) == {fn_pothole, fn_manhole, fn_filled}
    assert fn_small not in kept_by_name

    p = kept_by_name[fn_pothole]
    assert p["label"] == 1
    assert p["has_crack"] is True
    assert p["max_pothole_area_ratio"] == pytest.approx(0.04)
    assert p["pothole_count"] == 1

    m = kept_by_name[fn_manhole]
    assert m["label"] == 0
    assert m["has_manhole"] is True
    assert m["has_filled"] is False
    assert m["has_crack"] is None

    f = kept_by_name[fn_filled]
    assert f["label"] == 0
    assert f["has_filled"] is True
    assert f["has_manhole"] is False


# ---------------------------------------------------------------------------
# 3. roadcls.rdd2022.discover_rdd2022_samples tests
# ---------------------------------------------------------------------------


def _write_voc_xml(path: Path, filename: str, w: int, h: int, objects: list[tuple[str, tuple[int, int, int, int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj_xml = "\n".join(
        f"""  <object>
    <name>{name}</name>
    <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
  </object>"""
        for name, (x1, y1, x2, y2) in objects
    )
    path.write_text(
        f"<annotation><filename>{filename}</filename><size><width>{w}</width><height>{h}</height></size>\n{obj_xml}\n</annotation>",
        encoding="utf-8",
    )


def test_discover_rdd2022_samples_voc_and_yolo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rdd_root = tmp_path / "rdd2022"

    # VOC XML samples under Japan/train
    jp_img = rdd_root / "Japan" / "train" / "images"
    jp_xml = rdd_root / "Japan" / "train" / "annotations" / "xmls"
    _write_image_file(jp_img / "Japan_001.jpg", seed_idx=1, size=(200, 100))
    _write_voc_xml(jp_xml / "Japan_001.xml", "Japan_001.jpg", 200, 100, [("D40", (10, 10, 110, 60))])

    _write_image_file(jp_img / "Japan_002.jpg", seed_idx=2, size=(200, 100))
    _write_voc_xml(jp_xml / "Japan_002.xml", "Japan_002.jpg", 200, 100, [("D00", (10, 10, 80, 40))])

    _write_image_file(jp_img / "Japan_003.jpg", seed_idx=3, size=(200, 100))
    _write_voc_xml(jp_xml / "Japan_003.xml", "Japan_003.jpg", 200, 100, [])

    # Malformed XML
    _write_image_file(jp_img / "Japan_bad_xml.jpg", seed_idx=4, size=(200, 100))
    jp_xml.mkdir(parents=True, exist_ok=True)
    (jp_xml / "Japan_bad_xml.xml").write_text("<annotation><object><name>", encoding="utf-8")

    # Corrupt image with valid XML
    (jp_img / "Japan_corrupt.jpg").write_bytes(b"corrupt-bytes")
    _write_voc_xml(jp_xml / "Japan_corrupt.xml", "Japan_corrupt.jpg", 200, 100, [("D40", (0, 0, 50, 50))])

    # Simulated 0x0 image with valid XML
    zero_img = jp_img / "Japan_zero.jpg"
    _write_image_file(zero_img, seed_idx=5, size=(64, 64))
    _write_voc_xml(jp_xml / "Japan_zero.xml", "Japan_zero.jpg", 64, 64, [("D40", (0, 0, 32, 32))])

    # YOLO TXT samples under Czech/train (default classes: 0=D00, 1=D10, 2=D20, 3=D40)
    cz_img = rdd_root / "Czech" / "train" / "images"
    cz_lbl = rdd_root / "Czech" / "train" / "labels"
    cz_lbl.mkdir(parents=True, exist_ok=True)
    _write_image_file(cz_img / "Czech_001.jpg", seed_idx=6, size=(200, 100))
    (cz_lbl / "Czech_001.txt").write_text("3 0.5 0.5 0.4 0.5\n", encoding="utf-8")

    _write_image_file(cz_img / "Czech_002.jpg", seed_idx=7, size=(200, 100))
    (cz_lbl / "Czech_002.txt").write_text("", encoding="utf-8")

    _write_image_file(cz_img / "Czech_bad_txt.jpg", seed_idx=8, size=(200, 100))
    (cz_lbl / "Czech_bad_txt.txt").write_text("99 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Unlabeled test image -> excluded_missing_label, NEVER labeled 0.
    _write_image_file(rdd_root / "Czech" / "test" / "images" / "Czech_test_001.jpg", seed_idx=9, size=(200, 100))

    orig_open = rdd2022_mod.Image.open

    class _ZeroImg:
        size = (0, 0)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load(self):
            return None

        def getexif(self):
            return {}

        def copy(self):
            return self

    def _fake_open(fp, *args, **kwargs):
        if Path(fp).resolve() == zero_img.resolve():
            return _ZeroImg()
        return orig_open(fp, *args, **kwargs)

    monkeypatch.setattr(rdd2022_mod.Image, "open", _fake_open)
    samples, stats = discover_rdd2022_samples(rdd_root)
    monkeypatch.undo()

    assert stats["excluded_missing_label"] == 1
    assert stats["excluded_invalid_label"] == 2
    assert stats["excluded_unreadable_image"] == 2
    assert stats["kept"] == 5

    by_stem = {Path(s["orig_file"]).name: s for s in samples}
    assert "Czech_test_001.jpg" not in by_stem

    # VOC D40: (100 * 50) / (200 * 100) = 0.25
    assert by_stem["Japan_001.jpg"]["label"] == 1
    assert 0.0 < by_stem["Japan_001.jpg"]["max_pothole_area_ratio"] <= 1.0
    assert by_stem["Japan_001.jpg"]["max_pothole_area_ratio"] == pytest.approx(0.25)

    # VOC D00 crack only -> label=0, has_crack=True
    assert by_stem["Japan_002.jpg"]["label"] == 0
    assert by_stem["Japan_002.jpg"]["has_crack"] is True

    # Empty valid VOC & empty valid YOLO TXT -> label=0, has_crack=False
    assert by_stem["Japan_003.jpg"]["label"] == 0
    assert by_stem["Japan_003.jpg"]["has_crack"] is False
    assert by_stem["Czech_002.jpg"]["label"] == 0
    assert by_stem["Czech_002.jpg"]["has_crack"] is False

    # YOLO D40 -> label=1, ratio=0.20
    assert by_stem["Czech_001.jpg"]["label"] == 1
    assert by_stem["Czech_001.jpg"]["max_pothole_area_ratio"] == pytest.approx(0.2)

    # Unknown AIHub-specific auxiliary fields remain None on RDD2022 samples.
    for sample in samples:
        for aux_key in ("weather", "daytime", "road_type", "has_manhole", "has_filled", "drive"):
            assert sample[aux_key] is None


# ---------------------------------------------------------------------------
# 4. prepare_dataset & 5. roadcls.bundle tests
# ---------------------------------------------------------------------------


def _build_synthetic_sources(root: Path) -> tuple[Path, Path, Path, dict[Path, str]]:
    labels_dir = root / "aihub_labels"
    zips_dir = root / "aihub_zips"
    rdd_dir = root / "rdd2022"
    toa_zip = labels_dir / "1.Training" / "1.TOA" / "Mainroad_F01.zip"
    img_zip = zips_dir / "1.Training" / "2.Images" / "Mainroad_F01.zip"
    toa_zip.parent.mkdir(parents=True, exist_ok=True)
    img_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(toa_zip, "w") as tz, zipfile.ZipFile(img_zip, "w") as iz:
        # 8 distinct AIHub drives (4 pothole, 4 normal) including small (320x240) and large (960x640) images
        for i in range(8):
            is_pos = i < 4
            hhmmss = f"075{i}05"
            w, h = (320, 240) if i == 0 else (960, 640)
            fname = f"V2F_HY_1237_20210128_{hhmmss}_E_CH2_Seoul_Sun_Highway_Day_{i + 1:05d}.png"
            objs = [("Pothole on road", [40, 40, 120, 100])] if is_pos else [("Manhole", [40, 40, 80, 80])]
            tz.writestr(f"a_{i}.json", _coco_toa_json(fname, w, h, objs))
            iz.writestr(fname, _image_bytes(100 + i, size=(w, h), fmt="PNG"))

        # Add a tiny pothole sample that passes min_pothole_area=0.0 but is excluded at 0.01
        small_fname = "V2F_HY_1237_20210128_090005_E_CH2_Seoul_Sun_Highway_Day_00099.png"
        tz.writestr("small.json", _coco_toa_json(small_fname, 1000, 1000, [("Pothole on road", [10, 10, 20, 20])]))
        iz.writestr(small_fname, _image_bytes(199, size=(600, 480), fmt="PNG"))

    # RDD2022: 8 distinct groups (4 D40, 4 D00) + 1 identical-bytes SHA-256 duplicate + 1 unlabeled test image
    jp_img = rdd_dir / "Japan" / "train" / "images"
    jp_xml = rdd_dir / "Japan" / "train" / "annotations" / "xmls"
    for j in range(8):
        is_pos = j < 4
        name = f"Japan_{j + 1:03d}.jpg"
        _write_image_file(jp_img / name, seed_idx=200 + j, size=(640, 480))
        cls_tag = "D40" if is_pos else "D00"
        _write_voc_xml(jp_xml / f"Japan_{j + 1:03d}.xml", name, 640, 480, [(cls_tag, (40, 40, 200, 180))])

    # Duplicate image (same pixels as seed_idx=200, same positive label -> deduplicated by SHA-256)
    _write_image_file(jp_img / "Japan_dup.jpg", seed_idx=200, size=(640, 480))
    _write_voc_xml(jp_xml / "Japan_dup.xml", "Japan_dup.jpg", 640, 480, [("D40", (40, 40, 200, 180))])

    # Unlabeled test image -> excluded
    _write_image_file(rdd_dir / "Czech" / "test" / "images" / "Czech_unlabeled.jpg", seed_idx=299, size=(480, 360))

    zip_hashes = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in zips_dir.rglob("*.zip")
    }
    return labels_dir, zips_dir, rdd_dir, zip_hashes


def test_prepare_dataset_and_resumability_and_bundle(tmp_path: Path) -> None:
    labels_dir, zips_dir, rdd_dir, zip_hashes_before = _build_synthetic_sources(tmp_path / "sources")
    data_dir = tmp_path / "prepared_data"

    cfg = PrepareConfig(
        data_dir=data_dir,
        aihub_labels_dir=labels_dir,
        aihub_zips_dir=zips_dir,
        rdd_dir=rdd_dir,
        seed=123,
        ratios=(0.60, 0.20, 0.20),
        short_side=448,
        upscale_small=False,
    )
    res1 = prepare_dataset(cfg)
    assert res1["reused"] is False
    assert (data_dir / "manifest.csv").is_file()
    assert (data_dir / "dataset_meta.json").is_file()
    assert (data_dir / "checksums.sha256").is_file()
    assert not (data_dir / ".prep_tmp").exists()

    # Source archives remain untouched.
    zip_hashes_after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in zips_dir.rglob("*.zip")}
    assert zip_hashes_after == zip_hashes_before

    # Exclusions & SHA-256 dedup verified.
    assert res1["excluded_stats"]["duplicate_image_sha256"] == 1
    assert res1["excluded_stats"]["excluded_missing_label"] == 1

    records = load_manifest(data_dir / "manifest.csv")
    # 9 AIHub + 8 unique RDD2022 = 17 records
    assert len(records) == 17
    assert all("/" in r.path and not r.path.startswith("/") and "\\" not in r.path for r in records)

    # Verify resize policy: large images resized to short_side=448; small 320x240 NOT upscaled.
    small_rec = next(r for r in records if r.orig_width == 320)
    with Image.open(data_dir / small_rec.path) as im_small:
        assert im_small.size == (320, 240)
    large_rec = next(r for r in records if r.orig_width == 960)
    with Image.open(data_dir / large_rec.path) as im_large:
        assert min(im_large.size) == 448

    # Counts & metadata & integrity pass with zero group leakage.
    meta = json.loads((data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    assert meta["dataset_id"] == res1["dataset_id"]
    assert "by_source_split_label" in meta["counts"]
    report = validate_manifest(
        data_dir / "manifest.csv",
        data_dir,
        check_files=True,
        check_readable=True,
        meta_path=data_dir / "dataset_meta.json",
    )
    assert report.valid is True
    assert verify_dataset_integrity(data_dir, check_hashes=True, check_readable=True)["ok"] is True

    # Resumability: identical config/inputs returns reused=True.
    res_reused = prepare_dataset(cfg)
    assert res_reused["reused"] is True
    assert res_reused["dataset_id"] == res1["dataset_id"]

    # Changing min_pothole_area invalidates state and rebuilds (reused=False).
    cfg_area = PrepareConfig(
        data_dir=data_dir,
        aihub_labels_dir=labels_dir,
        aihub_zips_dir=zips_dir,
        rdd_dir=rdd_dir,
        seed=123,
        ratios=(0.60, 0.20, 0.20),
        min_pothole_area=0.01,
        short_side=448,
        upscale_small=False,
    )
    res_area = prepare_dataset(cfg_area)
    assert res_area["reused"] is False
    assert res_area["excluded_stats"]["small_pothole_area"] == 1
    assert len(load_manifest(data_dir / "manifest.csv")) == 16

    # Changing short_side invalidates state and rebuilds with new dimensions.
    cfg_resize = PrepareConfig(
        data_dir=data_dir,
        aihub_labels_dir=labels_dir,
        aihub_zips_dir=zips_dir,
        rdd_dir=rdd_dir,
        seed=123,
        ratios=(0.60, 0.20, 0.20),
        min_pothole_area=0.01,
        short_side=384,
        upscale_small=False,
    )
    res_resize = prepare_dataset(cfg_resize)
    assert res_resize["reused"] is False
    resized_large = next(r for r in load_manifest(data_dir / "manifest.csv") if r.orig_width == 960)
    with Image.open(data_dir / resized_large.path) as im_384:
        assert min(im_384.size) == 384

    # Export and import bundle into second directory preserving unrelated directories (e.g. target_dir/aihub).
    bundle_path = tmp_path / "road_bundle.tar.gz"
    exp_info = export_bundle(data_dir, bundle_path)
    assert exp_info["dataset_id"] == res_resize["dataset_id"]

    target_dir = tmp_path / "imported_data"
    unrelated_file = target_dir / "aihub" / "do_not_delete.txt"
    unrelated_file.parent.mkdir(parents=True)
    unrelated_file.write_text("keep-intact", encoding="utf-8")

    imp_info = import_bundle(bundle_path, target_dir, expected_dataset_id=res_resize["dataset_id"])
    assert imp_info["verified"] is True
    assert imp_info["dataset_id"] == res_resize["dataset_id"]
    assert imp_info["manifest_sha256"] == exp_info["manifest_sha256"]
    assert unrelated_file.read_text(encoding="utf-8") == "keep-intact"

    src_recs = [(r.path, r.label, r.split, r.source, r.group) for r in load_manifest(data_dir / "manifest.csv")]
    dst_recs = [(r.path, r.label, r.split, r.source, r.group) for r in load_manifest(target_dir / "manifest.csv")]
    assert src_recs == dst_recs

    # expected_dataset_id mismatch fails loudly.
    with pytest.raises(ValueError, match="Dataset ID mismatch"):
        import_bundle(bundle_path, tmp_path / "wrong_id_target", expected_dataset_id="0" * 64)

    # Tampered image bytes inside a bundle fail verification loudly.
    tampered_bundle = tmp_path / "tampered_bundle.zip"
    first_rel = src_recs[0][0]
    with tarfile.open(bundle_path, "r:gz") as tf, zipfile.ZipFile(tampered_bundle, "w") as zf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fh = tf.extractfile(member)
            assert fh is not None
            payload = fh.read()
            if member.name == first_rel:
                payload = payload[:-4] + b"\x00\x00\x00\x00"
            zf.writestr(member.name, payload)
    with pytest.raises(RuntimeError, match="failed verification"):
        import_bundle(tampered_bundle, tmp_path / "tampered_target")

    # Missing image file inside a bundle fails verification loudly.
    missing_bundle = tmp_path / "missing_bundle.zip"
    with tarfile.open(bundle_path, "r:gz") as tf, zipfile.ZipFile(missing_bundle, "w") as zf:
        for member in tf.getmembers():
            if not member.isfile() or member.name == first_rel:
                continue
            fh = tf.extractfile(member)
            assert fh is not None
            zf.writestr(member.name, fh.read())
    with pytest.raises(RuntimeError, match="failed verification"):
        import_bundle(missing_bundle, tmp_path / "missing_target")


def test_kaggle_credentials_env_dotenv_and_no_parent_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_dir = tmp_path / "parent"
    proj_dir = parent_dir / "project"
    proj_dir.mkdir(parents=True)

    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(rdd2022_mod.Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))

    # Parent .env must NEVER be read implicitly.
    (parent_dir / ".env").write_text("KAGGLE_USERNAME=parent_user\nKAGGLE_KEY=parent_secret_999\n", encoding="utf-8")
    with pytest.raises(RuntimeError) as exc_info:
        rdd2022_mod._resolve_kaggle_credentials(proj_dir)
    assert "parent_secret_999" not in str(exc_info.value)

    # Project root .env username + key resolves cleanly.
    (proj_dir / ".env").write_text(
        'KAGGLE_USERNAME="proj_user"\nKAGGLE_KEY=\'proj_secret_123\'\n',
        encoding="utf-8",
    )
    creds = rdd2022_mod._resolve_kaggle_credentials(proj_dir)
    assert creds == {"KAGGLE_USERNAME": "proj_user", "KAGGLE_KEY": "proj_secret_123"}

    # Environment variable takes precedence over project .env.
    monkeypatch.setenv("KAGGLE_API_TOKEN", "env_tok_abc")
    creds_env = rdd2022_mod._resolve_kaggle_credentials(proj_dir)
    assert creds_env == {"KAGGLE_API_TOKEN": "env_tok_abc"}


def test_download_rdd2022_uses_official_kaggle_api_and_safe_extract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    (proj_dir / ".env").write_text(
        "KAGGLE_USERNAME=test_user\nKAGGLE_KEY=test_secret_key\n",
        encoding="utf-8",
    )
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)

    calls: list[dict[str, object]] = []

    class _FakeKaggleApi:
        def authenticate(self) -> None:
            calls.append(
                {
                    "action": "auth",
                    "user": os.environ.get("KAGGLE_USERNAME"),
                    "key": os.environ.get("KAGGLE_KEY"),
                }
            )

        def dataset_download_files(
            self,
            dataset: str,
            *,
            path: str,
            unzip: bool = False,
            quiet: bool = True,
        ) -> None:
            calls.append({"action": "download", "dataset": dataset, "unzip": unzip})
            out_zip = Path(path) / "rdd-2022.zip"
            with zipfile.ZipFile(out_zip, "w") as zf:
                zf.writestr("Japan/train/images/jp_01.jpg", _image_bytes(1, (32, 32)))
                zf.writestr("Japan/train/annotations/xmls/jp_01.xml", "<annotation/>")

    fake_kaggle = types.ModuleType("kaggle")
    fake_api_pkg = types.ModuleType("kaggle.api")
    fake_api_ext = types.ModuleType("kaggle.api.kaggle_api_extended")
    fake_api_ext.KaggleApi = _FakeKaggleApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle", fake_kaggle)
    monkeypatch.setitem(sys.modules, "kaggle.api", fake_api_pkg)
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_api_ext)

    out_dir = tmp_path / "rdd_out"
    res = download_rdd2022_kaggle(out_dir, "aliabdelmenam/rdd-2022", project_root=proj_dir)
    assert res == out_dir
    assert calls[0] == {"action": "auth", "user": "test_user", "key": "test_secret_key"}
    assert calls[1] == {"action": "download", "dataset": "aliabdelmenam/rdd-2022", "unzip": False}
    # Temporary env injection is restored after download returns.
    assert "KAGGLE_USERNAME" not in os.environ
    assert "KAGGLE_KEY" not in os.environ
    assert (out_dir / "Japan" / "train" / "images" / "jp_01.jpg").is_file()
    meta = json.loads((out_dir / ".rdd2022_source_meta.json").read_text(encoding="utf-8"))
    assert meta["download_backend"] == "kaggle_api"

    # Unsafe zip entry inside downloaded zip is rejected by safe_extract_zip.
    class _UnsafeKaggleApi(_FakeKaggleApi):
        def dataset_download_files(self, dataset: str, *, path: str, unzip: bool = False, quiet: bool = True) -> None:
            with zipfile.ZipFile(Path(path) / "bad.zip", "w") as zf:
                zf.writestr("../escape.txt", "boom")

    fake_api_ext.KaggleApi = _UnsafeKaggleApi  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="traversal|escapes|Unsafe"):
        download_rdd2022_kaggle(tmp_path / "rdd_bad", "aliabdelmenam/rdd-2022", project_root=proj_dir)
