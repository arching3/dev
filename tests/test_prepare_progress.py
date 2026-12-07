import io
import tarfile
import threading
from pathlib import Path

import pytest

from roadcls import aihub_client
from roadcls.aihub_client import RemoteFile
from roadcls.progress import ProgressReporter


def test_completed_tar_is_reused_without_network(tmp_path, monkeypatch):
    target = tmp_path / "download.tar"
    with tarfile.open(target, "w") as tf:
        entry = tarfile.TarInfo("sample.zip")
        entry.size = 4
        tf.addfile(entry, io.BytesIO(b"data"))
    def offline(*args, **kwargs):
        pytest.fail("Completed download must not access AIHub")
    monkeypatch.setattr(aihub_client, "urlopen", offline)
    assert aihub_client.download_tar(RemoteFile("sample.zip", "1 KB", 1), "key", target) == target


def test_retry_resumes_partial_transfer(tmp_path, monkeypatch):
    from urllib.error import HTTPError
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as tf:
        entry = tarfile.TarInfo("sample.zip")
        entry.size = 4
        tf.addfile(entry, io.BytesIO(b"data"))
    data = payload.getvalue()
    calls = []
    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Length": str(len(data) - 512)}
    def request(req, timeout):
        calls.append(req.get_header("Range"))
        if len(calls) == 1:
            raise HTTPError(req.full_url, 503, "busy", {}, io.BytesIO())
        return Response(data[512:])
    target = tmp_path / "download.tar"
    target.with_suffix(".tar.part").write_bytes(data[:512])
    monkeypatch.setattr(aihub_client, "urlopen", request)
    aihub_client.download_tar(RemoteFile("sample.zip", "1 KB", 1), "key", target, retry_delay=0)
    assert target.read_bytes() == data
    assert calls == ["bytes=512-", "bytes=512-"]


def test_pipeline_overlaps_but_downloads_one_at_a_time():
    from roadcls.acquisition import pipeline
    processing = threading.Event()
    overlapped = threading.Event()
    active = 0
    def download(item):
        nonlocal active
        active += 1
        assert active == 1
        if item == 2:
            assert processing.wait(2)
            overlapped.set()
        active -= 1
        return item * 10
    results = []
    for item, result in pipeline([1, 2, 3], download, can_prefetch=lambda a, b: True):
        if item == 1:
            processing.set()
            assert overlapped.wait(2)
        results.append((item, result))
    assert results == [(1, 10), (2, 20), (3, 30)]


def test_partial_label_cache_still_fetches_missing_archives(tmp_path, monkeypatch):
    from roadcls.acquisition import ensure_annotations
    import zipfile
    root = tmp_path / "labels"
    root.mkdir()
    with zipfile.ZipFile(root / "first.zip", "w") as zf:
        zf.writestr("a.json", "{}")
    remotes = [RemoteFile("first.zip", "1 KB", 1), RemoteFile("second.zip", "1 KB", 2)]
    requested = []
    def download(remote, key, target, **kwargs):
        requested.append(remote.filekey)
        with tarfile.open(target, "w") as tf:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("b.json", "{}")
            entry = tarfile.TarInfo(remote.path)
            entry.size = len(buf.getvalue())
            tf.addfile(entry, io.BytesIO(buf.getvalue()))
        return target
    monkeypatch.setattr(aihub_client, "download_tar", download)
    reporter = ProgressReporter(0)
    paths = ensure_annotations(remotes, root, lambda: "key", reporter)
    assert {p.name for p in paths} == {"first.zip", "second.zip"}
    assert requested == [2]
    # A stale marker cannot hide a deleted archive.
    (root / "second.zip").unlink()
    ensure_annotations(remotes, root, lambda: "key", reporter)
    assert requested == [2, 2]


def test_parallel_conversion_preserves_dataset_identity(tmp_path):
    from test_prepare_and_bundle import _build_synthetic_sources
    from roadcls.prepare import PrepareConfig, prepare_dataset
    labels, zips, rdd, _ = _build_synthetic_sources(tmp_path / "sources")
    options = dict(aihub_labels_dir=labels, aihub_zips_dir=zips, rdd_dir=rdd, verbosity=0)
    first = prepare_dataset(PrepareConfig(data_dir=tmp_path / "one", workers=1, **options))
    second = prepare_dataset(PrepareConfig(data_dir=tmp_path / "many", workers=3, **options))
    assert first["dataset_id"] == second["dataset_id"]
    assert (tmp_path / "one/manifest.csv").read_bytes() == (tmp_path / "many/manifest.csv").read_bytes()


def test_build_quiet_mode_keeps_stdout_machine_readable(tmp_path):
    from test_prepare_and_bundle import _build_synthetic_sources
    import json
    import subprocess
    import sys
    labels, zips, _, _ = _build_synthetic_sources(tmp_path / "sources")
    completed = subprocess.run([
        sys.executable, str(Path(__file__).resolve().parents[1] / "build.py"),
        "--data-only", "--prepare", "--quiet", "--workers", "2",
        "--data-dir", str(tmp_path / "prepared"),
        "--aihub-labels-dir", str(labels), "--aihub-zips-dir", str(zips),
    ], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert json.loads(completed.stdout)["counts"]["total"] == 9


def test_pipeline_disk_backpressure_prevents_prefetch():
    from roadcls.acquisition import pipeline
    acquired = []
    def download(item):
        acquired.append(item)
        return item
    flow = pipeline([1, 2], download, can_prefetch=lambda a, b: False)
    assert next(flow) == (1, 1)
    assert acquired == [1]
    assert next(flow) == (2, 2)
    flow.close()


def test_pipeline_close_cancels_inflight_download():
    from roadcls.acquisition import pipeline
    cancelled = threading.Event()
    started = threading.Event()
    finished = threading.Event()
    def download(item):
        if item == 2:
            started.set()
            assert cancelled.wait(2)
            finished.set()
        return item
    flow = pipeline([1, 2], download, can_prefetch=lambda a, b: True, on_close=cancelled.set)
    assert next(flow) == (1, 1)
    assert started.wait(2)
    flow.close()
    assert finished.is_set()


def test_kaggle_inventory_detects_deleted_extracted_file(tmp_path):
    from roadcls.rdd2022 import rdd_cache_complete
    import json
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    (tmp_path / ".rdd2022_source_meta.json").write_text(json.dumps({"files": {"image.jpg": 5}}))
    assert rdd_cache_complete(tmp_path)
    image.unlink()
    assert not rdd_cache_complete(tmp_path)


def test_kaggle_completed_zip_survives_failed_extraction(tmp_path, monkeypatch):
    import roadcls.rdd2022 as rdd
    import zipfile
    cache = tmp_path / ".kaggle_download"
    cache.mkdir()
    with zipfile.ZipFile(cache / "rdd-2022.zip", "w") as zf:
        zf.writestr("Japan/train/images/a.jpg", b"image")
    def no_credentials(*a):
        pytest.fail("A completed ZIP should be reused before requesting credentials")
    monkeypatch.setattr(rdd, "_resolve_kaggle_credentials", no_credentials)
    rdd.download_rdd2022_kaggle(tmp_path, progress=ProgressReporter(0))
    assert (tmp_path / "Japan/train/images/a.jpg").read_bytes() == b"image"
    assert rdd.rdd_cache_complete(tmp_path)


def test_kaggle_rest_auth_remains_independent_of_download_cache(monkeypatch):
    import roadcls.rdd2022 as rdd
    monkeypatch.setattr(rdd, "_resolve_kaggle_credentials", lambda root: {"KAGGLE_API_TOKEN": "test-token"})
    assert rdd._resolve_kaggle_auth_header() == {"Authorization": "Bearer test-token"}


@pytest.mark.parametrize("cache_location", [".prep_tmp/key_77/merged", "aihub/images/1.Training/2.Images"])
def test_remote_preparation_reuses_extracted_zip_after_interruption(tmp_path, monkeypatch, cache_location):
    from test_prepare_and_bundle import _build_synthetic_sources
    import roadcls.prepare as prepare
    labels, zips, _, _ = _build_synthetic_sources(tmp_path / "sources")
    source = next(zips.rglob("*.zip"))
    # Synthetic annotations point at this archive; reproduce a completed extraction
    # whose TAR was cleaned just before a cancelled image conversion.
    data = tmp_path / "data"
    merged = data / cache_location
    merged.mkdir(parents=True)
    import shutil
    shutil.copy2(source, merged / source.name)
    remote = RemoteFile(f"1.Training/2.Images/{source.name}", "1 MB", 77)
    monkeypatch.setattr(prepare, "fetch_tree", lambda *a, **k: ("tree", 200, False))
    monkeypatch.setattr(prepare, "parse_tree", lambda text: [remote])
    monkeypatch.setattr(prepare, "load_api_key", lambda *a: "key")
    def no_network(*a, **k):
        pytest.fail("Complete extracted ZIP must be reused before downloading TAR")
    monkeypatch.setattr(prepare, "download_tar", no_network)
    result = prepare.prepare_dataset(prepare.PrepareConfig(
        data_dir=data, aihub_labels_dir=labels, aihub_filekeys=(77,),
        download_aihub=True, verbosity=0,
    ))
    assert result["counts"]["total"] > 0
    # Extending the requested filekey list must retain verified JPEG cache for
    # earlier filekeys even after their raw archives have been cleaned.
    extended = prepare.prepare_dataset(prepare.PrepareConfig(
        data_dir=data, aihub_labels_dir=labels, aihub_filekeys=(77, 88),
        download_aihub=True, verbosity=0,
    ))
    assert extended["counts"] == result["counts"]
