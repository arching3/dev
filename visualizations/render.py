"""Render the RoadCls architecture videos with Manim (run inside .venv-manim).

    .venv-manim/Scripts/python.exe visualizations/render.py                 # all scenes, 1080p60
    .venv-manim/Scripts/python.exe visualizations/render.py -q l            # 480p15 draft
    .venv-manim/Scripts/python.exe visualizations/render.py --only vit swin --png
    .venv-manim/Scripts/python.exe visualizations/render.py --list

Videos are collected into ``media/roadcls/<quality>/<name>.mp4`` (+ ``.png`` last frame
with ``--png``); Manim's own cache stays under ``media/videos`` and ``media/images``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE_DIR = ROOT / "visualizations" / "scenes"
ARCH_DIR = ROOT / "visualizations" / "arch"
MEDIA = ROOT / "media"

# name -> (scene file, Scene class, required arch JSON keys)
SCENES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "vgg16_bn": ("vgg16_bn.py", "VGG16BN", ("vgg16_bn_full",)),
    "resnet50": ("resnet50.py", "ResNet50", ("resnet50_full",)),
    "mixer_b16": ("mixer_b16.py", "MixerB16", ("mixer_b16_full",)),
    "vit_b16": ("vit_b16.py", "ViTB16", ("vit_b16_full",)),
    "swin_base": ("swin_base.py", "SwinB", ("swin_base_full",)),
    "dinov2_vitb14": ("dinov2_vitb14.py", "DINOv2B14", ("dinov2_vitb14_full",)),
    "unet_resnet50": ("unet_resnet50.py", "UNetResNet50", ("unet_resnet50_full",)),
    "deeplabv3_resnet50": ("deeplabv3_resnet50.py", "DeepLabV3ResNet50", ("deeplabv3_resnet50_full",)),
    "yolo11m_seg": ("yolo11m_seg.py", "YOLO11mSeg", ("yolo11m_seg_full",)),
    "vit_compare": ("vit_compare.py", "ViTExperimentCompare",
                    ("vit_b16_linear_probe", "vit_b16_last4", "vit_b16_full", "vit_b16_384",
                     "vit_b16_full_bbox_crop")),
}
QUALITY_DIR = {"l": "480p15", "m": "720p30", "h": "1080p60", "p": "1440p60", "k": "2160p60"}


def select(only: list[str] | None) -> list[str]:
    if not only:
        return list(SCENES)
    picked = []
    for token in only:
        hits = [n for n in SCENES if n == token] or [n for n in SCENES if n.startswith(token)]
        if not hits:
            raise SystemExit(f"Unknown scene {token!r}. Use --list.")
        picked += [h for h in hits if h not in picked]
    return picked


def run_manim(scene_file: str, cls: str, quality: str, extra: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "manim", "render", f"-q{quality}", "--media_dir", str(MEDIA),
           *extra, str(SCENE_DIR / scene_file), cls]
    return subprocess.run(cmd, cwd=SCENE_DIR, text=True, encoding="utf-8", errors="replace",
                          capture_output=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-q", "--quality", choices=list(QUALITY_DIR), default="h",
                    help="l=480p15 draft, m=720p30, h=1080p60 (default), p=1440p60, k=2160p60")
    ap.add_argument("--only", nargs="*", help="scene names or prefixes (see --list)")
    ap.add_argument("--png", action="store_true", help="also save the final frame as PNG")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for name, (f, cls, keys) in SCENES.items():
            print(f"{name:<20} {f:<24} {cls:<22} needs {', '.join(keys)}")
        return 0

    names = select(args.only)
    missing = sorted({k for n in names for k in SCENES[n][2] if not (ARCH_DIR / f"{k}.json").is_file()})
    act_dir = ROOT / "visualizations" / "activations"
    missing_act = sorted({k for n in names for k in SCENES[n][2] if not (act_dir / k / "summary.json").is_file()})
    if missing_act:
        print("Missing activations: " + ", ".join(missing_act), file=sys.stderr)
        print("Run in the training env first:  .venv/Scripts/python.exe visualizations/extract_activations.py",
              file=sys.stderr)
        return 2
    if missing:
        print("Missing structure JSON: " + ", ".join(missing), file=sys.stderr)
        print("Run in the training env first:  .venv/Scripts/python.exe visualizations/extract_arch.py",
              file=sys.stderr)
        return 2

    qdir = QUALITY_DIR[args.quality]
    out_dir = MEDIA / "roadcls" / qdir
    out_dir.mkdir(parents=True, exist_ok=True)
    report, failures = [], 0
    for name in names:
        scene_file, cls, _ = SCENES[name]
        t0 = time.time()
        proc = run_manim(scene_file, cls, args.quality, [])
        video = MEDIA / "videos" / Path(scene_file).stem / qdir / f"{cls}.mp4"
        ok = proc.returncode == 0 and video.is_file()
        if ok:
            shutil.copy2(video, out_dir / f"{name}.mp4")
        else:
            failures += 1
            tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-25:])
            print(f"[FAIL] {name}\n{tail}", file=sys.stderr)
        png_ok = None
        if ok and args.png:
            p2 = run_manim(scene_file, cls, args.quality, ["-s"])
            png = sorted((MEDIA / "images" / Path(scene_file).stem).glob(f"{cls}*.png"),
                         key=lambda p: p.stat().st_mtime)
            png_ok = p2.returncode == 0 and bool(png)
            if png_ok:
                shutil.copy2(png[-1], out_dir / f"{name}.png")
        dt = time.time() - t0
        print(f"[{'OK' if ok else 'FAIL'}] {name:<20} {dt:6.1f}s  -> {out_dir / (name + '.mp4') if ok else '-'}"
              + ("" if png_ok is None else f"  png={'ok' if png_ok else 'FAIL'}"))
        report.append({"name": name, "scene": f"{scene_file}:{cls}", "ok": ok, "png": png_ok, "sec": round(dt, 1)})
    (out_dir / "render_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
