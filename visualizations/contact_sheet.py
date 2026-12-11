"""Make a contact sheet (grid of evenly spaced frames) from a rendered MP4 for quick review.

Runs in the Manim environment (uses PyAV + Pillow, both installed with manim).

    .venv-manim/Scripts/python.exe visualizations/contact_sheet.py media/videos/vit/480p15/ViTB16.mp4
    .venv-manim/Scripts/python.exe visualizations/contact_sheet.py VIDEO.mp4 --frames 16 --cols 4 --out sheet.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import av
from PIL import Image, ImageDraw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--width", type=int, default=640, help="width of each tile")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    with av.open(str(args.video)) as container:
        stream = container.streams.video[0]
        frames = [f.to_image() for f in container.decode(stream)]
        fps = float(stream.average_rate or 15)
    if not frames:
        raise SystemExit(f"No frames in {args.video}")
    n = min(args.frames, len(frames))
    idxs = [round(i * (len(frames) - 1) / max(n - 1, 1)) for i in range(n)]
    tile_w = args.width
    tile_h = round(frames[0].height * tile_w / frames[0].width)
    rows = (n + args.cols - 1) // args.cols
    sheet = Image.new("RGB", (args.cols * tile_w, rows * tile_h), "black")
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(idxs):
        x, y = (k % args.cols) * tile_w, (k // args.cols) * tile_h
        sheet.paste(frames[i].resize((tile_w, tile_h)), (x, y))
        draw.text((x + 6, y + 4), f"{i / fps:5.1f}s", fill="yellow")
    out = args.out or args.video.with_suffix(".sheet.png")
    sheet.save(out)
    print(f"{out}  ({len(frames)} frames, {len(frames) / fps:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
