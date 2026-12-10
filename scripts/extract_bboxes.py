"""Extract an annotation index and optionally render a crop inspection grid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadcls.bboxes import SymmetricBBoxCropper, extract_manifest_bboxes


def preview_grid(index: dict, data_dir: Path, output: Path, seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    from roadcls.data import safe_rel_path

    rng = random.Random(seed)
    cropper = SymmetricBBoxCropper(index, prob=1, seed=seed)
    groups = [[], []]
    for path, sample in sorted(index["samples"].items()):
        if sample["split"] != "train":
            continue
        label = sample["label"]
        if label == 0 or (label == 1 and sample["pothole_boxes"]):
            groups[label].append(path)
    fig, axes = plt.subplots(4, 8, figsize=(24, 12))
    for label in (1, 0):
        paths = groups[label]
        rng.shuffle(paths)
        if label == 0:
            buckets = {name: [] for name in ("Manhole", "Filled pothole", "Crack", "Road pseudo")}
            for path in paths:
                types = index["samples"][path]["normal_box_types"]
                key = next((t for t in types if t in ("Manhole", "Filled pothole")), None)
                key = key or ("Crack" if types else "Road pseudo")
                buckets[key].append(path)
            paths = []
            for offset in range(8):
                for bucket in buckets.values():
                    if offset < len(bucket):
                        paths.append(bucket[offset])
        for i in range(8):
            row, col = (0 if label == 1 else 2) + i // 4, (i % 4) * 2
            original_ax, crop_ax = axes[row, col], axes[row, col + 1]
            original_ax.axis("off"); crop_ax.axis("off")
            if not paths:
                original_ax.set_title("No eligible samples")
                continue
            path = paths[i % len(paths)]
            try:
                with Image.open(safe_rel_path(path, data_dir)) as handle:
                    image = handle.convert("RGB")
                result = cropper.sample_crop_box(path, *image.size, label=label)
                if result is None:
                    continue
                (left, top, right, bottom), mode = result
                x1, y1, x2, y2 = cropper.last_sample_box
                original_ax.imshow(image)
                original_ax.add_patch(Rectangle((x1*image.width, y1*image.height), (x2-x1)*image.width,
                                                (y2-y1)*image.height, fill=False, edgecolor="yellow", linewidth=1.5))
                original_ax.add_patch(Rectangle((left, top), right-left, bottom-top, fill=False, edgecolor="cyan", linewidth=1.5))
                original_ax.set_title(mode, fontsize=8)
                crop_ax.imshow(image.crop((left, top, right, bottom)))
                crop_ax.set_title("Crop", fontsize=8)
            except (OSError, ValueError):
                original_ax.set_title("Image unavailable", fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--aihub-labels-dir", type=Path)
    parser.add_argument("--rdd-raw-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preview-grid", type=Path)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    output = args.output or args.data_dir / "bboxes.json"
    index = extract_manifest_bboxes(args.manifest or args.data_dir / "manifest.csv", args.data_dir,
                                    aihub_labels_dir=args.aihub_labels_dir, rdd_raw_dir=args.rdd_raw_dir,
                                    output_path=output)
    checksums_path = output.parent / "checksums.sha256"
    if output.name == "bboxes.json" and checksums_path.is_file():
        import hashlib
        from roadcls.bundle import upsert_checksum_entry

        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        upsert_checksum_entry(checksums_path, "bboxes.json", digest)
    if args.preview_grid:
        preview_grid(index, args.data_dir, args.preview_grid, args.seed)
    print(json.dumps(index["stats"], ensure_ascii=False, indent=2) if args.json else f"Wrote {output}: {index['stats']}")


if __name__ == "__main__":
    main()
