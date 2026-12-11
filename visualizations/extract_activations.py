"""Pass real images (one pothole, one normal from images/) through every run and save what the data looks like.

Runs in the *training* environment. For each run it loads ``best.pth`` (strict), applies the
run's own test preprocessing (resize + normalize from config.json), hooks the same stages as
``extract_arch.py`` and saves for every stage a heatmap PNG:

* feature maps ``C×H×W`` / ``H×W×C``  -> per-position L2 norm over channels (activation strength)
* token sequences ``N×D``              -> prefix (CLS) tokens dropped, projection of each patch token
                                         on the first principal component, on the √N×√N patch grid
* vectors ``D``                        -> values laid out row-major on a small grid

Images come from images/ (labels.json). Own photos (IMG_*) need no credit; web images are only
eligible under CC0 / CC BY (no share-alike) and their attribution is stored for on-screen credit.

plus the resized model input, the logits and softmax probabilities.

Output: ``visualizations/activations/<experiment_key>/<sample>/{input,<stage_id>}.png`` and
``.../summary.json``; ``visualizations/activations/samples.json`` records the chosen images.

    .venv/Scripts/python.exe visualizations/extract_activations.py
    .venv/Scripts/python.exe visualizations/extract_activations.py --pothole IMG_x.jpg --normal IMG_y.jpg
    .venv/Scripts/python.exe visualizations/extract_activations.py --auto   # pick most confident correct pair
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "visualizations"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from extract_arch import STAGE_SPECS, build_offline_model, first_tensor, get_module  # noqa: E402
from roadcls.experiments import base_transform  # noqa: E402

OUT_DIR = ROOT / "visualizations" / "activations"
IMAGES_DIR = ROOT / "images"
# Own photos (no third-party attribution needed); chosen with --auto over all 13 runs on 2026-12-12.
DEFAULT_SAMPLES = {"pothole": "IMG_20261208_085749.jpg", "normal": "IMG_20261208_113501.jpg"}
CLASSES = ("normal", "pothole")
TILE = 224  # saved heatmap size (nearest upscale keeps the real grid visible)
CMAP = colormaps["inferno"]


# --------------------------------------------------------------------------- helpers
def load_labels() -> dict[str, str]:
    return json.loads((IMAGES_DIR / "labels.json").read_text(encoding="utf-8"))


def to_grid(t: torch.Tensor, layout: str) -> tuple[np.ndarray, str]:
    """Reduce one stage output (batch removed) to a 2-D map and describe the reduction."""
    t = t.detach().float().cpu()
    if layout == "nchw" and t.dim() == 3:
        if t.shape[1] * t.shape[2] == 1:  # pooled C×1×1 -> vector
            return vec_grid(t.flatten()), "vector"
        return t.norm(dim=0).numpy(), "channel_l2"
    if layout == "nhwc" and t.dim() == 3:
        return t.norm(dim=-1).numpy(), "channel_l2"
    if t.dim() == 2:  # tokens N×D: L2 norms are dominated by a few outlier tokens, so use PCA-1
        n = t.shape[0]
        side = int(math.isqrt(n))
        prefix = n - side * side
        return pca1(t[prefix:]).reshape(side, side), f"token_pca1(prefix={prefix})"
    if t.dim() == 1:
        return vec_grid(t), "vector"
    raise ValueError(f"cannot map shape {tuple(t.shape)} with layout {layout}")


def pca1(x: torch.Tensor) -> np.ndarray:
    """Projection of each row on the first principal component (sign: positive skew).

    The component is fitted on inlier tokens only: ViTs keep a few very high-norm "register-like"
    tokens that would otherwise own the first component.
    """
    norms = x.norm(dim=-1)
    inlier = norms <= 3 * norms.median()
    fit_x = x[inlier] if int(inlier.sum()) >= 8 else x
    mean = fit_x.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(fit_x - mean, q=1, center=False)
    proj = ((x - mean) @ v[:, 0]).numpy()
    if np.mean((proj - proj.mean()) ** 3) < 0:
        proj = -proj
    return proj


def vec_grid(v: torch.Tensor) -> np.ndarray:
    n = v.numel()
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    out = np.full(rows * cols, np.nan, dtype=np.float32)
    out[:n] = v.numpy()
    return out.reshape(rows, cols)


def save_heatmap(grid: np.ndarray, path: Path, clip: float = 1.0) -> None:
    g = grid.astype(np.float32)
    finite = np.isfinite(g)
    lo, hi = np.percentile(g[finite], clip), np.percentile(g[finite], 100 - clip)
    norm = np.clip((g - lo) / (hi - lo + 1e-8), 0, 1)
    rgba = (CMAP(norm) * 255).astype(np.uint8)
    rgba[~finite] = (15, 17, 23, 255)
    img = Image.fromarray(rgba[..., :3])
    h, w = g.shape
    scale = max(1, TILE // max(h, w))
    img = img.resize((w * scale, h * scale), Image.NEAREST)
    if max(img.size) < TILE:
        img = img.resize((round(img.width * TILE / max(img.size)), round(img.height * TILE / max(img.size))),
                         Image.NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def prepare(img_path: Path, cfg: dict) -> tuple[torch.Tensor, Image.Image]:
    pre = cfg["preprocess"]
    size = int(pre["image_size"])
    tf = base_transform(size, mean=tuple(pre["mean"]), std=tuple(pre["std"]))
    with Image.open(img_path) as h:
        rgb = ImageOps.exif_transpose(h).convert("RGB")  # same as roadcls.predict / demo
    return tf(rgb).unsqueeze(0), rgb.resize((size, size), Image.BICUBIC)


def load_run(run_dir: Path):
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    spec = cfg["model_spec"]
    model = build_offline_model(spec["arch"], spec.get("train_blocks"), int(cfg["preprocess"]["image_size"]))
    ckpt = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    classes = tuple(ckpt.get("classes", CLASSES))
    del ckpt
    return cfg, model.eval(), classes


@torch.no_grad()
def predict(model, x) -> tuple[list[float], list[float]]:
    logits = model(x)[0].float()
    return logits.tolist(), torch.softmax(logits, dim=0).tolist()


# --------------------------------------------------------------------------- selection
# Web images may be used only under licenses that do not force share-alike/non-commercial terms on the video.
ALLOWED_WEB_LICENSES = {"CC0", "CC BY 2.0", "CC BY 3.0", "CC BY 4.0"}


def load_sources() -> dict[str, dict]:
    path = IMAGES_DIR / "sources.json"
    return json.loads(path.read_text(encoding="utf-8")).get("images", {}) if path.is_file() else {}


def attribution(name: str) -> dict | None:
    """Credit metadata for third-party images (None for own photos)."""
    src = load_sources().get(name)
    if not src:
        return None
    return {k: src.get(k) for k in ("source", "title", "author", "license", "license_url", "source_page")}


def candidate(name: str, sources: dict[str, dict]) -> bool:
    if name.startswith("IMG_"):
        return True
    lic = (sources.get(name) or {}).get("license")
    return lic in ALLOWED_WEB_LICENSES


def auto_select(run_dirs: list[Path], device: str) -> dict[str, str]:
    """Per class, the image most runs classify correctly (then highest mean probability).

    Candidates: own photos (IMG_*) and web images under ALLOWED_WEB_LICENSES; ties prefer own photos.
    """
    labels, sources = load_labels(), load_sources()
    names = [n for n, lab in sorted(labels.items())
             if lab in CLASSES and (IMAGES_DIR / n).is_file() and candidate(n, sources)]
    scores: dict[str, list[float]] = {n: [] for n in names}
    for run_dir in run_dirs:
        cfg, model, classes = load_run(run_dir)
        model.to(device)
        for n in names:
            x, _ = prepare(IMAGES_DIR / n, cfg)
            _, probs = predict(model, x.to(device))
            scores[n].append(probs[classes.index(labels[n])])
        del model
    best: dict[str, tuple] = {}
    for n, ps in scores.items():
        key = (sum(p >= 0.5 for p in ps), n.startswith("IMG_"), float(np.mean(ps)))
        if labels[n] not in best or key > best[labels[n]][0]:
            best[labels[n]] = (key, n)
    for c, ((hits, own, mean), n) in best.items():
        print(f"auto-selected {c}: {n} ({'own photo' if own else 'web'}, correct {hits}/{len(run_dirs)} runs, "
              f"mean p={mean:.3f})")
    return {c: best[c][1] for c in CLASSES}


# --------------------------------------------------------------------------- main
def extract(run_dir: Path, samples: dict[str, str], labels: dict[str, str], device: str) -> dict:
    cfg, model, classes = load_run(run_dir)
    model.to(device)
    key = cfg["experiment_key"]
    arch = cfg["model_spec"]["arch"]
    specs = STAGE_SPECS[arch](model)
    result = {"experiment_key": key, "run_id": run_dir.name, "classes": list(classes),
              "image_size": int(cfg["preprocess"]["image_size"]), "samples": {}}
    for sample, name in samples.items():
        x, shown = prepare(IMAGES_DIR / name, cfg)
        captured: dict[str, torch.Tensor] = {}
        handles = []
        for sid, _, path, _ in specs:
            def hook(_m, _i, out, sid=sid):
                t = first_tensor(out)
                if t is not None:
                    captured[sid] = t[0]
            handles.append(get_module(model, path).register_forward_hook(hook))
        logits, probs = predict(model, x.to(device))
        for h in handles:
            h.remove()
        out_dir = OUT_DIR / key / sample
        out_dir.mkdir(parents=True, exist_ok=True)
        shown.save(out_dir / "input.png")
        stages = {}
        for sid, label, _, layout in specs:
            if sid not in captured:
                continue
            grid, how = to_grid(captured[sid], layout)
            save_heatmap(grid, out_dir / f"{sid}.png", clip=5.0 if how.startswith("token") else 1.0)
            stages[sid] = {"label": label, "grid": list(grid.shape), "reduction": how,
                           "shape": list(captured[sid].shape)}
        pred = classes[int(np.argmax(probs))]
        result["samples"][sample] = {
            "image": name, "label": labels.get(name), "attribution": attribution(name), "logits": logits,
            "probs": dict(zip(classes, probs)), "pred": pred, "correct": pred == labels.get(name),
            "stages": stages,
        }
        print(f"  {key:<26} {sample:<8} {name:<28} p(pothole)={probs[classes.index('pothole')]:.3f} pred={pred}")
    (OUT_DIR / key / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--only", nargs="*", help="experiment_key / run_id prefixes")
    ap.add_argument("--pothole", help="file name under images/ (label must be pothole)")
    ap.add_argument("--normal", help="file name under images/ (label must be normal)")
    ap.add_argument("--auto", action="store_true",
                    help="re-pick the IMG_* pair most runs classify correctly (mean prob over all runs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    run_dirs = sorted(p for p in args.runs_dir.iterdir() if (p / "best.pth").is_file() and (p / "config.json").is_file())
    labels = load_labels()
    samples_file = OUT_DIR / "samples.json"
    saved = json.loads(samples_file.read_text(encoding="utf-8")) if samples_file.is_file() else {}
    samples = {c: saved.get(c) or DEFAULT_SAMPLES[c] for c in CLASSES}
    if args.auto or not all(samples.values()):
        samples = auto_select(run_dirs, args.device)
    if args.pothole:
        samples["pothole"] = args.pothole
    if args.normal:
        samples["normal"] = args.normal
    for cls, name in samples.items():
        if not (IMAGES_DIR / name).is_file():
            raise SystemExit(f"images/{name} not found")
        if labels.get(name) != cls:
            raise SystemExit(f"images/{name} is labeled {labels.get(name)!r}, expected {cls!r}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples_file.write_text(json.dumps(samples, indent=2), encoding="utf-8")

    if args.only:
        run_dirs = [p for p in run_dirs if any(p.name.startswith(o) for o in args.only)]
    for run_dir in run_dirs:
        extract(run_dir, samples, labels, args.device)
    print(f"Wrote activations for {len(run_dirs)} runs to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
