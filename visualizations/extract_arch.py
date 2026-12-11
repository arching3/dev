"""Extract the real classifier structure of every run into JSON for the Manim scenes.

Runs in the *training* environment (torch, torchvision, transformers, timm, ultralytics).
For each ``runs/<run_id>/`` it:

1. reads ``config.json`` / ``metrics.json`` and the ``best.pth`` metadata,
2. rebuilds the model offline (``pretrained=False``) with the same ``model_spec`` and
   ``image_size``, then loads ``best.pth`` weights with ``strict=True``,
3. runs one dummy forward pass with forward hooks on the key stages and records the
   real output shapes, parameter counts and trainable ranges,
4. cross-checks trainable/total parameter counts against ``metrics.json``.

Output: ``visualizations/arch/<experiment_key>.json`` + ``visualizations/arch/index.json``.
The Manim scenes only read these JSON files (no torch needed in the render env).

Examples:
    .venv/Scripts/python.exe visualizations/extract_arch.py
    .venv/Scripts/python.exe visualizations/extract_arch.py --only vit_b16_full swin_base_full
    .venv/Scripts/python.exe visualizations/extract_arch.py --no-weights   # shapes only, skip best.pth
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from roadcls.model import (  # noqa: E402
    CommonHead,
    ViTClassifier,
    apply_train_blocks,
    build_model_from_spec,
    count_parameters,
)

OUT_DIR = ROOT / "visualizations" / "arch"
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- model building
def build_offline_model(arch: str, train_blocks: int | None, image_size: int) -> nn.Module:
    """Rebuild the training-time module tree without downloading pretrained weights."""
    if arch == "vit_b16":
        # Training used the pretrained google/vit-base-patch16-224 config (image_size=224,
        # 197 stored position embeddings) and interpolated at runtime for 384 input.
        from transformers import ViTConfig, ViTForImageClassification

        cfg = ViTConfig(image_size=224, patch_size=16, num_labels=2)
        hf = ViTForImageClassification(cfg)
        hf.classifier = CommonHead(cfg.hidden_size, 2, 0.1)
        apply_train_blocks(hf, train_blocks)
        return ViTClassifier(hf, image_size=image_size)
    return build_model_from_spec(
        {"arch": arch, "train_blocks": train_blocks, "image_size": image_size}, pretrained=False
    )


def get_module(root: nn.Module, path: str) -> nn.Module:
    mod = root
    for part in path.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def first_tensor(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        obj = obj.get("out", next(iter(obj.values()), None))
        return first_tensor(obj)
    if hasattr(obj, "last_hidden_state"):
        return obj.last_hidden_state
    if isinstance(obj, (tuple, list)) and obj:
        return first_tensor(obj[0])
    return None


def param_counts(mod: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in mod.parameters())
    trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------- stage specs
# Each spec item: (stage_id, label, module_path, layout)
# layout: "nchw" (B,C,H,W) | "nhwc" (B,H,W,C) | "tokens" (B,N,D) | "vec" (B,D)
StageSpec = tuple[str, str, str, str]


def _vgg_stages(model: nn.Module) -> list[StageSpec]:
    feats = model.backbone
    stages: list[StageSpec] = []
    block = 1
    for idx, layer in enumerate(feats):
        if isinstance(layer, nn.MaxPool2d):
            stages.append((f"block{block}", f"Conv Block {block}", f"backbone.{idx}", "nchw"))
            block += 1
    return stages + [("pool", "Global Avg Pool", "pool", "vec")]


def _resnet_stages(_: nn.Module) -> list[StageSpec]:
    return [
        ("stem_conv", "Conv 7x7 s2", "backbone.relu", "nchw"),
        ("stem_pool", "MaxPool 3x3 s2", "backbone.maxpool", "nchw"),
        ("layer1", "Stage 1", "backbone.layer1", "nchw"),
        ("layer2", "Stage 2", "backbone.layer2", "nchw"),
        ("layer3", "Stage 3", "backbone.layer3", "nchw"),
        ("layer4", "Stage 4", "backbone.layer4", "nchw"),
        ("pool", "Global Avg Pool", "backbone.avgpool", "nchw"),
    ]


def _mixer_stages(_: nn.Module) -> list[StageSpec]:
    return [
        ("patch", "Patch Embedding", "backbone.stem", "tokens"),
        ("block0", "Mixer Block 1", "backbone.blocks.0", "tokens"),
        ("blocks", "Mixer Block x12", "backbone.blocks", "tokens"),
        ("norm", "LayerNorm", "backbone.norm", "tokens"),
        ("pool", "Global Avg Pool", "backbone", "vec"),
    ]


def _vit_stages(model: nn.Module) -> list[StageSpec]:
    layers_path = "model.vit.layers" if hasattr(model.model.vit, "layers") else "model.vit.encoder.layer"
    return [
        ("patch", "Patch Embedding", "model.vit.embeddings.patch_embeddings", "tokens"),
        ("embed", "+CLS +Pos Embedding", "model.vit.embeddings", "tokens"),
        ("block0", "Encoder Block 1", f"{layers_path}.0", "tokens"),
        ("block_last", "Encoder Block 12", f"{layers_path}.11", "tokens"),
        ("norm", "LayerNorm", "model.vit.layernorm", "tokens"),
    ]


def _swin_stages(_: nn.Module) -> list[StageSpec]:
    return [
        ("patch", "Patch Partition 4x4", "backbone.patch_embed", "nhwc"),
        ("stage1", "Stage 1", "backbone.layers.0", "nhwc"),
        ("stage2", "Stage 2", "backbone.layers.1", "nhwc"),
        ("stage3", "Stage 3", "backbone.layers.2", "nhwc"),
        ("stage4", "Stage 4", "backbone.layers.3", "nhwc"),
        ("norm", "LayerNorm", "backbone.norm", "nhwc"),
        ("pool", "Global Avg Pool", "backbone", "vec"),
    ]


def _dinov2_stages(_: nn.Module) -> list[StageSpec]:
    return [
        ("patch", "Patch Embedding 14x14", "backbone.patch_embed", "nhwc"),
        ("embed", "+CLS +Pos Embedding", "backbone.pos_drop", "tokens"),
        ("block0", "Block 1", "backbone.blocks.0", "tokens"),
        ("blocks", "Block x12", "backbone.blocks", "tokens"),
        ("norm", "LayerNorm", "backbone.norm", "tokens"),
        ("pool", "CLS token", "backbone", "vec"),
    ]


def _unet_stages(_: nn.Module) -> list[StageSpec]:
    return [
        ("s0", "Stem (s0)", "backbone.relu", "nchw"),
        ("s1", "Enc 1 (s1)", "backbone.layer1", "nchw"),
        ("s2", "Enc 2 (s2)", "backbone.layer2", "nchw"),
        ("s3", "Enc 3 (s3)", "backbone.layer3", "nchw"),
        ("s4", "Enc 4 (s4)", "backbone.layer4", "nchw"),
        ("d4", "Dec 4", "backbone.dec4", "nchw"),
        ("d3", "Dec 3", "backbone.dec3", "nchw"),
        ("d2", "Dec 2", "backbone.dec2", "nchw"),
        ("d1", "Dec 1", "backbone.dec1", "nchw"),
        ("pool", "Global Avg Pool", "pool", "vec"),
    ]


def _deeplab_stages(model: nn.Module) -> list[StageSpec]:
    stages: list[StageSpec] = [
        ("enc_stem", "Stem", "backbone.encoder.maxpool", "nchw"),
        ("enc_layer1", "Stage 1", "backbone.encoder.layer1", "nchw"),
        ("enc_layer2", "Stage 2", "backbone.encoder.layer2", "nchw"),
        ("enc_layer3", "Stage 3 (dilated)", "backbone.encoder.layer3", "nchw"),
        ("enc_layer4", "Stage 4 (dilated)", "backbone.encoder.layer4", "nchw"),
    ]
    aspp = model.backbone.decoder[0]
    for i, _ in enumerate(aspp.convs):
        stages.append((f"aspp_b{i}", f"ASPP branch {i}", f"backbone.decoder.0.convs.{i}", "nchw"))
    stages += [
        ("aspp_project", "ASPP Concat+1x1", "backbone.decoder.0", "nchw"),
        ("refine", "Conv3x3-BN-ReLU", "backbone.decoder", "nchw"),
        ("pool", "Global Avg Pool", "pool", "vec"),
    ]
    return stages


def _yolo_stages(model: nn.Module) -> list[StageSpec]:
    return [
        (f"L{i}", f"{i}:{type(layer).__name__}", f"backbone.layers.{i}", "nchw")
        for i, layer in enumerate(model.backbone.layers)
    ]


STAGE_SPECS: dict[str, Callable[[nn.Module], list[StageSpec]]] = {
    "vgg16_bn": _vgg_stages,
    "resnet50": _resnet_stages,
    "mixer_b16": _mixer_stages,
    "vit_b16": _vit_stages,
    "swin_base": _swin_stages,
    "dinov2_vitb14": _dinov2_stages,
    "unet_resnet50": _unet_stages,
    "deeplabv3_resnet50": _deeplab_stages,
    "yolo11m_seg": _yolo_stages,
}


# --------------------------------------------------------------------------- arch details
def _conv_desc(conv: nn.Conv2d) -> dict[str, Any]:
    return {
        "in": conv.in_channels, "out": conv.out_channels,
        "k": list(conv.kernel_size), "s": list(conv.stride), "dilation": list(conv.dilation),
    }


def _vgg_details(model: nn.Module) -> dict[str, Any]:
    blocks, cur = [], []
    for layer in model.backbone:
        if isinstance(layer, nn.Conv2d):
            cur.append(layer.out_channels)
        elif isinstance(layer, nn.MaxPool2d):
            blocks.append({"convs": len(cur), "channels": cur[-1]})
            cur = []
    return {"blocks": blocks, "conv_layers": sum(b["convs"] for b in blocks), "kernel": 3}


def _resnet_layers(net: nn.Module) -> list[dict[str, Any]]:
    out = []
    for name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(net, name)
        b0 = layer[0]
        out.append({
            "name": name, "blocks": len(layer),
            "bottleneck": [b0.conv1.out_channels, b0.conv2.out_channels, b0.conv3.out_channels],
            "first_stride": list(b0.conv2.stride),
            "dilation": list(layer[-1].conv2.dilation),
            "projection_shortcut": b0.downsample is not None,
        })
    return out


def _resnet_details(model: nn.Module) -> dict[str, Any]:
    net = model.backbone
    return {"stem": _conv_desc(net.conv1), "layers": _resnet_layers(net)}


def _mixer_details(model: nn.Module) -> dict[str, Any]:
    net = model.backbone
    blk = net.blocks[0]
    return {
        "patch_size": list(net.stem.patch_size), "num_blocks": len(net.blocks),
        "token_mlp": [blk.mlp_tokens.fc1.in_features, blk.mlp_tokens.fc1.out_features],
        "channel_mlp": [blk.mlp_channels.fc1.in_features, blk.mlp_channels.fc1.out_features],
        "global_pool": net.global_pool,
    }


def _vit_details(model: nn.Module) -> dict[str, Any]:
    cfg = model.model.config
    pos = model.model.vit.embeddings.position_embeddings
    return {
        "patch_size": cfg.patch_size, "hidden": cfg.hidden_size, "heads": cfg.num_attention_heads,
        "mlp": cfg.intermediate_size, "num_blocks": cfg.num_hidden_layers,
        "pos_embed_stored_tokens": int(pos.shape[1]), "config_image_size": cfg.image_size,
        "pos_interpolation": model.image_size != cfg.image_size, "pool": "CLS token",
    }


def _swin_details(model: nn.Module) -> dict[str, Any]:
    net = model.backbone
    stages = []
    for st in net.layers:
        b0, b1 = st.blocks[0], st.blocks[1] if len(st.blocks) > 1 else st.blocks[0]
        stages.append({
            "depth": len(st.blocks), "dim": getattr(st, "out_dim", b0.dim),
            "heads": b0.attn.num_heads, "window": list(b0.window_size),
            "shift": list(b1.shift_size), "patch_merging": not isinstance(st.downsample, nn.Identity),
        })
    return {"patch_size": list(net.patch_embed.patch_size), "stages": stages, "global_pool": net.global_pool}


def _dinov2_details(model: nn.Module) -> dict[str, Any]:
    net = model.backbone
    blk = net.blocks[0]
    return {
        "patch_size": list(net.patch_embed.patch_size), "hidden": net.embed_dim,
        "heads": blk.attn.num_heads, "mlp": blk.mlp.fc1.out_features, "num_blocks": len(net.blocks),
        "pos_embed_stored_tokens": int(net.pos_embed.shape[1]), "num_prefix_tokens": net.num_prefix_tokens,
        "layer_scale": not isinstance(blk.ls1, nn.Identity), "global_pool": net.global_pool,
        "pretrain": "LVD-142M self-supervised (DINO + iBOT self-distillation)",
    }


def _unet_details(model: nn.Module) -> dict[str, Any]:
    net = model.backbone
    dec = {}
    for name in ("dec4", "dec3", "dec2", "dec1"):
        c0 = getattr(net, name).conv[0]
        dec[name] = {"in": c0.in_channels, "out": getattr(net, name).conv[3].out_channels}
    return {
        "encoder": "ResNet-50", "encoder_layers": _resnet_layers(net), "decoder": dec,
        "skips": {"dec4": "s3", "dec3": "s2", "dec2": "s1", "dec1": "s0"},
        "upsample": "bilinear", "removed": "segmentation 1x1 head",
    }


def _deeplab_details(model: nn.Module) -> dict[str, Any]:
    enc = model.backbone.encoder
    aspp = model.backbone.decoder[0]
    branches = []
    for br in aspp.convs:
        convs = [m for m in br.modules() if isinstance(m, nn.Conv2d)]
        pooled = any(isinstance(m, nn.AdaptiveAvgPool2d) for m in br.modules())
        c = convs[0]
        branches.append({
            "type": "image_pool" if pooled else ("1x1" if c.kernel_size == (1, 1) else "atrous3x3"),
            "rate": c.dilation[0], "out": c.out_channels,
        })
    proj = [m for m in aspp.project.modules() if isinstance(m, nn.Conv2d)][0]
    return {
        "encoder_layers": [{"name": n, "dilation": list(getattr(enc, n)[-1].conv2.dilation)}
                           for n in ("layer1", "layer2", "layer3", "layer4")],
        "aspp_branches": branches, "aspp_project": [proj.in_channels, proj.out_channels],
        "removed": "segmentation 1x1 Conv2d(256, 21)", "pretrain": "COCO (VOC labels) segmentation",
    }


def _yolo_details(model: nn.Module) -> dict[str, Any]:
    net = model.backbone
    try:
        from ultralytics.nn.tasks import yaml_model_load

        yml = yaml_model_load("yolo11m-seg.yaml")
        n_backbone = len(yml["backbone"])
    except Exception:  # pragma: no cover - fallback to standard YOLO11 layout
        n_backbone = 11
    layers = [{"idx": i, "type": type(l).__name__, "from": getattr(l, "f", -1)} for i, l in enumerate(net.layers)]
    return {
        "n_backbone_layers": n_backbone, "layers": layers, "neck_indices": list(net.neck_indices),
        "neck_names": ["P3", "P4", "P5"][: len(net.neck_indices)], "concat_dim": net.out_channels,
        "removed": "Segment head (detect + mask protos)", "pretrain": "COCO segmentation",
    }


DETAILS: dict[str, Callable[[nn.Module], dict[str, Any]]] = {
    "vgg16_bn": _vgg_details, "resnet50": _resnet_details, "mixer_b16": _mixer_details,
    "vit_b16": _vit_details, "swin_base": _swin_details, "dinov2_vitb14": _dinov2_details,
    "unet_resnet50": _unet_details, "deeplabv3_resnet50": _deeplab_details, "yolo11m_seg": _yolo_details,
}


def head_and_groups(model: nn.Module, arch: str) -> tuple[nn.Module, dict[str, nn.Module]]:
    """Return the CommonHead module and coarse parameter groups for trainable-range display."""
    if arch == "vit_b16":
        vit = model.model.vit
        layers = vit.layers if hasattr(vit, "layers") else vit.encoder.layer
        groups = {"embeddings": vit.embeddings, "layernorm": vit.layernorm}
        groups.update({f"block{i + 1}": l for i, l in enumerate(layers)})
        return model.model.classifier, groups
    return model.head, {"backbone": model.backbone}


# --------------------------------------------------------------------------- extraction
def load_results_csv() -> dict[str, dict[str, str]]:
    path = ROOT / "docs" / "research" / "results.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["run_id"]: row for row in csv.DictReader(fh)}


def extract_run(run_dir: Path, *, load_weights: bool, results: dict[str, dict[str, str]]) -> dict[str, Any]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    spec = cfg["model_spec"]
    arch, train_blocks = spec["arch"], spec.get("train_blocks")
    image_size = int(cfg["preprocess"]["image_size"])

    model = build_offline_model(arch, train_blocks, image_size)
    ckpt_info: dict[str, Any] = {"loaded": False}
    best = run_dir / "best.pth"
    if load_weights and best.is_file():
        ckpt = torch.load(best, map_location="cpu", weights_only=False)
        if ckpt.get("model_spec", spec).get("arch") != arch:
            raise ValueError(f"{run_dir.name}: best.pth arch {ckpt['model_spec']} != config {spec}")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ckpt_info = {
            "loaded": True, "strict": True, "epoch": ckpt.get("epoch"), "val_f1": ckpt.get("val_f1"),
            "classes": list(ckpt.get("classes", ())), "preprocess": ckpt.get("preprocess"),
        }
        del ckpt
    model.eval()

    stages_spec = STAGE_SPECS[arch](model)
    captured: dict[str, list[int]] = {}
    handles = []
    for sid, _, path, _ in stages_spec:
        mod = get_module(model, path)

        def hook(_m, _i, out, sid=sid):
            t = first_tensor(out)
            if t is not None:
                captured[sid] = list(t.shape[1:])

        handles.append(mod.register_forward_hook(hook))
    head, groups = head_and_groups(model, arch)
    head_shapes: dict[str, list[int]] = {}
    handles.append(head.register_forward_hook(lambda _m, i, o: head_shapes.update(
        {"in": list(i[0].shape[1:]), "out": list(o.shape[1:])})))

    with torch.no_grad():
        logits = model(torch.zeros(1, 3, image_size, image_size))
    for h in handles:
        h.remove()

    stages = []
    for sid, label, path, layout in stages_spec:
        mod = get_module(model, path)
        total, trainable = param_counts(mod)
        stages.append({
            "id": sid, "label": label, "path": path, "type": type(mod).__name__, "layout": layout,
            "shape": captured.get(sid), "params": total, "trainable_params": trainable,
        })

    trainable, total = count_parameters(model)
    head_total, head_trainable = param_counts(head)
    group_info = {}
    for name, mod in groups.items():
        g_total, g_train = param_counts(mod)
        group_info[name] = {"params": g_total, "trainable_params": g_train,
                            "trainable": "full" if g_train == g_total else ("none" if g_train == 0 else "partial")}

    run_id = metrics.get("run_id", run_dir.name)
    row = results.get(run_id, {})
    test = metrics.get("test", {})

    def f(x: Any) -> float | None:
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_key": cfg["experiment_key"], "run_id": run_id, "arch": arch,
        "train_blocks": train_blocks, "image_size": image_size,
        "preprocess": cfg["preprocess"],
        "bbox_crop_prob": cfg["config"].get("bbox_crop_prob", 0.0),
        "bbox_crop_scale": cfg["config"].get("bbox_crop_scale"),
        "train_counts": cfg.get("train_counts"),
        "checkpoint": ckpt_info,
        "params": {
            "total": total, "trainable": trainable,
            "metrics_total": metrics.get("total_params"), "metrics_trainable": metrics.get("trainable_params"),
            "match_metrics": (metrics.get("total_params") in (None, total))
            and (metrics.get("trainable_params") in (None, trainable)),
        },
        "head": {"type": "CommonHead", "layers": ["LayerNorm", "Dropout(0.1)", "Linear"],
                 "in": head_shapes.get("in"), "out": head_shapes.get("out"),
                 "params": head_total, "trainable_params": head_trainable},
        "logits_shape": list(logits.shape[1:]),
        "groups": group_info,
        "stages": stages,
        "details": DETAILS[arch](model),
        "metrics": {
            "test_f1": f(test.get("overall", {}).get("f1", row.get("test_f1"))),
            "test_f1_ci": [f(test.get("bootstrap_f1_ci", {}).get("ci_low")),
                           f(test.get("bootstrap_f1_ci", {}).get("ci_high"))],
            "infer_ms_per_img": f(metrics.get("infer_ms_per_img")),
            "best_epoch": metrics.get("best_epoch"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--only", nargs="*", help="experiment_key or run_id prefixes to extract")
    ap.add_argument("--no-weights", action="store_true", help="skip loading best.pth (shapes only)")
    args = ap.parse_args(argv)

    run_dirs = sorted(p for p in args.runs_dir.iterdir() if (p / "config.json").is_file())
    if args.only:
        run_dirs = [p for p in run_dirs if any(p.name.startswith(o) for o in args.only)]
    if not run_dirs:
        print(f"No runs with config.json under {args.runs_dir}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results_csv()
    index_path = args.out_dir / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {"runs": {}}
    failures = 0
    for run_dir in run_dirs:
        t0 = time.time()
        try:
            data = extract_run(run_dir, load_weights=not args.no_weights, results=results)
        except Exception as exc:  # keep going so one broken run does not block the rest
            failures += 1
            print(f"[FAIL] {run_dir.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        key = data["experiment_key"]
        (args.out_dir / f"{key}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        index["runs"][key] = {"run_id": data["run_id"], "arch": data["arch"], "image_size": data["image_size"],
                              "train_blocks": data["train_blocks"], "test_f1": data["metrics"]["test_f1"]}
        p = data["params"]
        flag = "OK " if p["match_metrics"] else "MISMATCH"
        missing = [s["id"] for s in data["stages"] if s["shape"] is None]
        print(f"[{flag}] {key:<26} weights={data['checkpoint']['loaded']!s:<5} "
              f"params {p['trainable']:,}/{p['total']:,} logits={data['logits_shape']} "
              f"{'missing=' + str(missing) + ' ' if missing else ''}({time.time() - t0:.1f}s)")
        if not p["match_metrics"] or missing:
            failures += 1
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(index['runs'])} entries to {args.out_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
