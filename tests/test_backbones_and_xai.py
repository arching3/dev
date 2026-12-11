"""Offline (pretrained=False) tests for the 6 comparison backbones, EXPERIMENTS[1..10], and unified XAI helpers.

Backbones requiring ``timm`` (mixer_b16, swin_base, dinov2_vitb14) are skipped when it is not installed.
No network access or pretrained weights are used anywhere in this module.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
pytest.importorskip("torchvision")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls.data import ManifestRecord, write_manifest
from roadcls.experiments import EXPERIMENTS, make_smoke_experiment, preprocess_spec
from roadcls.model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    VIT_MEAN,
    VIT_STD,
    YOLO_MEAN,
    YOLO_STD,
    CommonHead,
    build_model_from_spec,
    count_parameters,
    get_backbone_norm_stats,
)

# (arch, image_size used for offline tests, optional_pkg)
BACKBONES = [
    ("vit_tiny_smoke", 64, None),
    ("vgg16_bn", 64, None),
    ("resnet50", 64, None),
    ("unet_resnet50", 64, None),
    ("deeplabv3_resnet50", 64, None),
    ("mixer_b16", 224, "timm"),
    ("swin_base", 224, "timm"),
    ("dinov2_vitb14", 224, "timm"),
    ("yolo11m_seg", 224, "ultralytics"),
]
BACKBONE_IDS = [b[0] for b in BACKBONES]

VIT_NORM_ARCHS = ("vit_b16", "vit_tiny_smoke", "mixer_b16")
IMAGENET_NORM_ARCHS = ("vgg16_bn", "resnet50", "swin_base", "dinov2_vitb14", "unet_resnet50", "deeplabv3_resnet50")
YOLO_NORM_ARCHS = ("yolo11m_seg",)


def _build(arch: str, size: int, optional_pkg: str | None, **extra) -> nn.Module:
    if optional_pkg:
        pytest.importorskip(optional_pkg)
    spec = {"arch": arch, "image_size": size, "num_classes": 2, "head": "common_head", **extra}
    model = build_model_from_spec(spec, pretrained=False)
    return model.eval()


def _batch(size: int, n: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 3, size, size, generator=g)


# ---------------------------------------------------------------------------
# CommonHead
# ---------------------------------------------------------------------------


def test_common_head_structure_and_shape():
    head = CommonHead(48, 2)
    layers = list(head.children())
    assert isinstance(layers[0], nn.LayerNorm) and layers[0].normalized_shape == (48,)
    assert isinstance(layers[1], nn.Dropout) and layers[1].p == pytest.approx(0.1)
    assert isinstance(layers[2], nn.Linear) and (layers[2].in_features, layers[2].out_features) == (48, 2)
    assert len(layers) == 3
    assert tuple(head(torch.randn(5, 48)).shape) == (5, 2)


def test_common_head_dropout_active_only_in_train_mode():
    head = CommonHead(16, 2, dropout=0.5)
    x = torch.randn(8, 16)
    head.eval()
    assert torch.equal(head(x), head(x))
    head.train()
    torch.manual_seed(1)
    a = head(x)
    torch.manual_seed(2)
    b = head(x)
    assert not torch.equal(a, b)


# ---------------------------------------------------------------------------
# build_model_from_spec / forward_features / count_parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch,size,needs_timm", BACKBONES, ids=BACKBONE_IDS)
def test_backbone_logits_and_features_shapes(arch, size, needs_timm):
    model = _build(arch, size, needs_timm)
    x = _batch(size)
    with torch.no_grad():
        logits = model(x)
        feats = model.forward_features(x)
    assert tuple(logits.shape) == (2, 2)
    assert feats.ndim == 2 and feats.shape[0] == 2
    assert feats.shape[1] == model.feature_dim
    assert torch.isfinite(logits).all() and torch.isfinite(feats).all()


@pytest.mark.parametrize("arch,size,needs_timm", BACKBONES, ids=BACKBONE_IDS)
def test_backbone_head_sits_on_top_of_features(arch, size, needs_timm):
    model = _build(arch, size, needs_timm)
    x = _batch(size, n=1)
    head = model.head if hasattr(model, "head") else model.model.classifier
    if arch == "vit_tiny_smoke":
        assert isinstance(head, nn.Linear)  # offline smoke model keeps the plain HF classifier
    else:
        assert isinstance(head, CommonHead)
        assert head[2].in_features == model.feature_dim
    with torch.no_grad():
        assert torch.allclose(model(x), head(model.forward_features(x)), atol=1e-5)


def test_vit_b16_offline_uses_common_head():
    model = build_model_from_spec({"arch": "vit_b16", "image_size": 32, "head": "common_head"}, pretrained=False).eval()
    assert isinstance(model.model.classifier, CommonHead)
    assert model.feature_dim == 768
    with torch.no_grad():
        x = _batch(32, n=1)
        assert tuple(model(x).shape) == (1, 2)
        assert tuple(model.forward_features(x).shape) == (1, 768)


@pytest.mark.parametrize("arch,size,needs_timm", BACKBONES, ids=BACKBONE_IDS)
def test_count_parameters_full_finetune(arch, size, needs_timm):
    model = _build(arch, size, needs_timm)
    trainable, total = count_parameters(model)
    assert 0 < trainable <= total
    if arch != "vit_tiny_smoke":
        assert trainable == total  # train_blocks=None -> everything trainable


@pytest.mark.parametrize("arch,size,needs_timm", [b for b in BACKBONES if b[0] in ("vit_tiny_smoke", "vgg16_bn", "resnet50", "unet_resnet50", "deeplabv3_resnet50")], ids=["vit_tiny_smoke", "vgg16_bn", "resnet50", "unet_resnet50", "deeplabv3_resnet50"])
def test_count_parameters_head_only_when_frozen(arch, size, needs_timm):
    model = _build(arch, size, needs_timm, train_blocks=0)
    head = model.head if hasattr(model, "head") else model.model.classifier
    trainable, total = count_parameters(model)
    head_params = sum(p.numel() for p in head.parameters())
    assert trainable == head_params
    assert trainable < total


@pytest.mark.parametrize("arch", ["unet_resnet50", "deeplabv3_resnet50"])
def test_segmentation_backbones_train_mode_batch_size_one_guard(arch):
    """Ensure tail batch size 1 (e.g., 44065 % 32 == 1) does not crash BatchNorm in train mode."""
    model = _build(arch, 64, None).train()
    x = _batch(64, n=1)
    logits = model(x)
    assert tuple(logits.shape) == (1, 2)
    assert torch.isfinite(logits).all()
    logits.sum().backward()


def test_unknown_architecture_rejected():
    with pytest.raises(ValueError):
        build_model_from_spec({"arch": "does_not_exist"}, pretrained=False)


# ---------------------------------------------------------------------------
# EXPERIMENTS registry
# ---------------------------------------------------------------------------


def test_registry_has_all_seventeen_experiments():
    assert sorted(EXPERIMENTS) == list(range(1, 18))
    for number, exp in EXPERIMENTS.items():
        assert exp.number == number
    keys = [EXPERIMENTS[n].key for n in range(1, 18)]
    assert len(set(keys)) == 17
    assert keys == [
        "vit_b16_linear_probe", "vit_b16_last4", "vit_b16_full", "vgg16_bn_full", "resnet50_full",
        "mixer_b16_full", "swin_base_full", "dinov2_vitb14_full", "vit_b16_384", "vit_b16_full_bbox_crop",
        "unet_resnet50_full", "deeplabv3_resnet50_full", "yolo11m_seg_full",
        "swin_base_ood_aug", "swin_base_ood_full", "vit_b16_384_ood_full", "yolo11m_seg_ood_full",
    ]


def test_registry_backbones_and_heads():
    archs = {n: EXPERIMENTS[n].model_spec["arch"] for n in EXPERIMENTS}
    assert archs == {
        1: "vit_b16", 2: "vit_b16", 3: "vit_b16", 4: "vgg16_bn", 5: "resnet50",
        6: "mixer_b16", 7: "swin_base", 8: "dinov2_vitb14", 9: "vit_b16", 10: "vit_b16",
        11: "unet_resnet50", 12: "deeplabv3_resnet50", 13: "yolo11m_seg",
        14: "swin_base", 15: "swin_base", 16: "vit_b16", 17: "yolo11m_seg",
    }
    assert EXPERIMENTS[1].model_spec["train_blocks"] == 0
    assert EXPERIMENTS[2].model_spec["train_blocks"] == 4
    assert all(EXPERIMENTS[n].model_spec.get("head", "common_head") == "common_head" for n in EXPERIMENTS)


def test_registry_learning_rates_and_epochs():
    for n in range(2, 18):
        assert EXPERIMENTS[n].config().lr == pytest.approx(3e-5), n
    assert EXPERIMENTS[1].config().lr == pytest.approx(1e-3)
    for n in range(1, 18):
        assert EXPERIMENTS[n].config().epochs == 15, n


def test_registry_exp9_384_with_grad_accumulation():
    cfg = EXPERIMENTS[9].config()
    assert cfg.image_size == 384
    assert cfg.grad_accum_steps == 2
    assert cfg.batch_size * cfg.grad_accum_steps == 32  # effective batch stays 32
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13):
        assert EXPERIMENTS[n].config().grad_accum_steps == 1, n
        assert EXPERIMENTS[n].config().image_size == 224, n


def test_registry_exp10_bbox_crop_probability():
    assert EXPERIMENTS[10].config().bbox_crop_prob == pytest.approx(0.5)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13):
        assert EXPERIMENTS[n].config().bbox_crop_prob == pytest.approx(0.0), n


@pytest.mark.parametrize("number", range(1, 14))
def test_registry_preprocess_spec_matches_backbone_norm(number):
    exp = EXPERIMENTS[number]
    cfg = exp.config()
    spec = exp.get_preprocess_spec(cfg)
    arch = exp.model_spec["arch"]
    if arch in VIT_NORM_ARCHS:
        assert tuple(spec["mean"]) == VIT_MEAN and tuple(spec["std"]) == VIT_STD
    elif arch in YOLO_NORM_ARCHS:
        assert tuple(spec["mean"]) == YOLO_MEAN and tuple(spec["std"]) == YOLO_STD
    else:
        assert tuple(spec["mean"]) == IMAGENET_MEAN and tuple(spec["std"]) == IMAGENET_STD
    assert spec["image_size"] == cfg.image_size


def test_backbone_norm_stats_table():
    for arch in VIT_NORM_ARCHS:
        assert get_backbone_norm_stats(arch) == (VIT_MEAN, VIT_STD)
    for arch in IMAGENET_NORM_ARCHS:
        assert get_backbone_norm_stats(arch) == (IMAGENET_MEAN, IMAGENET_STD)
    for arch in YOLO_NORM_ARCHS:
        assert get_backbone_norm_stats(arch) == (YOLO_MEAN, YOLO_STD)
    with pytest.raises(ValueError):
        get_backbone_norm_stats("unknown")
    assert preprocess_spec(224, arch="resnet50")["mean"] == list(IMAGENET_MEAN)
    assert preprocess_spec(224, arch="yolo11m_seg")["mean"] == list(YOLO_MEAN)


def test_smoke_experiment_builds_offline_and_runs():
    exp = make_smoke_experiment()
    cfg = exp.config()
    model = exp.build_model(cfg).eval()
    with torch.no_grad():
        assert tuple(model(_batch(cfg.image_size)).shape) == (2, 2)


# ---------------------------------------------------------------------------
# roadcls.xai (contract: dict with 2D saliency in [0, 1], initial_filters, internal_maps)
# ---------------------------------------------------------------------------


def _xai():
    return pytest.importorskip("roadcls.xai")


def _call(fn, *args, **kwargs):
    """Call ``fn`` passing only keyword arguments its signature accepts (tolerates optional extras)."""
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def _hook_state(model: nn.Module) -> tuple[int, int, int]:
    f = sum(len(m._forward_hooks) for m in model.modules())
    p = sum(len(m._forward_pre_hooks) for m in model.modules())
    b = sum(len(m._backward_hooks) for m in model.modules())
    return f, p, b


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


@pytest.mark.parametrize("arch,size,needs_timm", BACKBONES, ids=BACKBONE_IDS)
def test_explain_image_contract_and_hook_cleanup(arch, size, needs_timm):
    xai = _xai()
    model = _build(arch, size, needs_timm)
    image = _batch(size, n=1)[0]
    hooks_before = _hook_state(model)
    training_before = model.training
    req_before = [p.requires_grad for p in model.parameters()]

    result = xai.explain_image(model, image, arch, target_class=1)

    assert isinstance(result, dict)
    assert {"saliency", "initial_filters", "internal_maps"} <= set(result)
    sal = _to_np(result["saliency"]).astype(float)
    assert sal.ndim == 2 and sal.shape[0] > 0 and sal.shape[1] > 0
    assert np.isfinite(sal).all()
    assert sal.min() >= -1e-6 and sal.max() <= 1.0 + 1e-6
    assert result["initial_filters"] is not None
    assert result["internal_maps"] is not None
    assert len(result["internal_maps"]) > 0 if hasattr(result["internal_maps"], "__len__") else True

    # Hooks removed and model state restored
    assert _hook_state(model) == hooks_before
    assert model.training == training_before
    assert [p.requires_grad for p in model.parameters()] == req_before


def test_explain_image_is_deterministic_for_vit_tiny():
    xai = _xai()
    model = _build("vit_tiny_smoke", 64, False)
    image = _batch(64, n=1)[0]
    a = _to_np(xai.explain_image(model, image, "vit_tiny_smoke", target_class=1)["saliency"])
    b = _to_np(xai.explain_image(model, image, "vit_tiny_smoke", target_class=1)["saliency"])
    assert np.allclose(a, b, atol=1e-6)


def _synthetic_records(n_per_cell: int = 6) -> list[ManifestRecord]:
    recs = []
    i = 0
    for source in ("aihub", "rdd2022"):
        for label in (0, 1):
            for k in range(n_per_cell):
                recs.append(ManifestRecord(
                    path=f"{source}/test/{label}_{k:02d}.jpg", label=label, split="test", source=source, group=f"g{i}",
                    country="Japan" if source == "rdd2022" else None,
                    has_manhole=(source == "aihub" and label == 0 and k % 3 == 0) if source == "aihub" else None,
                    has_filled=(source == "aihub" and label == 0 and k % 3 == 1) if source == "aihub" else None,
                    has_crack=(source == "aihub" and label == 0 and k % 3 == 2) if source == "aihub" else None,
                    max_pothole_area_ratio=(0.001 * (k + 1) if label == 1 else None),
                    pothole_count=(1 + k % 3 if label == 1 else None),
                ))
                i += 1
    return recs


def _normalize_anchors(result) -> object:
    """Make an anchor selection comparable irrespective of container type."""
    if isinstance(result, dict):
        return {k: _normalize_anchors(v) for k, v in sorted(result.items())}
    if isinstance(result, (list, tuple)):
        return [_normalize_anchors(v) for v in result]
    if hasattr(result, "path"):
        return result.path
    return result


def test_select_anchor_samples_is_deterministic(tmp_path):
    xai = _xai()
    recs = _synthetic_records()
    manifest_a = tmp_path / "manifest_a.csv"
    manifest_b = tmp_path / "manifest_b.csv"
    write_manifest(manifest_a, recs)
    write_manifest(manifest_b, list(reversed(recs)))

    first = xai.select_anchor_samples(manifest_a, tmp_path, split="test", seed=123, output_path=tmp_path / "viz_anchors.json")
    second = xai.select_anchor_samples(manifest_a, tmp_path, split="test", seed=123, output_path=tmp_path / "viz_anchors.json")
    third = xai.select_anchor_samples(manifest_b, tmp_path, split="test", seed=123)
    assert _normalize_anchors(first) == _normalize_anchors(second)
    assert _normalize_anchors(first) == _normalize_anchors(third), "selection must not depend on record order"
    assert (tmp_path / "viz_anchors.json").is_file()
    loaded = xai.load_anchor_samples(tmp_path / "viz_anchors.json")
    assert loaded["anchors"] == first["anchors"]
    assert loaded["ordered_paths"] == first["ordered_paths"]
    known = {r.path for r in recs}

    selected = list(first["ordered_paths"])
    assert selected, "no anchor image paths were selected"
    assert set(selected) <= known


@pytest.mark.parametrize("arch,size,needs_timm", BACKBONES[:5], ids=BACKBONE_IDS[:5])
def test_extract_embeddings_shape(arch, size, needs_timm):
    xai = _xai()
    model = _build(arch, size, needs_timm)
    n = 5
    images = _batch(size, n=n)
    labels = torch.tensor([0, 1, 0, 1, 1])
    dataset = torch.utils.data.TensorDataset(images, labels)
    result = xai.extract_embeddings(model, dataset, batch_size=2, device="cpu")
    assert isinstance(result, dict) and "embeddings" in result
    emb = _to_np(result["embeddings"])
    assert emb.shape == (n, model.feature_dim)
    assert np.isfinite(emb).all()
    assert len(result["labels"]) == n
    # Deterministic w.r.t. forward_features in eval mode
    with torch.no_grad():
        expected = model.forward_features(images).numpy()
    assert np.allclose(emb, expected, atol=1e-4)


@pytest.mark.parametrize("arch,size,needs_timm", BACKBONES[5:], ids=BACKBONE_IDS[5:])
def test_extract_embeddings_shape_optional_backbones(arch, size, needs_timm):
    xai = _xai()
    model = _build(arch, size, needs_timm)
    images = _batch(size, n=3)
    dataset = torch.utils.data.TensorDataset(images, torch.tensor([0, 1, 0]))
    result = xai.extract_embeddings(model, dataset, batch_size=3, device="cpu")
    emb = _to_np(result["embeddings"])
    assert emb.shape == (3, model.feature_dim)


def test_yolo11m_seg_routing_and_xai_with_mock_ultralytics(monkeypatch):
    """Verify YOLO11SegBackbone multi-scale P3/P4/P5 routing, trainability, and XAI without ultralytics."""
    import types

    class _Concat(nn.Module):
        def __init__(self, f):
            super().__init__()
            self.f = f

        def forward(self, xs):
            return torch.cat(xs, dim=1)

    class _MockSegModel(nn.Module):
        def __init__(self, *_a, **_kw):
            super().__init__()
            l0 = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
            l0.f = -1
            l1 = nn.Conv2d(8, 12, kernel_size=3, stride=2, padding=1)
            l1.f = -1
            l2 = nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1)
            l2.f = -1
            l3 = _Concat([1, 1])  # tests multi-input routing
            l4 = nn.Conv2d(24, 12, kernel_size=1)
            l4.f = -1
            seg_head = nn.Identity()
            seg_head.f = [0, 4, 2]  # P3=8ch, P4=12ch, P5=16ch -> total 36
            self.model = nn.ModuleList([l0, l1, l2, l3, l4, seg_head])
            self.save = [0, 1, 2, 4]
            # Simulate inference-mode frozen weights from Ultralytics load
            for p in self.parameters():
                p.requires_grad = False

    fake_tasks = types.ModuleType("ultralytics.nn.tasks")
    fake_tasks.SegmentationModel = _MockSegModel
    fake_nn = types.ModuleType("ultralytics.nn")
    fake_nn.tasks = fake_tasks
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.nn = fake_nn
    fake_ultra.YOLO = lambda *_a, **_kw: types.SimpleNamespace(model=_MockSegModel())

    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
    monkeypatch.setitem(sys.modules, "ultralytics.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "ultralytics.nn.tasks", fake_tasks)

    model = build_model_from_spec({"arch": "yolo11m_seg", "image_size": 64}, pretrained=False)
    assert model.feature_dim == 36
    trainable, total = count_parameters(model)
    assert trainable == total and trainable > 0

    # Train mode with batch_size=1 guard
    model.train()
    out1 = model(_batch(64, n=1))
    assert tuple(out1.shape) == (1, 2)
    out1.sum().backward()

    # Eval + XAI contract
    model.eval()
    xai = _xai()
    res = xai.explain_image(model, _batch(64, n=1)[0], "yolo11m_seg", target_class=1)
    assert res["saliency"].ndim == 2
    assert res["initial_filters"] is not None
    assert set(res["internal_maps"]["stage_activations"].keys()) == {"P3", "P4", "P5"}
