"""Road pothole binary classification core package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__title__ = "roadcls"
__version__ = "0.1.0"
__description__ = "Road pothole binary classification core modules"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CombinedRoadDataset": ("roadcls.data", "CombinedRoadDataset"),
    "CommonHead": ("roadcls.model", "CommonHead"),
    "BackboneClassifier": ("roadcls.model", "BackboneClassifier"),
    "IMAGENET_MEAN": ("roadcls.model", "IMAGENET_MEAN"),
    "IMAGENET_STD": ("roadcls.model", "IMAGENET_STD"),
    "YOLO_MEAN": ("roadcls.model", "YOLO_MEAN"),
    "YOLO_STD": ("roadcls.model", "YOLO_STD"),
    "YOLO_SEG_CHECKPOINT": ("roadcls.model", "YOLO_SEG_CHECKPOINT"),
    "BACKBONE_NORM_STATS": ("roadcls.model", "BACKBONE_NORM_STATS"),
    "TIMM_CHECKPOINTS": ("roadcls.model", "TIMM_CHECKPOINTS"),
    "get_backbone_norm_stats": ("roadcls.model", "get_backbone_norm_stats"),
    "get_backbone_preprocess": ("roadcls.model", "get_backbone_preprocess"),
    "vgg16_bn": ("roadcls.model", "vgg16_bn"),
    "resnet50": ("roadcls.model", "resnet50"),
    "mixer_b16": ("roadcls.model", "mixer_b16"),
    "swin_base": ("roadcls.model", "swin_base"),
    "dinov2_vitb14": ("roadcls.model", "dinov2_vitb14"),
    "unet_resnet50": ("roadcls.model", "unet_resnet50"),
    "deeplabv3_resnet50": ("roadcls.model", "deeplabv3_resnet50"),
    "yolo11m_seg": ("roadcls.model", "yolo11m_seg"),
    "safe_augment_transform": ("roadcls.experiments", "safe_augment_transform"),
    "bbox_post_transform": ("roadcls.experiments", "bbox_post_transform"),
    "SymmetricBBoxCropper": ("roadcls.bboxes", "SymmetricBBoxCropper"),
    "extract_manifest_bboxes": ("roadcls.bboxes", "extract_manifest_bboxes"),
    "load_bboxes_index": ("roadcls.bboxes", "load_bboxes_index"),
    "compute_prob_metrics": ("roadcls.metrics", "compute_prob_metrics"),
    "compute_slice_metrics": ("roadcls.metrics", "compute_slice_metrics"),
    "bootstrap_f1_ci": ("roadcls.metrics", "bootstrap_f1_ci"),
    "mcnemar_test": ("roadcls.metrics", "mcnemar_test"),
    # config
    "CLASSES": ("roadcls.config", "CLASSES"),
    "CLASS_TO_IDX": ("roadcls.config", "CLASS_TO_IDX"),
    "CONFIG": ("roadcls.config", "CONFIG"),
    "Config": ("roadcls.config", "Config"),
    "OPTIMIZERS": ("roadcls.config", "OPTIMIZERS"),
    "POSITIVE_CLASS": ("roadcls.config", "POSITIVE_CLASS"),
    "POSITIVE_LABEL": ("roadcls.config", "POSITIVE_LABEL"),
    "ROOT": ("roadcls.config", "ROOT"),
    "atomic_write_json": ("roadcls.config", "atomic_write_json"),
    "atomic_write_text": ("roadcls.config", "atomic_write_text"),
    "get_device": ("roadcls.config", "get_device"),
    "resolve_optimizer": ("roadcls.config", "resolve_optimizer"),
    "seed_everything": ("roadcls.config", "seed_everything"),
    # data
    "EpochSampler": ("roadcls.data", "EpochSampler"),
    "MANIFEST_COLUMNS": ("roadcls.data", "MANIFEST_COLUMNS"),
    "ManifestDataset": ("roadcls.data", "ManifestDataset"),
    "ManifestRecord": ("roadcls.data", "ManifestRecord"),
    "VALID_SOURCES": ("roadcls.data", "VALID_SOURCES"),
    "VALID_SPLITS": ("roadcls.data", "VALID_SPLITS"),
    "ValidationReport": ("roadcls.data", "ValidationReport"),
    "assign_group_splits": ("roadcls.data", "assign_group_splits"),
    "class_counts": ("roadcls.data", "class_counts"),
    "compute_dataset_id": ("roadcls.data", "compute_dataset_id"),
    "load_manifest": ("roadcls.data", "load_manifest"),
    "normalize_rel_path": ("roadcls.data", "normalize_rel_path"),
    "safe_rel_path": ("roadcls.data", "safe_rel_path"),
    "validate_manifest": ("roadcls.data", "validate_manifest"),
    "write_manifest": ("roadcls.data", "write_manifest"),
    # model
    "VIT_CHECKPOINT": ("roadcls.model", "VIT_CHECKPOINT"),
    "VIT_IMAGE_SIZE": ("roadcls.model", "VIT_IMAGE_SIZE"),
    "VIT_MEAN": ("roadcls.model", "VIT_MEAN"),
    "VIT_STD": ("roadcls.model", "VIT_STD"),
    "ViTClassifier": ("roadcls.model", "ViTClassifier"),
    "apply_train_blocks": ("roadcls.model", "apply_train_blocks"),
    "build_model_from_spec": ("roadcls.model", "build_model_from_spec"),
    "count_parameters": ("roadcls.model", "count_parameters"),
    "encoder_layers": ("roadcls.model", "encoder_layers"),
    "vit_b16": ("roadcls.model", "vit_b16"),
    "vit_tiny_smoke": ("roadcls.model", "vit_tiny_smoke"),
    # experiments
    "EXPERIMENTS": ("roadcls.experiments", "EXPERIMENTS"),
    "Experiment": ("roadcls.experiments", "Experiment"),
    "augment_transform": ("roadcls.experiments", "augment_transform"),
    "base_transform": ("roadcls.experiments", "base_transform"),
    "make_smoke_experiment": ("roadcls.experiments", "make_smoke_experiment"),
    "preprocess_spec": ("roadcls.experiments", "preprocess_spec"),
    "register": ("roadcls.experiments", "register"),
    "select": ("roadcls.experiments", "select"),
    # metrics
    "compute_binary_metrics": ("roadcls.metrics", "compute_binary_metrics"),
    "compute_grouped_metrics": ("roadcls.metrics", "compute_grouped_metrics"),
    "is_better_best": ("roadcls.metrics", "is_better_best"),
    "select_threshold_on_val": ("roadcls.metrics", "select_threshold_on_val"),
    # viz
    "load_history_csv": ("roadcls.viz", "load_history_csv"),
    "plot_confusion_matrix": ("roadcls.viz", "plot_confusion_matrix"),
    "plot_history": ("roadcls.viz", "plot_history"),
    "plot_misclassified": ("roadcls.viz", "plot_misclassified"),
    "show_images_labels": ("roadcls.viz", "show_images_labels"),
}

__all__ = [
    "__title__",
    "__version__",
    "__description__",
    *_LAZY_EXPORTS.keys(),
]

if TYPE_CHECKING:
    from roadcls.data import CombinedRoadDataset
    from roadcls.model import CommonHead, BackboneClassifier, IMAGENET_MEAN, IMAGENET_STD, YOLO_MEAN, YOLO_STD, YOLO_SEG_CHECKPOINT, BACKBONE_NORM_STATS, TIMM_CHECKPOINTS, get_backbone_norm_stats, get_backbone_preprocess, vgg16_bn, resnet50, mixer_b16, swin_base, dinov2_vitb14, unet_resnet50, deeplabv3_resnet50, yolo11m_seg
    from roadcls.experiments import safe_augment_transform, bbox_post_transform
    from roadcls.bboxes import SymmetricBBoxCropper, extract_manifest_bboxes, load_bboxes_index
    from roadcls.metrics import compute_prob_metrics, compute_slice_metrics, bootstrap_f1_ci, mcnemar_test
    from roadcls.config import (
        CLASSES,
        CLASS_TO_IDX,
        CONFIG,
        Config,
        OPTIMIZERS,
        POSITIVE_CLASS,
        POSITIVE_LABEL,
        ROOT,
        atomic_write_json,
        atomic_write_text,
        get_device,
        resolve_optimizer,
        seed_everything,
    )
    from roadcls.data import (
        EpochSampler,
        MANIFEST_COLUMNS,
        ManifestDataset,
        ManifestRecord,
        VALID_SOURCES,
        VALID_SPLITS,
        ValidationReport,
        assign_group_splits,
        class_counts,
        compute_dataset_id,
        load_manifest,
        normalize_rel_path,
        safe_rel_path,
        validate_manifest,
        write_manifest,
    )
    from roadcls.experiments import (
        EXPERIMENTS,
        Experiment,
        augment_transform,
        base_transform,
        make_smoke_experiment,
        preprocess_spec,
        register,
        select,
    )
    from roadcls.metrics import (
        compute_binary_metrics,
        compute_grouped_metrics,
        is_better_best,
        select_threshold_on_val,
    )
    from roadcls.model import (
        VIT_CHECKPOINT,
        VIT_IMAGE_SIZE,
        VIT_MEAN,
        VIT_STD,
        ViTClassifier,
        apply_train_blocks,
        build_model_from_spec,
        count_parameters,
        encoder_layers,
        vit_b16,
        vit_tiny_smoke,
    )
    from roadcls.viz import (
        load_history_csv,
        plot_confusion_matrix,
        plot_history,
        plot_misclassified,
        show_images_labels,
    )


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
