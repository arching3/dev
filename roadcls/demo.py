"""Local FastAPI demo. Only configured runs and image catalogs are exposed.

Supports Phase 1 & Phase 2 research inference methods interactively:
- Post-hoc Temperature Scaling (with DS-02 Val calibrated defaults)
- 4-View Multi-Scale TTA (mean / hybrid)
- WiSE-FT weight-space interpolation (LayerNorm backbones)
- Dual checkpoint selection (best.pth / best_valloss.pth)
- Complementary Heterogeneous Ensembles (calibrated logit averaging)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
import gc
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import torch
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from roadcls.model import build_model_from_spec
from roadcls.predict import load_predictor
from roadcls.xai import explain_image
from roadcls.occlusion import occlusion_sensitivity
from roadcls.tunnel import NgrokSettings, announce, start_tunnel, stop_tunnel

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LABELS = ("normal", "pothole")
TTA_VIEW_NAMES = ("full", "hflip", "road_square", "center_zoom")
LAYERNORM_WISE_FT_ARCHS = {"swin_base", "vit_b16", "vit_tiny_smoke", "dinov2_vitb14", "mixer_b16"}


def _inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def _label(value):
    if isinstance(value, dict):
        value = value.get("label")
    if isinstance(value, bool):
        return None
    if value in (0, "normal"):
        return "normal"
    if value in (1, "pothole"):
        return "pothole"
    return None


def _rgb(path_or_bytes) -> Image.Image:
    source = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as image:
                if image.width * image.height > 24_000_000:
                    raise HTTPException(413, "이미지는 2,400만 화소 이하여야 합니다.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise HTTPException(415, "읽을 수 없는 이미지입니다. JPG, PNG, WEBP, BMP 이미지를 선택하세요.") from exc


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(image: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png(image)).decode("ascii")


def _make_tta_views(image: Image.Image) -> dict[str, Image.Image]:
    """Generate the 4 deterministic Phase 2A multi-scale views (matches scripts/eval_phase2a.py)."""
    w, h = image.size
    hflip = ImageOps.mirror(image)
    if h > w:
        top = max(0, min(h - w, int(round((h - w) * 0.65))))
        road_sq = image.crop((0, top, w, top + w))
    else:
        side = max(16, int(round(min(w, h) * 0.75)))
        left = max(0, (w - side) // 2)
        top = max(0, min(h - side, int(round((h - side) * 0.85))))
        road_sq = image.crop((left, top, left + side, top + side))

    cw, ch = max(16, int(round(w * 0.70))), max(16, int(round(h * 0.70)))
    cl = max(0, (w - cw) // 2)
    ct = max(0, min(h - ch, int(round((h - ch) * 0.60))))
    center_zoom = image.crop((cl, ct, cl + cw, ct + ch))
    return {
        "full": image,
        "hflip": hflip,
        "road_square": road_sq,
        "center_zoom": center_zoom,
    }


def _softmax_pair(logits: np.ndarray, temperature: float = 1.0) -> list[float]:
    t = max(float(temperature), 1e-6)
    z = np.asarray(logits, dtype=np.float64) / t
    z = z - float(np.max(z))
    e = np.exp(z)
    probs = e / float(np.sum(e))
    return [float(probs[0]), float(probs[1])]


def _is_classifier_head_key(param_name: str) -> bool:
    return param_name.startswith(("head.", "classifier.", "model.classifier."))


def _interpolate_wise_ft_state_dict(
    pretrained_sd: dict[str, torch.Tensor],
    finetuned_sd: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Wortsman et al. (CVPR 2022) WiSE-FT: (1 - alpha) * theta_0 + alpha * theta_ft."""
    a = float(alpha)
    merged: dict[str, torch.Tensor] = {}
    for key, ft_val in finetuned_sd.items():
        if (
            _is_classifier_head_key(key)
            or key not in pretrained_sd
            or not torch.is_floating_point(ft_val)
            or key.endswith(("running_mean", "running_var", "num_batches_tracked"))
        ):
            merged[key] = ft_val.detach().clone()
            continue
        pre_val = pretrained_sd[key]
        if pre_val.shape != ft_val.shape or not torch.is_floating_point(pre_val):
            merged[key] = ft_val.detach().clone()
            continue
        merged[key] = (
            (1.0 - a) * pre_val.detach().float() + a * ft_val.detach().float()
        ).to(dtype=ft_val.dtype)
    return merged


def _load_research_calibrations(project_root: Path = ROOT) -> dict[str, dict]:
    """Load DS-02 Val fitted temperatures/t* from recorded Phase 2A & 2B JSONs."""
    by_key_or_run: dict[str, dict] = {}
    for rel in (
        "docs/research/phase2a/phase2a_temperatures.json",
        "docs/research/phase2b_post/phase2a_temperatures.json",
    ):
        path = project_root / rel
        if not path.is_file():
            continue
        try:
            payload = _json(path)
        except (OSError, ValueError):
            continue
        for exp_key, info in payload.items():
            if not isinstance(info, dict):
                continue
            entry = {
                "temperature": float(info.get("temperature", 1.0)),
                "t_star_calibrated": float(info.get("t_star_calibrated", 0.5)),
                "label": info.get("label", exp_key),
                "run_id": info.get("run_id"),
            }
            by_key_or_run[exp_key] = entry
            if entry["run_id"]:
                by_key_or_run[str(entry["run_id"])] = entry
    return by_key_or_run


def _overlay(image: Image.Image, values, *, signed=False) -> str:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Expected finite 2D heatmap")
    scaled = Image.fromarray(array).resize(image.size, Image.Resampling.BILINEAR)
    array = np.asarray(scaled)
    from matplotlib import colormaps
    if signed:
        limit = float(np.abs(array).max())
        norm = np.full_like(array, .5) if limit < 1e-12 else array / (2 * limit) + .5
        color = colormaps["coolwarm"](norm)[..., :3]
        alpha = np.zeros_like(array) if limit < 1e-12 else .65 * np.abs(array) / limit
    else:
        low, high = float(array.min()), float(array.max())
        norm = np.zeros_like(array) if high - low < 1e-12 else (array - low) / (high - low)
        color = colormaps["inferno"](norm)[..., :3]
        alpha = norm * .65
    rgb = np.asarray(image, dtype=np.float32) / 255
    blended = rgb * (1 - alpha[..., None]) + color * alpha[..., None]
    return _data_url(Image.fromarray((blended.clip(0, 1) * 255).astype(np.uint8)))


def _map_grid(maps, *, rgb=False, signed=False):
    """Small multiples, with every scalar panel normalized independently."""
    from matplotlib import colormaps
    values = np.asarray(maps, dtype=np.float32)[:16]
    columns = min(4, len(values))
    canvas = Image.new('RGB', (columns * 112, ((len(values) + columns - 1) // columns) * 132), '#f2f5f3')
    draw = ImageDraw.Draw(canvas)
    for i, panel in enumerate(values):
        if rgb:
            colors = panel.transpose(1, 2, 0).clip(0, 1)
        else:
            if signed:
                limit = float(np.abs(panel).max())
                normalized = panel / (2 * limit) + .5 if limit else np.full_like(panel, .5)
            else:
                low, high = float(panel.min()), float(panel.max())
                normalized = (panel - low) / (high - low) if high > low else np.zeros_like(panel)
            colors = colormaps['coolwarm' if signed else 'viridis'](normalized)[..., :3]
        tile = Image.fromarray((colors * 255).astype(np.uint8)).resize((100, 100), Image.Resampling.NEAREST)
        left, top = (i % columns) * 112 + 6, (i // columns) * 132 + 6
        canvas.paste(tile, (left, top))
        draw.text((left, top + 105), f'{i + 1:02d}', fill='#203c38')
    return _data_url(canvas)


def _weight_views(predictor, analysis):
    """Learned parameters are separate from input-dependent attention weights."""
    from matplotlib import colormaps
    views = []
    filters = analysis.get('initial_filters')
    if filters is not None:
        filters = np.asarray(filters)
        if filters.ndim == 4 and filters.shape[0] and np.isfinite(filters).all():
            views.append({'name': '입력 필터 가중치', 'kind': 'input_filters',
                          'image': _map_grid(filters, rgb=True), 'shape': list(filters.shape),
                          'description': '첫 합성곱 또는 패치 임베딩의 상위 16개 필터 · 필터별 정규화'})
    linear = [(name, layer) for name, layer in predictor.model.named_modules()
              if isinstance(layer, torch.nn.Linear) and layer.out_features == len(predictor.classes)]
    if linear:
        name, layer = linear[-1]
        weights = layer.weight.detach().float().cpu().numpy()
        if np.isfinite(weights).all():
            limit = float(np.abs(weights).max())
            norm = weights / (2 * limit) + .5 if limit else np.full_like(weights, .5)
            colors = (colormaps['coolwarm'](norm)[..., :3] * 255).astype(np.uint8)
            width = min(960, max(300, weights.shape[1]))
            matrix = Image.fromarray(colors).resize((width, len(weights) * 64), Image.Resampling.NEAREST)
            canvas = Image.new('RGB', (width + 80, len(weights) * 64), '#f2f5f3')
            canvas.paste(matrix, (80, 0))
            draw = ImageDraw.Draw(canvas)
            for i, label in enumerate(predictor.classes):
                draw.text((5, i * 64 + 26), label, fill='#203c38')
            views.append({'name': '분류 헤드 가중치', 'kind': 'classifier_weights',
                          'image': _data_url(canvas), 'shape': list(weights.shape),
                          'min': float(weights.min()), 'max': float(weights.max()),
                          'rows': list(predictor.classes), 'layer': name,
                          'description': '행: 정상·포트홀 / 열: 특징 채널 · 파랑: 음수, 빨강: 양수'})
    internal = analysis.get('internal_maps', {})
    heads = internal.get('head_attentions')
    if heads is not None:
        heads = np.asarray(heads)
        if heads.ndim == 3 and heads.shape[0] and np.isfinite(heads).all():
            views.append({'name': '헤드별 어텐션 가중치', 'kind': 'attention_weights',
                          'image': _map_grid(heads), 'shape': list(heads.shape),
                          'description': '현재 이미지의 마지막 레이어 CLS→패치 어텐션 · 헤드별 정규화'})
    for name, values in internal.get('token_mixing_weights', {}).items():
        values = np.asarray(values)
        if values.ndim == 3 and values.shape[0] and np.isfinite(values).all():
            views.append({'name': f'Token-mixing 가중치 · {name}', 'kind': 'token_mixing_weights',
                          'image': _map_grid(values, signed=True), 'shape': list(values.shape),
                          'description': '학습된 토큰 혼합 MLP 가중치 · 채널별 정규화'})
    return views


def _layer_views(image, analysis):
    """Return observed layer maps only; CNN stages and transformer blocks differ."""
    image = image.copy()
    image.thumbnail((480, 480))
    internal = analysis.get('internal_maps', {})
    activations = internal.get('layer_activations') or internal.get('stage_mean_activations') or internal.get('block_activations')
    if not activations:
        activations = {name: value for name, value in internal.get('stage_activations', {}).items()
                       if np.asarray(value).ndim == 2}
    attentions = internal.get('layer_attentions') or internal.get('window_attention_weights', {}).get('stage_maps', {})
    views = []
    for kind, values in (('activation', activations or {}), ('attention', attentions or {})):
        for name, array in values.items():
            array = np.asarray(array, dtype=np.float32)
            if array.ndim != 2 or not np.isfinite(array).all():
                continue
            views.append({'id': f'{kind}:{name}', 'name': name, 'kind': kind,
                          'image': _overlay(image, array), 'shape': list(array.shape),
                          'description': '특징 활성화 · 레이어별 정규화' if kind == 'activation'
                          else 'Attention · 레이어별 정규화'})
    return views


class InferenceInput(BaseModel):
    model_id: str = Field(min_length=1, max_length=240)
    image_id: str = Field(min_length=1, max_length=100)
    checkpoint_kind: Literal["best", "best_valloss"] = "best"
    temperature: float = Field(default=1.0, ge=0.05, le=25.0)
    tta_mode: Literal["none", "mean", "hybrid"] = "none"
    wise_ft_alpha: float = Field(default=1.0, ge=0.0, le=1.0)
    threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    ensemble_model_ids: list[str] = Field(default_factory=list, max_length=8)
    use_calibrated_temps: bool = True


class ExplainInput(BaseModel):
    model_id: str = Field(min_length=1, max_length=240)
    image_id: str = Field(min_length=1, max_length=100)
    method: Literal["native", "occlusion"] = "native"
    target_class: Literal[0, 1] = 1
    checkpoint_version: str | None = Field(default=None, max_length=160)
    checkpoint_kind: Literal["best", "best_valloss"] = "best"
    wise_ft_alpha: float = Field(default=1.0, ge=0.0, le=1.0)


class DemoService:
    def __init__(self, runs_dir: Path, images_dir: Path, device: str | None, project_root: Path = ROOT):
        self.runs_dir, self.images_dir = runs_dir.resolve(), images_dir.resolve()
        self.project_root = Path(project_root).resolve()
        self.device = device
        self.lock = threading.Lock()
        self.temp = tempfile.TemporaryDirectory(prefix="roadcls-demo-")
        self.uploads: OrderedDict[str, dict] = OrderedDict()
        self.upload_lock = threading.Lock()
        self.max_upload_bytes = 12 * 1024 * 1024
        self.predictor = None
        self.fingerprint = None
        self._pretrained_cache: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
        self.calibrations = _load_research_calibrations(self.project_root)

    def _calibration_for(self, run_id: str, exp_key: str) -> dict | None:
        return self.calibrations.get(run_id) or self.calibrations.get(exp_key)

    def models(self):
        result = []
        if not self.runs_dir.is_dir():
            return result
        for folder in sorted(self.runs_dir.iterdir(), key=lambda p: p.name):
            checkpoint = folder / "best.pth"
            if not folder.is_dir() or not checkpoint.is_file() or not _inside(checkpoint, self.runs_dir):
                continue
            config = {}
            try:
                if _inside(folder / "config.json", self.runs_dir):
                    config = _json(folder / "config.json")
            except (OSError, ValueError):
                pass
            exp_key = str(config.get("experiment_key", folder.name))
            arch = config.get("model_spec", {}).get("arch")
            cal = self._calibration_for(folder.name, exp_key)
            has_valloss = (folder / "best_valloss.pth").is_file() and _inside(folder / "best_valloss.pth", self.runs_dir)
            result.append({
                "id": folder.name,
                "name": exp_key,
                "arch": arch,
                "updated_at": checkpoint.stat().st_mtime,
                "default_temperature": round(cal["temperature"], 4) if cal else 1.0,
                "has_calibrated_temperature": cal is not None,
                "t_star_calibrated": cal["t_star_calibrated"] if cal else 0.5,
                "has_valloss": has_valloss,
                "supports_wise_ft": arch in LAYERNORM_WISE_FT_ARCHS,
            })
        return result

    def presets(self, model_list: list[dict] | None = None) -> list[dict]:
        """Build one-click paper presets dynamically from checkpoints present in runs/."""
        items = model_list if model_list is not None else self.models()
        by_name = {m["name"]: m for m in items}
        out: list[dict] = []

        if "swin_base_ood_full" in by_name:
            m = by_name["swin_base_ood_full"]
            out.append({
                "id": "paper_wise_ft_070",
                "label": "실전 1순위 · Swin-B OOD + WiSE-FT (α=0.70)",
                "description": "DS-02 0.863 · OOD 0.843 · 블랙박스 오탐 0.0% (단일 모델 최고 균형)",
                "model_id": m["id"],
                "checkpoint_kind": "best",
                "temperature": 1.0,
                "tta_mode": "none",
                "wise_ft_alpha": 0.70,
                "threshold": 0.5,
                "ensemble_model_ids": [],
                "use_calibrated_temps": True,
            })
            out.append({
                "id": "paper_wise_ft_050",
                "label": "극한 OOD · Swin-B OOD + WiSE-FT (α=0.50)",
                "description": "OOD 0.879 (+31.6%p) · 캠퍼스 1위 · 웹 포트홀 90.0%",
                "model_id": m["id"],
                "checkpoint_kind": "best",
                "temperature": 1.0,
                "tta_mode": "none",
                "wise_ft_alpha": 0.50,
                "threshold": 0.5,
                "ensemble_model_ids": [],
                "use_calibrated_temps": True,
            })
            out.append({
                "id": "paper_swin_ood_tta",
                "label": "Swin-B OOD + 온도보정 + 4-View TTA(Hybrid)",
                "description": "OOD 0.775 (t* 0.805) · WiSE-FT 없이 다중 뷰 결합",
                "model_id": m["id"],
                "checkpoint_kind": "best",
                "temperature": m["default_temperature"],
                "tta_mode": "hybrid",
                "wise_ft_alpha": 1.0,
                "threshold": 0.5,
                "ensemble_model_ids": [],
                "use_calibrated_temps": True,
            })

        if all(k in by_name for k in ("swin_base_ood_full", "vit_b16_384_ood_full", "yolo11m_seg_ood_full")):
            ids = [by_name[k]["id"] for k in ("swin_base_ood_full", "vit_b16_384_ood_full", "yolo11m_seg_ood_full")]
            out.append({
                "id": "paper_ens_2b_all3",
                "label": "서버 최고 정확도 · 2차 All-3 이종 앙상블",
                "description": "DS-02 0.868 (역대 최고) · Swin-B + ViT-384 + YOLO11m 온도 보정 결합",
                "model_id": ids[0],
                "checkpoint_kind": "best",
                "temperature": 1.0,
                "tta_mode": "none",
                "wise_ft_alpha": 1.0,
                "threshold": 0.5,
                "ensemble_model_ids": ids,
                "use_calibrated_temps": True,
            })

        if all(k in by_name for k in ("swin_base_ood_full", "vit_b16_384_ood_full")):
            ids = [by_name[k]["id"] for k in ("swin_base_ood_full", "vit_b16_384_ood_full")]
            out.append({
                "id": "paper_ens_2b_swin_vit",
                "label": "균형 앙상블 · 2차 Swin-B + ViT-384 (온도보정)",
                "description": "DS-02 0.867 · OOD 0.760 · Transformer 이종 결합",
                "model_id": ids[0],
                "checkpoint_kind": "best",
                "temperature": 1.0,
                "tta_mode": "none",
                "wise_ft_alpha": 1.0,
                "threshold": 0.5,
                "ensemble_model_ids": ids,
                "use_calibrated_temps": True,
            })

        if "yolo11m_seg_ood_full" in by_name:
            m = by_name["yolo11m_seg_ood_full"]
            out.append({
                "id": "paper_yolo_ood_tta",
                "label": "실시간 · 캠퍼스 최강 YOLO11m-seg OOD + TTA(Hybrid)",
                "description": "0.93ms 초고속 · 캠퍼스 포트홀 재현율 71.4% (전체 1위)",
                "model_id": m["id"],
                "checkpoint_kind": "best",
                "temperature": m["default_temperature"],
                "tta_mode": "hybrid",
                "wise_ft_alpha": 1.0,
                "threshold": 0.5,
                "ensemble_model_ids": [],
                "use_calibrated_temps": True,
            })

        if "swin_base_full" in by_name:
            m = by_name["swin_base_full"]
            out.append({
                "id": "paper_p1_swin_cal_tta",
                "label": "1차 과신 보정 비교 · Swin-B + T=4.54 + TTA(Hybrid)",
                "description": "1차 과신 모델에 무학습 온도 보정·TTA 적용 (OOD 0.563 → 0.667)",
                "model_id": m["id"],
                "checkpoint_kind": "best",
                "temperature": m["default_temperature"],
                "tta_mode": "hybrid",
                "wise_ft_alpha": 1.0,
                "threshold": 0.5,
                "ensemble_model_ids": [],
                "use_calibrated_temps": True,
            })

        return out

    def gallery(self):
        labels, notices = {}, []
        label_file = self.images_dir / "labels.json"
        if label_file.is_file():
            try:
                if not _inside(label_file, self.images_dir):
                    raise ValueError("Invalid label path")
                labels = _json(label_file)
            except (OSError, ValueError):
                notices.append("images/labels.json을 읽을 수 없습니다. JSON 형식을 확인하세요.")
        entries = {}
        if self.images_dir.is_dir():
            for path in sorted(self.images_dir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS or not _inside(path, self.images_dir):
                    continue
                relative = path.relative_to(self.images_dir).as_posix()
                key = "g-" + hashlib.sha256(relative.encode()).hexdigest()[:24]
                truth = _label(labels.get(relative))
                if relative in labels and truth is None:
                    notices.append(f"정답 라벨을 확인하세요: {relative}")
                entries[key] = {"id": key, "name": relative, "label": truth,
                                "url": f"/api/images/{key}", "path": path}
        return entries, notices

    def image(self, image_id):
        with self.upload_lock:
            item = self.uploads.get(image_id)
            if item:
                return dict(item)
        item = self.gallery()[0].get(image_id)
        if item is None:
            raise HTTPException(404, "이미지를 찾을 수 없습니다. 다시 선택하세요.")
        return item

    def upload(self, body, filename):
        image = _rgb(body)
        import uuid
        key = "u-" + uuid.uuid4().hex
        path = Path(self.temp.name) / f"{key}.png"
        image.save(path, format="PNG")
        item = {"id": key, "name": Path((filename or "upload").replace("\\", "/")).name,
                "label": None, "url": f"/api/images/{key}", "path": path}
        with self.upload_lock:
            self.uploads[key] = item
            while len(self.uploads) > 64:
                _, old = self.uploads.popitem(last=False)
                old["path"].unlink(missing_ok=True)
        return {k: v for k, v in item.items() if k != "path"}

    @contextmanager
    def exclusive(self):
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, "모델이 작업 중입니다. 잠시 후 다시 시도하세요.")
        try:
            yield
        finally:
            self.lock.release()

    def _checkpoint_path(self, model_id: str, checkpoint_kind: str = "best") -> Path:
        available = {m["id"] for m in self.models()}
        if model_id not in available:
            raise HTTPException(404, "모델을 찾을 수 없습니다. 목록을 새로고침하세요.")
        filename = "best_valloss.pth" if checkpoint_kind == "best_valloss" else "best.pth"
        path = self.runs_dir / model_id / filename
        if not path.is_file() or not _inside(path, self.runs_dir):
            if checkpoint_kind == "best_valloss":
                raise HTTPException(404, f"{model_id}에는 best_valloss.pth 체크포인트가 없습니다.")
            raise HTTPException(404, "모델을 찾을 수 없습니다. 목록을 새로고침하세요.")
        return path

    def _get_pretrained_state_dict(self, predictor) -> dict[str, torch.Tensor]:
        spec = dict(predictor.metadata.get("model_spec") or {})
        arch = str(spec.get("arch", ""))
        image_size = int((predictor.metadata.get("preprocess") or {}).get("image_size", 224))
        cache_key = (arch, image_size)
        if cache_key not in self._pretrained_cache:
            # Build clean pretrained backbone on CPU once (matching eval_wise_ft.py).
            pre_spec = dict(spec)
            pre_spec["pretrained"] = True
            if arch in ("vit_b16", "vit_tiny_smoke"):
                # Match checkpoint embedding resolution (197 tokens = 224px) when building pretrained base.
                pos_emb = predictor.model.state_dict().get("model.vit.embeddings.position_embeddings")
                if pos_emb is not None and pos_emb.ndim == 3 and pos_emb.shape[1] == 197:
                    pre_spec["image_size"] = 224
            pre_model = build_model_from_spec(pre_spec)
            self._pretrained_cache[cache_key] = {
                k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()
            }
            del pre_model
            gc.collect()
        return self._pretrained_cache[cache_key]

    def get_predictor(
        self,
        model_id: str,
        checkpoint_version: str | None = None,
        *,
        checkpoint_kind: str = "best",
        wise_ft_alpha: float = 1.0,
    ):
        alpha_key = round(float(wise_ft_alpha), 4)
        path = self._checkpoint_path(model_id, checkpoint_kind)
        if checkpoint_version is not None:
            if (
                self.predictor is not None
                and self.fingerprint is not None
                and self.fingerprint[0] == str(path)
                and checkpoint_version == self.checkpoint_version()
            ):
                return self.predictor
            raise HTTPException(409, "모델 버전이 변경되었습니다. 이미지를 다시 추론하세요.")
        stat = path.stat()
        fingerprint = (str(path), stat.st_mtime_ns, stat.st_size, checkpoint_kind, alpha_key)
        if fingerprint != self.fingerprint:
            self.predictor = None
            self.fingerprint = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                predictor = load_predictor(path, device=self.device)
                if tuple(predictor.classes) != LABELS:
                    raise ValueError("Expected normal/pothole classes")
                if alpha_key < 1.0:
                    pre_sd = self._get_pretrained_state_dict(predictor)
                    ft_sd = {k: v.detach().cpu() for k, v in predictor.model.state_dict().items()}
                    merged = _interpolate_wise_ft_state_dict(pre_sd, ft_sd, alpha_key)
                    predictor.model.load_state_dict(merged, strict=True)
                    predictor.model.to(predictor.device).eval()
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(422, f"{path.name}를 불러올 수 없습니다. 체크포인트와 모델 구성을 확인하세요.") from exc
            self.predictor, self.fingerprint = predictor, fingerprint
        return self.predictor

    def checkpoint_version(self):
        base = f"{self.fingerprint[1]}:{self.fingerprint[2]}"
        if self.fingerprint[3] == "best" and self.fingerprint[4] == 1.0:
            return base
        return f"{base}:{self.fingerprint[3]}:{self.fingerprint[4]:.4f}"

    def _forward_logits(self, predictor, views: list[Image.Image]) -> tuple[np.ndarray, float]:
        tensors = torch.stack([predictor.transform(v) for v in views], dim=0).to(predictor.device)
        if predictor.device.type == "cuda":
            torch.cuda.synchronize(predictor.device)
        t0 = perf_counter()
        with torch.inference_mode():
            logits = predictor.model(tensors).float().cpu().numpy()
        if predictor.device.type == "cuda":
            torch.cuda.synchronize(predictor.device)
        return logits, (perf_counter() - t0) * 1000.0

    def _annotate_image(self, image: Image.Image, label: str, probs: list[float], tag: str = "") -> str:
        annotated = image.copy()
        annotated.thumbnail((1600, 1600))
        draw = ImageDraw.Draw(annotated)
        text = f"{label}  {probs[LABELS.index(label)]:.1%}"
        if tag:
            text += f"  [{tag}]"
        box_w = min(annotated.width, max(320, 14 + len(text) * 7))
        draw.rectangle((0, 0, box_w, 34), fill="#152f39")
        draw.text((10, 10), text, fill="white")
        return _data_url(annotated)

    def infer(self, request: InferenceInput):
        with self.exclusive():
            started = perf_counter()
            item = self.image(request.image_id)
            image = _rgb(item["path"])
            model_catalog = {m["id"]: m for m in self.models()}

            # Deduplicate ensemble member list while preserving user order.
            member_ids: list[str] = []
            for mid in (request.ensemble_model_ids or [request.model_id]):
                if mid and mid not in member_ids:
                    member_ids.append(mid)
            if not member_ids:
                member_ids = [request.model_id]
            for mid in member_ids:
                if mid not in model_catalog:
                    raise HTTPException(404, f"모델을 찾을 수 없습니다: {mid}")

            is_ensemble = len(member_ids) >= 2
            views_dict = _make_tta_views(image) if request.tta_mode != "none" else {"full": image}
            view_names = list(views_dict.keys())
            view_imgs = [views_dict[k] for k in view_names]

            if not is_ensemble:
                predictor = self.get_predictor(
                    member_ids[0],
                    checkpoint_kind=request.checkpoint_kind,
                    wise_ft_alpha=request.wise_ft_alpha,
                )
                logits_all, inference_ms = self._forward_logits(predictor, view_imgs)
                temp = float(request.temperature)
                raw_probs = _softmax_pair(logits_all[0], temperature=1.0)

                tta_view_probs: dict[str, float] | None = None
                if request.tta_mode == "none":
                    probs = _softmax_pair(logits_all[0], temperature=temp)
                else:
                    per_view = [_softmax_pair(logits_all[i], temperature=temp) for i in range(len(view_names))]
                    tta_view_probs = {name: round(p[1], 6) for name, p in zip(view_names, per_view)}
                    if request.tta_mode == "mean":
                        mean_logits = np.mean(logits_all, axis=0)
                        probs = _softmax_pair(mean_logits, temperature=temp)
                    else:  # hybrid: 0.5 * p_full + 0.5 * max_v p_v
                        p_full = per_view[0][1]
                        p_max = max(p[1] for p in per_view)
                        p_pos = 0.5 * p_full + 0.5 * p_max
                        probs = [float(1.0 - p_pos), float(p_pos)]

                threshold = float(request.threshold) if request.threshold is not None else float(predictor.threshold)
                label = "pothole" if probs[1] >= threshold else "normal"

                tags = []
                if abs(temp - 1.0) > 1e-3:
                    tags.append(f"T={temp:.2f}")
                if request.tta_mode != "none":
                    tags.append(f"TTA:{request.tta_mode}")
                if request.wise_ft_alpha < 1.0:
                    tags.append(f"WiSE-FT a={request.wise_ft_alpha:.2f}")
                if request.checkpoint_kind == "best_valloss":
                    tags.append("valloss")

                response = {
                    "model_id": member_ids[0],
                    "image_id": request.image_id,
                    "checkpoint_version": self.checkpoint_version(),
                    "pred_class": label,
                    "ground_truth": item["label"],
                    "probabilities": dict(zip(LABELS, probs)),
                    "annotated_image": self._annotate_image(image, label, probs, " / ".join(tags)),
                    "input_size": predictor.metadata["preprocess"]["image_size"],
                    "timing": {"inference_ms": inference_ms, "total_ms": (perf_counter() - started) * 1000.0},
                    "applied_options": {
                        "checkpoint_kind": request.checkpoint_kind,
                        "temperature": temp,
                        "tta_mode": request.tta_mode,
                        "wise_ft_alpha": float(request.wise_ft_alpha),
                        "threshold": threshold,
                        "ensemble_model_ids": [],
                        "use_calibrated_temps": bool(request.use_calibrated_temps),
                    },
                }
                if abs(temp - 1.0) > 1e-3 or request.tta_mode != "none":
                    response["raw_probabilities"] = dict(zip(LABELS, raw_probs))
                if tta_view_probs is not None:
                    response["tta_views"] = tta_view_probs
                return response

            # Heterogeneous Ensemble: evaluate members in reverse so member_ids[0] remains cached for XAI.
            total_inf_ms = 0.0
            member_results: dict[str, dict] = {}
            scaled_logits_list: list[np.ndarray] = []
            hybrid_probs_list: list[float] = []
            primary_predictor = None

            for mid in reversed(member_ids):
                m_info = model_catalog[mid]
                # Use each member's DS-02 Val calibrated T when enabled, else the requested global T.
                m_temp = (
                    float(m_info["default_temperature"])
                    if request.use_calibrated_temps and m_info.get("has_calibrated_temperature")
                    else float(request.temperature)
                )
                # Only apply WiSE-FT to LayerNorm backbones (BatchNorm CNNs suffer BN stats mismatch).
                m_alpha = float(request.wise_ft_alpha) if m_info.get("supports_wise_ft") else 1.0
                # Fall back to best.pth if a member lacks best_valloss.pth.
                m_ckpt = request.checkpoint_kind if (request.checkpoint_kind == "best" or m_info.get("has_valloss")) else "best"
                pred = self.get_predictor(mid, checkpoint_kind=m_ckpt, wise_ft_alpha=m_alpha)
                if mid == member_ids[0]:
                    primary_predictor = pred
                logits_all, ms = self._forward_logits(pred, view_imgs)
                total_inf_ms += ms

                if request.tta_mode == "none":
                    eff_logits = logits_all[0] / max(m_temp, 1e-6)
                    m_probs = _softmax_pair(logits_all[0], temperature=m_temp)
                else:
                    per_view = [_softmax_pair(logits_all[i], temperature=m_temp) for i in range(len(view_names))]
                    eff_logits = np.mean(logits_all, axis=0) / max(m_temp, 1e-6)
                    if request.tta_mode == "mean":
                        m_probs = _softmax_pair(np.mean(logits_all, axis=0), temperature=m_temp)
                    else:
                        p_pos = 0.5 * per_view[0][1] + 0.5 * max(p[1] for p in per_view)
                        m_probs = [float(1.0 - p_pos), float(p_pos)]
                        hybrid_probs_list.append(p_pos)

                scaled_logits_list.append(eff_logits)
                m_thresh = float(request.threshold) if request.threshold is not None else 0.5
                member_results[mid] = {
                    "model_id": mid,
                    "name": m_info["name"],
                    "temperature": round(m_temp, 4),
                    "wise_ft_alpha": m_alpha,
                    "pred_class": "pothole" if m_probs[1] >= m_thresh else "normal",
                    "probabilities": dict(zip(LABELS, m_probs)),
                    "inference_ms": round(ms, 2),
                }

            if request.tta_mode == "hybrid" and hybrid_probs_list:
                p_ens = float(np.mean(hybrid_probs_list))
                probs = [float(1.0 - p_ens), p_ens]
            else:
                ens_logits = np.mean(np.stack(scaled_logits_list, axis=0), axis=0)
                probs = _softmax_pair(ens_logits, temperature=1.0)

            threshold = float(request.threshold) if request.threshold is not None else 0.5
            label = "pothole" if probs[1] >= threshold else "normal"
            ordered_members = [member_results[mid] for mid in member_ids]
            tag = f"Ens({len(member_ids)})" + (f" / TTA:{request.tta_mode}" if request.tta_mode != "none" else "")

            return {
                "model_id": member_ids[0],
                "image_id": request.image_id,
                "checkpoint_version": self.checkpoint_version(),
                "pred_class": label,
                "ground_truth": item["label"],
                "probabilities": dict(zip(LABELS, probs)),
                "annotated_image": self._annotate_image(image, label, probs, tag),
                "input_size": primary_predictor.metadata["preprocess"]["image_size"],
                "timing": {"inference_ms": total_inf_ms, "total_ms": (perf_counter() - started) * 1000.0},
                "member_predictions": ordered_members,
                "applied_options": {
                    "checkpoint_kind": request.checkpoint_kind,
                    "temperature": float(request.temperature),
                    "tta_mode": request.tta_mode,
                    "wise_ft_alpha": float(request.wise_ft_alpha),
                    "threshold": threshold,
                    "ensemble_model_ids": member_ids,
                    "use_calibrated_temps": bool(request.use_calibrated_temps),
                },
            }

    def explain(self, request: ExplainInput):
        with self.exclusive():
            predictor = self.get_predictor(
                request.model_id,
                request.checkpoint_version,
                checkpoint_kind=request.checkpoint_kind,
                wise_ft_alpha=request.wise_ft_alpha,
            )
            started = perf_counter()
            image = _rgb(self.image(request.image_id)["path"])
            x = predictor.transform(image).unsqueeze(0).to(predictor.device)
            image.thumbnail((1000, 1000))
            maps = []
            if request.method == "occlusion":
                result = occlusion_sensitivity(predictor.model, x, target_class=request.target_class)
                heat = result["heatmap"]
                maps.append({"name": "가림 실험", "image": _overlay(image, heat, signed=True),
                             "min": float(heat.min()), "max": float(heat.max()), "signed": True})
                return {"maps": maps, "evaluations": result["evaluations"],
                        "checkpoint_version": self.checkpoint_version(),
                        "target_class": LABELS[request.target_class],
                        "timing": {'explain_ms': (perf_counter() - started) * 1000}}
            result = explain_image(predictor.model, x, target_class=request.target_class,
                                   device=predictor.device, include_layers=True)
            candidates = [(result.get("saliency_method") or "Saliency", result.get("saliency"))]
            candidates += list(result.get("extra_maps", {}).items())
            seen = set()
            for name, values in candidates[:8]:
                if values is not None and np.asarray(values).ndim == 2 and np.isfinite(values).all():
                    array = np.asarray(values, dtype=np.float32)
                    identity = (array.shape, array.tobytes())
                    if identity in seen:
                        continue
                    seen.add(identity)
                    title = {"token_gradcam": "Token Grad-CAM", "attention_rollout": "Attention Rollout"}.get(name, str(name).replace("_", " "))
                    maps.append({"name": title, "image": _overlay(image, array), "signed": False})
            response = {"maps": maps, "weight_maps": _weight_views(predictor, result),
                    "checkpoint_version": self.checkpoint_version(),
                    "layer_maps": _layer_views(image, result),
                    "target_class": LABELS[request.target_class]}
            response['timing'] = {'explain_ms': (perf_counter() - started) * 1000}
            return response


def create_app(*, runs_dir: Path = ROOT / "runs", images_dir: Path = ROOT / "images",
               device: str | None = None, frontend_dir: Path = ROOT / "web/dist",
               ngrok: NgrokSettings | None = None, host: str = "127.0.0.1", port: int = 8000,
               project_root: Path = ROOT) -> FastAPI:
    service = DemoService(Path(runs_dir), Path(images_dir), device, project_root=project_root)

    @asynccontextmanager
    async def lifespan(app):
        listener = None
        if ngrok and ngrok.enabled:
            listener = await asyncio.to_thread(start_tunnel, port, ngrok, host)
            app.state.public_url = listener.url()
            # Print after uvicorn's own "running on" lines so the URL is the last, biggest thing in the log.
            asyncio.get_running_loop().call_later(0.5, announce, app.state.public_url, f"http://{host}:{port}")
        try:
            yield
        finally:
            if listener is not None:
                await asyncio.to_thread(stop_tunnel, listener)
            service.temp.cleanup()

    app = FastAPI(title="RoadCls Demo", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.service = service
    app.state.public_url = None

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method in ("POST", "PUT", "DELETE"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "다른 사이트에서 보낸 요청은 허용하지 않습니다."}, status_code=403)
            length = request.headers.get("content-length")
            if length and (not length.isdigit() or int(length) > service.max_upload_bytes + 1024 * 1024):
                return JSONResponse({"detail": "업로드는 12MB 이하만 가능합니다."}, status_code=413)
            # Bound chunked bodies too, before multipart parsing spools files to disk.
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > service.max_upload_bytes + 1024 * 1024:
                    return JSONResponse({"detail": "업로드는 12MB 이하만 가능합니다."}, status_code=413)
                body.extend(chunk)
            request._body = bytes(body)  # Starlette's cached request replays this to the parser.
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    @app.get("/api/tunnel")
    def tunnel():
        return {"enabled": bool(ngrok and ngrok.enabled), "public_url": app.state.public_url}

    @app.get("/api/models")
    def models():
        model_list = service.models()
        return {"models": model_list, "presets": service.presets(model_list)}

    @app.get("/api/images")
    def images():
        gallery, notices = service.gallery()
        return {"images": [{k: v for k, v in item.items() if k != "path"} for item in gallery.values()],
                "warnings": notices}

    @app.get("/api/images/{image_id}")
    def image(image_id: str):
        source = _rgb(service.image(image_id)["path"])
        source.thumbnail((1600, 1600))
        return Response(_png(source), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/uploads")
    async def upload(file: UploadFile):
        try:
            body = await file.read(service.max_upload_bytes + 1)
            if len(body) > service.max_upload_bytes:
                raise HTTPException(413, "업로드는 12MB 이하만 가능합니다.")
            from starlette.concurrency import run_in_threadpool
            return await run_in_threadpool(service.upload, body, file.filename)
        finally:
            await file.close()

    @app.post("/api/infer")
    def infer(request: InferenceInput):
        try:
            return service.infer(request)
        except torch.OutOfMemoryError as exc:
            raise HTTPException(503, "GPU 메모리가 부족합니다. 다른 작업이 끝난 뒤 다시 시도하세요.") from exc

    @app.post("/api/explain")
    def explain(request: ExplainInput):
        try:
            return service.explain(request)
        except torch.OutOfMemoryError as exc:
            raise HTTPException(503, "XAI 실행 메모리가 부족합니다. 다른 작업이 끝난 뒤 다시 시도하세요.") from exc

    frontend_dir = Path(frontend_dir)
    if (frontend_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=frontend_dir / "assets"), name="assets")

    @app.get("/")
    def index():
        index_file = frontend_dir / "index.html"
        if not index_file.is_file():
            raise HTTPException(503, "web 폴더에서 npm install 후 npm run build를 실행하세요.")
        return FileResponse(index_file)

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve RoadCls React demo and inference API on one port.")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "images")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ngrok", action=argparse.BooleanOptionalAction, default=None,
                        help="ngrok HTTPS 터널을 연다 (기본: .env의 NGROK_ENABLED). 인증: NGROK_AUTHTOKEN")
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(runs_dir=args.runs_dir, images_dir=args.images_dir,
                          device=None if args.device == "auto" else args.device,
                          ngrok=NgrokSettings.load(args.ngrok), host=args.host, port=args.port),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
