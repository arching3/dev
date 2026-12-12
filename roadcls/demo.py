"""Local FastAPI demo. Only configured runs and image catalogs are exposed."""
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

from roadcls.predict import load_predictor
from roadcls.xai import explain_image
from roadcls.occlusion import occlusion_sensitivity
from roadcls.tunnel import NgrokSettings, announce, start_tunnel, stop_tunnel

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LABELS = ("normal", "pothole")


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


class ExplainInput(InferenceInput):
    method: Literal["native", "occlusion"] = "native"
    target_class: Literal[0, 1] = 1
    checkpoint_version: str | None = Field(default=None, max_length=100)


class DemoService:
    def __init__(self, runs_dir: Path, images_dir: Path, device: str | None):
        self.runs_dir, self.images_dir = runs_dir.resolve(), images_dir.resolve()
        self.device = device
        self.lock = threading.Lock()
        self.temp = tempfile.TemporaryDirectory(prefix="roadcls-demo-")
        self.uploads: OrderedDict[str, dict] = OrderedDict()
        self.upload_lock = threading.Lock()
        self.max_upload_bytes = 12 * 1024 * 1024
        self.predictor = None
        self.fingerprint = None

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
            result.append({"id": folder.name, "name": config.get("experiment_key", folder.name),
                           "arch": config.get("model_spec", {}).get("arch"),
                           "updated_at": checkpoint.stat().st_mtime})
        return result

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

    def get_predictor(self, model_id, checkpoint_version=None):
        available = {m["id"] for m in self.models()}
        if model_id not in available:
            raise HTTPException(404, "모델을 찾을 수 없습니다. 목록을 새로고침하세요.")
        path = self.runs_dir / model_id / "best.pth"
        if checkpoint_version is not None:
            if (self.predictor is not None and self.fingerprint[0] == str(path)
                    and checkpoint_version == self.checkpoint_version()):
                return self.predictor
            raise HTTPException(409, '모델 버전이 변경되었습니다. 이미지를 다시 추론하세요.')
        stat = path.stat()
        fingerprint = (str(path), stat.st_mtime_ns, stat.st_size)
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
            except Exception as exc:
                raise HTTPException(422, "best.pth를 불러올 수 없습니다. 체크포인트와 모델 구성을 확인하세요.") from exc
            self.predictor, self.fingerprint = predictor, fingerprint
        return self.predictor

    def checkpoint_version(self):
        return f'{self.fingerprint[1]}:{self.fingerprint[2]}'

    def infer(self, request):
        with self.exclusive():
            started = perf_counter()
            predictor = self.get_predictor(request.model_id)
            item = self.image(request.image_id)
            image = _rgb(item["path"])
            tensor = predictor.transform(image).unsqueeze(0).to(predictor.device)
            if predictor.device.type == 'cuda':
                torch.cuda.synchronize(predictor.device)
            inference_started = perf_counter()
            with torch.inference_mode():
                probs = torch.softmax(predictor.model(tensor).float(), dim=1)[0].cpu().tolist()
            if predictor.device.type == 'cuda':
                torch.cuda.synchronize(predictor.device)
            inference_ms = (perf_counter() - inference_started) * 1000
            label = "pothole" if probs[1] >= predictor.threshold else "normal"
            annotated = image.copy()
            annotated.thumbnail((1600, 1600))
            draw = ImageDraw.Draw(annotated)
            text = f"{label}  {probs[LABELS.index(label)]:.1%}"
            draw.rectangle((0, 0, min(annotated.width, 320), 34), fill="#152f39")
            draw.text((10, 10), text, fill="white")
            response = {"model_id": request.model_id, "image_id": request.image_id,
                    "checkpoint_version": self.checkpoint_version(),
                    "pred_class": label, "ground_truth": item["label"],
                    "probabilities": dict(zip(LABELS, probs)),
                    "annotated_image": _data_url(annotated),
                    "input_size": predictor.metadata["preprocess"]["image_size"]}
            response['timing'] = {'inference_ms': inference_ms, 'total_ms': (perf_counter() - started) * 1000}
            return response

    def explain(self, request):
        with self.exclusive():
            predictor = self.get_predictor(request.model_id, request.checkpoint_version)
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
               ngrok: NgrokSettings | None = None, host: str = "127.0.0.1", port: int = 8000) -> FastAPI:
    service = DemoService(Path(runs_dir), Path(images_dir), device)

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
        return {"models": service.models()}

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
