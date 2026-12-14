"""Web demo contracts: real checkpoint inference and untrusted image inputs."""
import io
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def demo(tmp_path):
    from roadcls.model import vit_tiny_smoke
    from roadcls.demo import create_app

    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (48, 32), (100, 120, 140)).save(images / "road.jpg")
    (images / "labels.json").write_text(json.dumps({"road.jpg": "pothole"}))
    runs = tmp_path / "runs"
    for name, bias in (("normal_run", [4., -4.]), ("pothole_run", [-4., 4.])):
        folder = runs / name
        folder.mkdir(parents=True)
        model = vit_tiny_smoke(image_size=32)
        with torch.no_grad():
            model.model.classifier.weight.zero_()
            model.model.classifier.bias.copy_(torch.tensor(bias))
        torch.save({"model_state_dict": model.state_dict(),
                    "model_spec": {"arch": "vit_tiny_smoke", "image_size": 32},
                    "classes": ("normal", "pothole"),
                    "preprocess": {"image_size": 32, "mean": [.5]*3, "std": [.5]*3},
                    "threshold": .5}, folder / "best.pth")
        (folder / "config.json").write_text(json.dumps({"experiment_key": name,
            "model_spec": {"arch": "vit_tiny_smoke"}}))
    (runs / "unfinished").mkdir()
    with TestClient(create_app(runs_dir=runs, images_dir=images, device="cpu")) as client:
        yield client


def test_model_selection_uses_selected_best_checkpoint(demo):
    models = demo.get("/api/models").json()["models"]
    assert {m["id"] for m in models} == {"normal_run", "pothole_run"}
    image = demo.get("/api/images").json()["images"][0]
    assert image["label"] == "pothole"
    for model_id, expected in (("normal_run", "normal"), ("pothole_run", "pothole")):
        response = demo.post("/api/infer", json={"model_id": model_id, "image_id": image["id"]})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["pred_class"] == expected
        assert result["ground_truth"] == "pothole"
        assert sum(result["probabilities"].values()) == pytest.approx(1)
        assert result["annotated_image"].startswith("data:image/png;base64,")
        assert result['timing']['inference_ms'] >= 0
        assert result['timing']['total_ms'] >= result['timing']['inference_ms']


def test_upload_is_validated_and_never_takes_filename_as_path(demo):
    buf = io.BytesIO()
    Image.new("RGB", (12, 15)).save(buf, format="PNG")
    result = demo.post("/api/uploads", files={"file": ("../../best.pth", buf.getvalue(), "image/png")})
    assert result.status_code == 200
    image = result.json()
    assert image["label"] is None
    assert demo.get(image["url"]).status_code == 200
    bad = demo.post("/api/uploads", files={"file": ("road.png", b"not an image", "image/png")})
    assert bad.status_code == 415


def test_no_arbitrary_model_or_image_paths(demo):
    for body in ({"model_id": "../outside", "image_id": "missing"},
                 {"model_id": "normal_run", "image_id": "../../secret"}):
        assert demo.post("/api/infer", json=body).status_code == 404
    assert demo.get("/api/images/unknown").status_code == 404


def test_cross_origin_mutations_rejected(demo):
    assert demo.post("/api/infer", headers={"Origin": "https://evil.example"},
                     json={"model_id": "normal_run", "image_id": "no"}).status_code == 403


def test_native_xai_and_occlusion_integrated(demo):
    image_id = demo.get("/api/images").json()["images"][0]["id"]
    for method in ("native", "occlusion"):
        response = demo.post("/api/explain", json={"model_id": "pothole_run", "image_id": image_id,
                                                  "method": method, "target_class": 1})
        assert response.status_code == 200, response.text
        assert response.json()["maps"]
        assert response.json()["maps"][0]["image"].startswith("data:image/png;base64,")


def test_native_xai_exposes_actual_model_weights_separately(demo):
    image_id = demo.get('/api/images').json()['images'][0]['id']
    response = demo.post('/api/explain', json={'model_id': 'pothole_run', 'image_id': image_id})
    assert response.status_code == 200
    weights = response.json()['weight_maps']
    kinds = {item['kind'] for item in weights}
    assert {'input_filters', 'classifier_weights'} <= kinds
    classifier = next(item for item in weights if item['kind'] == 'classifier_weights')
    # The fixture deliberately zeros the actual final classifier weights.
    assert classifier['shape'][0] == 2
    assert classifier['min'] == classifier['max'] == 0
    assert classifier['rows'] == ['normal', 'pothole']
    assert all(item['image'].startswith('data:image/png;base64,') for item in weights)


def test_layer_flow_contains_real_transformer_blocks(demo):
    from roadcls.xai import explain_image
    from roadcls.model import vit_tiny_smoke
    model = vit_tiny_smoke(image_size=32).eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        before = model(x).clone()
    hooks = {name: len(m._forward_hooks) for name, m in model.named_modules()}
    result = explain_image(model, x, include_layers=True)
    assert len(result['internal_maps']['layer_activations']) == 2
    assert len(result['internal_maps']['layer_attentions']) == 2
    assert all(value.shape == (2, 2) for value in result['internal_maps']['layer_attentions'].values())
    assert {name: len(m._forward_hooks) for name, m in model.named_modules()} == hooks
    with torch.no_grad():
        assert torch.allclose(before, model(x), atol=1e-6)
    image_id = demo.get('/api/images').json()['images'][0]['id']
    response = demo.post('/api/explain', json={'model_id':'pothole_run', 'image_id':image_id})
    data = response.json()
    assert {item['kind'] for item in data['layer_maps']} == {'activation', 'attention'}
    assert all(item['image'].startswith('data:image/png;base64,') for item in data['layer_maps'])
    assert data['timing']['explain_ms'] >= 0


def test_explanations_keep_the_prediction_checkpoint_version(demo):
    service = demo.app.state.service
    image_id = demo.get('/api/images').json()['images'][0]['id']
    body = {'model_id':'normal_run','image_id':image_id}
    first = demo.post('/api/infer',json=body).json()
    version = first['checkpoint_version']
    path = service.runs_dir / 'normal_run/best.pth'
    payload = torch.load(path,weights_only=False)
    payload['model_state_dict']['model.classifier.bias'] = torch.tensor([-4.,4.])
    torch.save(payload,path)
    # An in-progress result keeps its loaded snapshot even if training saves a new best.
    explanation = demo.post('/api/explain',json={**body,'checkpoint_version':version})
    assert explanation.status_code == 200
    assert explanation.json()['checkpoint_version'] == version
    second = demo.post('/api/infer',json=body).json()
    assert second['pred_class'] == 'pothole'
    assert second['checkpoint_version'] != version
    # Never silently explain a new version as if it was the previous prediction.
    assert demo.post('/api/explain',json={**body,'checkpoint_version':version}).status_code == 409


def test_empty_catalog_and_bad_labels_are_visible(tmp_path):
    from roadcls.demo import create_app
    images = tmp_path / "images"
    images.mkdir()
    (images / "labels.json").write_text("invalid json")
    with TestClient(create_app(runs_dir=tmp_path / "runs", images_dir=images)) as client:
        assert client.get("/api/models").json()["models"] == []
        assert client.get("/api/images").json()["warnings"]
        assert client.get("/api/unknown").status_code == 404


def test_upload_limit_and_inference_busy(demo):
    demo.app.state.service.max_upload_bytes = 5
    assert demo.post("/api/uploads", files={"file": ("x.png", b"123456", "image/png")}).status_code == 413
    lock = demo.app.state.service.lock
    lock.acquire()
    try:
        assert demo.post("/api/infer", json={"model_id": "normal_run", "image_id": "any"}).status_code == 409
    finally:
        lock.release()


def test_streaming_request_without_content_length_is_bounded(demo):
    demo.app.state.service.max_upload_bytes = 5
    response = demo.post('/api/uploads', content=iter([b'x' * (1024 * 1024), b'y' * 10]),
                         headers={'Content-Type': 'application/octet-stream'})
    assert response.status_code == 413


def test_tunnel_endpoint_reports_disabled_without_ngrok(demo):
    assert demo.get("/api/tunnel").json() == {"enabled": False, "public_url": None}


def test_ngrok_settings_env_overrides_dotenv_and_flag_overrides_both(tmp_path, monkeypatch):
    from roadcls.tunnel import NgrokSettings

    (tmp_path / ".env").write_text(
        "NGROK_ENABLED=true\nNGROK_AUTHTOKEN='from-dotenv'\nNGROK_DOMAIN=demo.ngrok-free.app\n", encoding="utf-8")
    for name in ("NGROK_ENABLED", "NGROK_AUTHTOKEN", "NGROK_DOMAIN"):
        monkeypatch.delenv(name, raising=False)
    settings = NgrokSettings.load(project_root=tmp_path)
    assert (settings.enabled, settings.authtoken, settings.domain) == (True, "from-dotenv", "demo.ngrok-free.app")
    monkeypatch.setenv("NGROK_AUTHTOKEN", "from-env")
    assert NgrokSettings.load(project_root=tmp_path).authtoken == "from-env"
    assert NgrokSettings.load(False, project_root=tmp_path).enabled is False


def test_tunnel_opens_on_startup_and_url_is_served_and_announced(tmp_path, monkeypatch, capsys):
    import roadcls.demo as demo_module
    from roadcls.tunnel import NgrokSettings

    class FakeListener:
        closed = False

        def url(self):
            return "https://fake-tunnel.ngrok-free.app"

        def close(self):
            FakeListener.closed = True

    opened = []
    monkeypatch.setattr(demo_module, "start_tunnel", lambda port, s, host: opened.append((port, host)) or FakeListener())
    monkeypatch.setattr(demo_module, "announce", lambda url, local: print(f"ANNOUNCED {url} {local}"))
    images = tmp_path / "images"
    images.mkdir()
    app = demo_module.create_app(runs_dir=tmp_path / "runs", images_dir=images, device="cpu",
                                 ngrok=NgrokSettings(enabled=True, authtoken="x"), port=8123)
    import time
    with TestClient(app) as client:
        assert client.get("/api/tunnel").json() == {"enabled": True, "public_url": "https://fake-tunnel.ngrok-free.app"}
        time.sleep(0.8)
        client.get("/api/tunnel")  # let the event loop run the delayed announcement
    assert opened == [(8123, "127.0.0.1")]
    assert FakeListener.closed
    assert "ANNOUNCED https://fake-tunnel.ngrok-free.app http://127.0.0.1:8123" in capsys.readouterr().out


def test_banner_shows_url_and_keeps_frame_aligned_with_korean_text():
    from roadcls.tunnel import _width, banner

    text = banner("https://abc.ngrok-free.app", "http://127.0.0.1:8000", width=120)
    rows = [row for row in text.splitlines() if row]
    assert any("https://abc.ngrok-free.app" in row for row in rows)
    assert len({_width(row) for row in rows}) == 1


def test_start_tunnel_requires_authtoken():
    from roadcls.tunnel import NgrokSettings, start_tunnel

    with pytest.raises(RuntimeError, match="NGROK_AUTHTOKEN"):
        start_tunnel(8000, NgrokSettings(enabled=True))


def test_stop_tunnel_awaits_async_close():
    from roadcls.tunnel import stop_tunnel

    state = {"closed": False}

    class AsyncListener:
        def url(self):
            return "https://async.ngrok-free.app"

        async def close(self):
            state["closed"] = True

    stop_tunnel(AsyncListener())
    assert state["closed"] is True


def test_phase2_temperature_tta_wise_ft_and_ensemble(demo):
    image_id = demo.get("/api/images").json()["images"][0]["id"]

    # 1. Temperature scaling softens extreme logits while exposing raw_probabilities
    raw = demo.post("/api/infer", json={"model_id": "pothole_run", "image_id": image_id}).json()
    cal = demo.post("/api/infer", json={"model_id": "pothole_run", "image_id": image_id, "temperature": 4.0}).json()
    assert cal["probabilities"]["pothole"] < raw["probabilities"]["pothole"]
    assert cal["raw_probabilities"]["pothole"] == pytest.approx(raw["probabilities"]["pothole"], abs=1e-4)
    assert cal["applied_options"]["temperature"] == pytest.approx(4.0)

    # 2. 4-View TTA (mean & hybrid) returns all 4 view probabilities
    for mode in ("mean", "hybrid"):
        res = demo.post("/api/infer", json={
            "model_id": "pothole_run", "image_id": image_id, "temperature": 2.0, "tta_mode": mode,
        })
        assert res.status_code == 200, res.text
        body = res.json()
        assert set(body["tta_views"].keys()) == {"full", "hflip", "road_square", "center_zoom"}
        assert body["applied_options"]["tta_mode"] == mode

    # 3. WiSE-FT interpolation updates checkpoint_version and keeps XAI working on the blended model
    wise = demo.post("/api/infer", json={
        "model_id": "pothole_run", "image_id": image_id, "wise_ft_alpha": 0.7,
    })
    assert wise.status_code == 200, wise.text
    w_body = wise.json()
    assert w_body["applied_options"]["wise_ft_alpha"] == pytest.approx(0.7)
    assert ":0.7000" in w_body["checkpoint_version"]
    xai = demo.post("/api/explain", json={
        "model_id": "pothole_run", "image_id": image_id,
        "checkpoint_version": w_body["checkpoint_version"], "wise_ft_alpha": 0.7,
    })
    assert xai.status_code == 200, xai.text
    assert xai.json()["maps"]

    # 4. Heterogeneous Ensemble averages calibrated logits across normal_run (-4/+4 opposite) -> ~0.5
    ens = demo.post("/api/infer", json={
        "model_id": "pothole_run",
        "image_id": image_id,
        "ensemble_model_ids": ["pothole_run", "normal_run"],
        "temperature": 2.0,
        "use_calibrated_temps": False,
    })
    assert ens.status_code == 200, ens.text
    e_body = ens.json()
    assert len(e_body["member_predictions"]) == 2
    assert e_body["member_predictions"][0]["model_id"] == "pothole_run"
    assert e_body["probabilities"]["pothole"] == pytest.approx(0.5, abs=0.05)
    # Primary member stays hot in cache for immediate XAI
    ens_xai = demo.post("/api/explain", json={
        "model_id": e_body["model_id"], "image_id": image_id,
        "checkpoint_version": e_body["checkpoint_version"],
    })
    assert ens_xai.status_code == 200, ens_xai.text
