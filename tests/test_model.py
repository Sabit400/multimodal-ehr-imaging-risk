import base64
import io

import numpy as np
import torch
from fastapi.testclient import TestClient
from generate_data import generate_image
from model import MultimodalRiskModel
from PIL import Image


def test_fusion_model_uses_both_inputs():
    torch.manual_seed(0)
    model = MultimodalRiskModel(ehr_input_dim=8).eval()
    ehr, img = torch.rand(4, 8), torch.rand(4, 1, 64, 64)
    out = model(ehr, img)
    assert out.shape == (4, 2)
    assert not torch.equal(out, model(torch.zeros_like(ehr), img))
    assert not torch.equal(out, model(ehr, torch.zeros_like(img)))


def test_api_returns_prediction_and_explanations():
    import app

    buf = io.BytesIO()
    Image.fromarray(generate_image(np.random.default_rng(0), 0.8)).save(buf, "PNG")
    payload = {
        "age": 70, "heart_rate": 100, "resp_rate": 24, "spo2": 90,
        "temperature": 38, "wbc_count": 12, "crp": 40, "comorbidity_score": 2,
        "image_base64": base64.b64encode(buf.getvalue()).decode(),
    }
    response = TestClient(app.app).post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert len(body["ehr_feature_contributions"]) == 8
    assert body["gradcam_overlay_base64_png"]
