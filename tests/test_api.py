
import pytest
from fastapi.testclient import TestClient

from src.inference import MAX_BATCH, MAX_CHARS


@pytest.fixture(scope="module")
def client():
    from src.api import app
    with TestClient(app) as c:
        yield c


def test_root(client):
    d = client.get("/").json()
    assert d["service"] == "Emotweeonal Emotion API"
    assert "disclaimer" in d and "POST /predict" in d["endpoints"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_model_info(client):
    d = client.get("/model-info").json()
    assert d["version"] and d["labels"] and "metrics" in d and "disclaimer" in d


def test_predict_ok(client):
    r = client.post("/predict", json={"text": "gue kesel sama dosen"})
    assert r.status_code == 200
    d = r.json()
    assert d["emotion"] == "anger" and d["emotion_id"] == "marah"


def test_predict_kosong_400(client):
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_input"


def test_predict_terlalu_panjang(client):
    r = client.post("/predict", json={"text": "a" * (MAX_CHARS + 50)})
    assert r.status_code in (400, 422)
    assert "error" in r.json()


def test_predict_field_hilang_422(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422 and r.json()["error"]["type"] == "validation_error"


def test_batch_ok(client):
    r = client.post("/predict/batch", json={"texts": ["aku senang", "aku takut"]})
    assert r.status_code == 200 and r.json()["n"] == 2


def test_batch_terlalu_banyak(client):
    r = client.post("/predict/batch", json={"texts": ["aku senang"] * (MAX_BATCH + 1)})
    assert r.status_code in (400, 422)


def test_model_indobert_503_kalau_checkpoint_tidak_ada(client):
    r = client.post("/predict", json={"text": "gue kesel sama dosen", "model": "indobert"})
    if client.get("/model-info").json()["available_models"]["indobert"]:
        assert r.status_code == 200 and "model" in r.json()
    else:
        assert r.status_code == 503
        assert r.json()["error"]["type"] == "model_unavailable"


def test_model_tidak_dikenal_422(client):
    r = client.post("/predict", json={"text": "halo", "model": "gpt5"})
    assert r.status_code == 422


def test_metrics(client):
    d = client.get("/metrics").json()
    assert d["n_requests"] >= 1 and "emotion_distribution" in d
