from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_space():
    r = client.post("/predict", json={"text": "NASA launched a new rocket to orbit the moon"})
    assert r.status_code == 200
    assert r.json()["label"] == "sci.space"


def test_empty_text_rejected():
    assert client.post("/predict", json={"text": ""}).status_code == 422
