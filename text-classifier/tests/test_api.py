from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
SPACE = "NASA launched a new rocket to orbit the moon"


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_space():
    r = client.post("/predict", json={"text": SPACE})
    assert r.status_code == 200
    assert r.json()["label"] == "sci.space"


def test_predict_has_no_explanation_by_default():
    body = client.post("/predict", json={"text": SPACE}).json()
    assert body["explanation"] is None and body["top_terms"] is None


def test_empty_text_rejected():
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_explain_returns_terms_and_text(monkeypatch):
    monkeypatch.setattr("app.main.explain_prediction", lambda *a, **k: ("stub explanation", "stub:model"))
    body = client.post("/predict", json={"text": SPACE, "explain": True}).json()
    assert body["explanation"] == "stub explanation"
    assert body["explanation_source"] == "stub:model"
    assert body["top_terms"]


def test_explain_failure_still_returns_label(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no network")

    monkeypatch.setattr("app.main.explain_prediction", boom)
    r = client.post("/predict", json={"text": SPACE, "explain": True})
    body = r.json()
    assert r.status_code == 200
    assert body["label"] == "sci.space"
    assert body["explanation"] is None and body["explanation_error"]


def test_explain_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("app.explain.OLLAMA_URL", "http://127.0.0.1:1")  # nothing listens here
    body = client.post("/predict", json={"text": SPACE, "explain": True}).json()
    assert body["label"] == "sci.space" and body["explanation_error"]
