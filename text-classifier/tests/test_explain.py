import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import explain


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        # embedding model listed first: it must be skipped
        self._send({"models": [{"name": "nomic-embed-text:latest"}, {"name": "fake-chat:1b"}]})

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(n))
        assert req["model"] == "fake-chat:1b" and req["stream"] is False
        self._send({"message": {"content": "<think>hmm</think>It looks like space news."}})


@pytest.fixture
def fake_ollama(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(explain, "OLLAMA_URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    yield
    srv.shutdown()


def test_ollama_used_when_no_key(fake_ollama, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text, source = explain.explain_prediction("NASA rocket", "sci.space", 0.9, ["nasa"])
    assert text == "It looks like space news."
    assert source == "ollama:fake-chat:1b"


def test_falls_back_to_ollama_when_claude_fails(fake_ollama, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    monkeypatch.setattr(explain, "_claude", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("billing")))
    _, source = explain.explain_prediction("NASA rocket", "sci.space", 0.9, ["nasa"])
    assert source.startswith("ollama:")


def test_forced_claude_without_key_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("EXPLAIN_BACKEND", "claude")
    with pytest.raises(RuntimeError):
        explain.explain_prediction("x y z", "sci.space", 0.9, [])


def test_ollama_unreachable_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(explain, "OLLAMA_URL", "http://127.0.0.1:1")
    with pytest.raises(Exception):
        explain.explain_prediction("x y z", "sci.space", 0.9, [])
