"""Demo tests: samples file, the HTTP helper, and a headless render (no API server running)."""
import json
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

import app.demo as demo

FIELDS = {"company", "date", "address", "total"}


def test_samples_file_has_two_test_receipts():
    data = json.loads(Path("app/samples.json").read_text(encoding="utf-8"))
    assert len(data["samples"]) == 2
    for s in data["samples"]:
        assert s["text"].strip() and set(s["gold"]) == FIELDS


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def test_call_api_success_error_and_unreachable(monkeypatch):
    monkeypatch.setattr(demo.requests, "post", lambda *a, **k: _Resp(200, {"fields": {}}))
    assert demo.call_api("x", "http://api") == (True, {"fields": {}})

    monkeypatch.setattr(demo.requests, "post", lambda *a, **k: _Resp(502, {"detail": {"error": "e"}}))
    assert demo.call_api("x", "http://api") == (False, {"detail": {"error": "e"}})

    monkeypatch.setattr(demo.requests, "post", lambda *a, **k: _Resp(500, None))
    ok, msg = demo.call_api("x", "http://api")
    assert not ok and "HTTP 500" in msg

    def boom(*a, **k):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(demo.requests, "post", boom)
    ok, msg = demo.call_api("x", "http://api")
    assert not ok and "could not reach the API" in msg


def test_demo_renders_with_first_sample_and_shows_error_when_api_is_down(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # nothing listens there: connection refused
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app" / "demo.py"), default_timeout=30).run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 3
    assert at.text_area[0].value == demo.SAMPLES[0]["text"]
    at.button[0].click().run()
    assert not at.exception
    assert any("Extraction failed" in e.value for e in at.error)
