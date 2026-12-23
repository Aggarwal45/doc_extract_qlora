"""API tests with a fake extractor: no torch, no model weights, no server process."""
import json

import pytest
from fastapi.testclient import TestClient

from app.api import Extractor, InvalidModelOutput, create_app, postprocess

GOOD = json.dumps({"company": "ABC SDN BHD", "date": "12 MAR 2018", "address": "1 JALAN X, 81100 JOHOR",
                   "total": "RM 15.40"})


def fake(raw_output, finish_reason="stop"):
    calls = []

    def extractor(text):
        calls.append(text)
        return {"raw_output": raw_output, "prompt_truncated": False, "new_tokens": 42,
                "finish_reason": finish_reason, "latency_s": 0.01}
    extractor.calls = calls
    return extractor


def test_postprocess_normalises_date_and_total_and_keeps_raw():
    out = postprocess(GOOD)
    assert out["fields"] == {"company": "ABC SDN BHD", "date": "2018-03-12", "address": "1 JALAN X, 81100 JOHOR",
                             "total": "15.40"}
    assert out["raw"]["date"] == "12 MAR 2018" and out["raw"]["total"] == "RM 15.40"
    assert out["warnings"] == []


def test_postprocess_accepts_markdown_fence():
    assert postprocess(f"```json\n{GOOD}\n```")["fields"]["total"] == "15.40"


@pytest.mark.parametrize("bad", ["not json", '{"company": "ABC"', '["a", "b"]', ""])
def test_postprocess_rejects_non_object(bad):
    with pytest.raises(InvalidModelOutput):
        postprocess(bad)


def test_postprocess_missing_field_and_unparseable_values():
    out = postprocess(json.dumps({"company": "ABC", "date": "sometime", "address": "", "total": "N/A", "x": 1}))
    assert out["fields"]["date"] is None and out["raw"]["date"] == "sometime"
    assert out["fields"]["total"] is None and out["raw"]["total"] == "N/A"
    assert out["fields"]["address"] is None
    joined = " ".join(out["warnings"])
    assert "address: missing" in joined and "date: could not normalise" in joined
    assert "total: could not normalise" in joined and "unexpected keys: x" in joined


def test_extract_endpoint_success():
    ex = fake(GOOD)
    with TestClient(create_app(extractor=ex)) as client:
        r = client.post("/extract", json={"text": "ABC SDN BHD\nTOTAL RM 15.40"})
    assert r.status_code == 200
    body = r.json()
    assert body["fields"]["date"] == "2018-03-12" and body["raw"]["total"] == "RM 15.40"
    assert body["new_tokens"] == 42 and body["prompt_truncated"] is False
    assert ex.calls == ["ABC SDN BHD\nTOTAL RM 15.40"]


def test_extract_endpoint_invalid_model_output_is_502_with_raw_output():
    with TestClient(create_app(extractor=fake('{"company": "AB', finish_reason="length"))) as client:
        r = client.post("/extract", json={"text": "receipt"})
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert detail["error"] == "model_output_not_valid_json"
    assert detail["raw_output"] == '{"company": "AB' and detail["finish_reason"] == "length"


def test_extract_endpoint_rejects_empty_or_missing_text():
    with TestClient(create_app(extractor=fake(GOOD))) as client:
        assert client.post("/extract", json={"text": ""}).status_code == 422
        assert client.post("/extract", json={}).status_code == 422
        assert client.post("/extract", json={"text": "x" * 20_001}).status_code == 422


def test_health():
    with TestClient(create_app(extractor=fake(GOOD))) as client:
        assert client.get("/health").json()["status"] == "ok"


def test_startup_without_adapter_path_fails_clearly(monkeypatch):
    monkeypatch.delenv("ADAPTER_PATH", raising=False)
    with pytest.raises(RuntimeError, match="ADAPTER_PATH"):
        with TestClient(create_app()):
            pass


def test_extractor_rejects_bad_adapter_path_and_dtype(tmp_path):
    with pytest.raises(RuntimeError, match="adapter_config.json"):
        Extractor(str(tmp_path))
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="DTYPE"):
        Extractor(str(tmp_path), dtype="int4")
