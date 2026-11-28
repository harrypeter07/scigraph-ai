import json

import httpx
import pytest
from ml.gemini_service import FLASH_MODELS, GeminiService, gemini_service

def test_gemini_service_initialization(monkeypatch):
    monkeypatch.setattr("dotenv.dotenv_values", lambda _: {})
    for name in ["GEMINI_API_KEY", "GEMINI_API_KEYS", *(f"GEMINI_API_KEY_{i}" for i in range(1, 10))]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    service = GeminiService()
    assert not service.is_available()
    assert service.model_name == FLASH_MODELS[0]

    monkeypatch.setenv("GEMINI_API_KEYS", "test-key-a,test-key-b,test-key-a")
    assert GeminiService()._keys == ["test-key-a", "test-key-b"]


def test_structured_requests_rotate_past_a_rate_limited_key(monkeypatch):
    service = GeminiService()
    service._models = FLASH_MODELS
    service._keys = ["fixture-rate-limited", "fixture-available"]
    requests = []

    def reply(request):
        key = request.headers["x-goog-api-key"]
        requests.append(key)
        assert "key" not in request.url.params
        if key == "fixture-rate-limited":
            return httpx.Response(429)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": '{"status":"ok"}'}]}}],
        })

    client = httpx.Client
    monkeypatch.setattr("ml.gemini_service.httpx.Client",
                        lambda **kwargs: client(transport=httpx.MockTransport(reply), **kwargs))
    assert service.generate_json("test") == {"status": "ok"}
    assert service.generate_json("test again") == {"status": "ok"}
    assert requests == ["fixture-rate-limited", "fixture-available", "fixture-available"]


@pytest.mark.parametrize("primary_failure", [429, 503])
def test_model_failover_reuses_key_and_preserves_pdf_and_schema(monkeypatch, primary_failure):
    service = GeminiService()
    service._models = FLASH_MODELS
    service._keys = ["fixture-key"]
    requests = []
    schema = {"type": "object"}

    def reply(request):
        model = request.url.path.rsplit("/", 1)[1].split(":")[0]
        requests.append(model)
        payload = json.loads(request.content)
        assert request.headers["x-goog-api-key"] == "fixture-key"
        assert payload["contents"][0]["parts"][1]["inlineData"]["data"] == "cGRm"
        assert payload["generationConfig"]["responseJsonSchema"] == schema
        if model == FLASH_MODELS[0]:
            return httpx.Response(primary_failure)
        if model == FLASH_MODELS[1]:
            return httpx.Response(404)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"status":"ok"}'}]}}]})

    client = httpx.Client
    monkeypatch.setattr("ml.gemini_service.httpx.Client",
                        lambda **kwargs: client(transport=httpx.MockTransport(reply), **kwargs))
    assert service.generate_json("test", schema, "cGRm") == {"status": "ok"}
    assert service.generate_json("test again", schema, "cGRm") == {"status": "ok"}
    assert requests == [*FLASH_MODELS, FLASH_MODELS[-1]]


def test_provider_content_block_does_not_trigger_fallback(monkeypatch):
    service = GeminiService()
    service._models = FLASH_MODELS
    service._keys = ["fixture-key"]
    requests = []

    def reply(request):
        requests.append(request.url.path)
        return httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY"}]})

    client = httpx.Client
    monkeypatch.setattr("ml.gemini_service.httpx.Client",
                        lambda **kwargs: client(transport=httpx.MockTransport(reply), **kwargs))
    with pytest.raises(RuntimeError, match="blocked the response"):
        service.generate_json("test")
    assert len(requests) == 1

def test_gemini_fallback_prediction():
    m1_sample = {
        "predicted_tier": "Low",
        "predicted_impact_class": 0,
        "predicted_impact_label": "Low (<50th)",
        "calibrated_probabilities": {"Low": 0.8, "Medium": 0.15, "High": 0.05},
        "predicted_future_citations_5y": 4.0
    }
    fallback = gemini_service._fallback_prediction(m1_sample, reason="Testing fallback")
    assert fallback["mode"] == "M"
    assert fallback["predicted_impact_class"] == 0
    assert "Testing fallback" in fallback["gemini_reasoning"]

def test_gemini_parse_json():
    sample_json = '''```json
    {
        "predicted_tier": "High",
        "predicted_impact_class": 2,
        "predicted_impact_label": "High (>=90th)",
        "predicted_future_citations": 125.0,
        "probabilities": {
            "Low": 0.05,
            "Medium": 0.15,
            "High": 0.80
        },
        "confidence": 0.92,
        "gemini_reasoning": "High venue prestige and rapid early citation velocity."
    }
    ```'''
    parsed = gemini_service._parse_gemini_json(sample_json)
    assert parsed is not None
    assert parsed["predicted_tier"] == "High"
    assert parsed["predicted_impact_class"] == 2
    assert parsed["calibrated_probabilities"]["High"] == 0.8
    assert "venue prestige" in parsed["gemini_reasoning"]
