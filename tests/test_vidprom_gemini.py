"""Unit checks for the standard Gemini VidProM pairwise judge."""

import json

import pytest

from visual_rl.evaluation.vidprom_gemini_client import DIMENSIONS, GeminiClient, parse_response


def _sample_verdict() -> dict[str, object]:
    cand = {}
    for d in DIMENSIONS:
        cand[d] = 4
        cand[d + "_evidence"] = "Consistent across frames."
    return {
        "candidates": {"A": cand, "B": dict(cand)},
        "persistent_observations": [],
        "verdict": "equivalent",
        "confidence": "medium",
        "reason": "No material difference.",
    }


def test_parse_response_accepts_standard_gemini_payload():
    payload = _sample_verdict()
    raw = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"thought": True, "text": "internal notes"},
                        {"text": json.dumps(payload)},
                    ]
                },
            }
        ]
    }
    assert parse_response(raw) == payload


def test_parse_response_rejects_truncated_candidate():
    raw = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}]}
    with pytest.raises(ValueError, match="truncated"):
        parse_response(raw)


def test_gemini_client_formats_model_endpoint(monkeypatch):
    captured = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps({"candidates": []}).encode()

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["key"] = req.get_header("X-goog-api-key")
        return _FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = GeminiClient("secret-key", "https://example.invalid")
    assert client.generate_content("gemini-2.5-pro", {"contents": []}) == {"candidates": []}
    assert captured["url"] == "https://example.invalid/v1beta/models/gemini-2.5-pro:generateContent"
    assert captured["key"] == "secret-key"
