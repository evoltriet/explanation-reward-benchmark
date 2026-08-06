from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message

import pytest

from explanation_reward_benchmark.cache import ResponseCache
from explanation_reward_benchmark.providers import (
    BudgetExceededError,
    CachingProvider,
    OpenRouterProvider,
)
from explanation_reward_benchmark.reports import summarize_operations
from explanation_reward_benchmark.schemas import ModelRequest, ModelResponse

CATALOG = {
    "data": [
        {
            "id": "anthropic/generator",
            "pricing": {"prompt": "0.000002", "completion": "0.000010"},
            "supported_parameters": ["max_tokens", "reasoning"],
            "reasoning": {"default_enabled": True},
        },
        {
            "id": "google/judge",
            "pricing": {"prompt": "0.0000003", "completion": "0.0000025"},
            "supported_parameters": [
                "max_tokens",
                "reasoning",
                "response_format",
                "seed",
                "temperature",
            ],
            "reasoning": {
                "mandatory": True,
                "default_effort": "minimal",
                "supported_efforts": ["minimal"],
            },
        },
    ]
}


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def request(model: str, *, role: str = "generator") -> ModelRequest:
    return ModelRequest(
        role=role,
        operation="generate" if role == "generator" else "judge",
        prompt="Explain this packet.",
        model=model,
        model_family="family",
        temperature=0.7,
        seed=20260805,
        response_format="json" if role == "judge" else "text",
        max_output_tokens=420 if role == "generator" else 256,
        reasoning_effort="none" if role == "generator" else "minimal",
    )


def test_openrouter_parses_exact_usage_and_omits_unsupported_seed() -> None:
    sent: list[dict] = []

    def opener(http_request, **_kwargs):
        sent.append(json.loads(http_request.data))
        return FakeResponse(
            {
                "id": "call-1",
                "model": "anthropic/generator",
                "provider": "Anthropic",
                "choices": [
                    {
                        "message": {"content": "A bounded explanation."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 111,
                    "completion_tokens": 22,
                    "cost": 0.000442,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                    "prompt_tokens_details": {"cached_tokens": 7},
                },
            }
        )

    provider = OpenRouterProvider(
        api_key="test",
        catalog_payload=CATALOG,
        opener=opener,
    )
    response = provider.complete(request("anthropic/generator"))
    assert sent[0]["max_tokens"] == 420
    assert sent[0]["reasoning"] == {"enabled": False, "exclude": True}
    assert "seed" not in sent[0]
    assert response.seed_supported is False
    assert response.cost_usd == pytest.approx(0.000442)
    assert response.reasoning_tokens == 3
    assert response.cached_tokens == 7
    assert response.upstream_provider == "Anthropic"
    assert response.request_id == "call-1"
    assert response.finish_reason == "stop"


def test_openrouter_enforces_json_output_cap_and_mandatory_minimal_reasoning() -> None:
    provider = OpenRouterProvider(api_key="test", catalog_payload=CATALOG)
    capability = provider.capability("google/judge")
    body, applied = provider._request_body(request("google/judge", role="judge"), capability)
    assert body["max_tokens"] == 256
    assert body["response_format"] == {"type": "json_object"}
    assert body["reasoning"] == {"effort": "minimal", "exclude": True}
    assert body["seed"] == 20260805
    assert "reasoning" in applied

    invalid = request("google/judge", role="judge").model_copy(
        update={"reasoning_effort": "none"}
    )
    with pytest.raises(ValueError, match="requires reasoning"):
        provider._request_body(invalid, capability)


def test_openrouter_retries_retryable_http_status_and_honors_retry_after() -> None:
    sleeps: list[float] = []
    calls = 0

    def opener(_request, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            headers = Message()
            headers["Retry-After"] = "3"
            raise urllib.error.HTTPError(
                "https://openrouter.ai",
                429,
                "rate limit",
                headers,
                io.BytesIO(b'{"error":"slow down"}'),
            )
        return FakeResponse({"ok": True})

    provider = OpenRouterProvider(
        api_key="test",
        catalog_payload=CATALOG,
        opener=opener,
        sleep=sleeps.append,
    )
    payload = provider._send_with_retries(object())
    assert payload == {"ok": True}
    assert calls == 2
    assert sleeps == [3.0]


class CostProvider:
    name = "cost-provider"

    @staticmethod
    def estimate_cost(_request: ModelRequest) -> float:
        return 0.6

    @staticmethod
    def complete(model_request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            content="response",
            model=model_request.model,
            model_family=model_request.model_family,
            provider="cost-provider",
            cost_usd=0.6,
        )


def test_cache_hits_cost_zero_and_cumulative_cutoff_precedes_dispatch(tmp_path) -> None:
    provider = CachingProvider(
        CostProvider(),
        ResponseCache(tmp_path / "cache.sqlite3"),
        max_cost_usd=1.0,
    )
    first = request("anthropic/generator")
    provider.complete(first)
    provider.complete(first)
    assert provider.calls[0]["billed_cost_usd"] == 0.6
    assert provider.calls[1]["billed_cost_usd"] == 0
    assert provider.calls[1]["cached"] is True
    assert provider.cache.total_cost_usd() == pytest.approx(0.6)
    operations = summarize_operations(provider.calls)
    assert operations["logical_calls"] == 2
    assert operations["paid_calls"] == 1
    assert operations["cache_hits"] == 1
    assert operations["unique_responses"] == 1
    assert operations["cost_usd"] == pytest.approx(0.6)
    assert operations["incremental_cost_usd"] == pytest.approx(0.6)

    second = first.model_copy(update={"prompt": "A different paid prompt."})
    with pytest.raises(BudgetExceededError, match="Paid request blocked"):
        provider.complete(second)
    assert provider.cache.count() == 1
