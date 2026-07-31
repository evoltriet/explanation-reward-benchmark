from __future__ import annotations

from explanation_reward_benchmark.cache import ResponseCache
from explanation_reward_benchmark.providers import CachingProvider, CallableProvider
from explanation_reward_benchmark.schemas import ModelRequest


def test_cache_prevents_duplicate_provider_calls(tmp_path) -> None:
    calls = 0

    def callback(request):
        nonlocal calls
        calls += 1
        return '{"ok":true}'

    provider = CachingProvider(
        CallableProvider(callback),
        ResponseCache(tmp_path / "cache.sqlite3"),
    )
    request = ModelRequest(
        role="judge",
        operation="judge",
        prompt="same prompt",
        model="model",
        model_family="family",
        response_format="json",
    )
    first = provider.complete(request)
    second = provider.complete(request)
    assert calls == 1
    assert not first.cached
    assert second.cached
    assert provider.cache.count() == 1
    assert len(provider.calls) == 2
    assert provider.calls[0]["request_hash"] == provider.calls[1]["request_hash"]
    assert provider.calls[1]["cached"]
