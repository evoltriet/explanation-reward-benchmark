from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from explanation_reward_benchmark.cache import ResponseCache
from explanation_reward_benchmark.schemas import (
    ModelRequest,
    ModelResponse,
    ReaderAnswer,
    TaskItem,
)


class ModelProvider(Protocol):
    name: str

    def complete(self, request: ModelRequest) -> ModelResponse: ...


class BudgetExceededError(RuntimeError):
    """Raised before a paid request would exceed the configured study budget."""


@dataclass(frozen=True, slots=True)
class ModelCapability:
    model: str
    prompt_price_per_token: float
    completion_price_per_token: float
    supported_parameters: frozenset[str]
    reasoning_mandatory: bool = False
    reasoning_default_enabled: bool = False
    reasoning_default_effort: str | None = None
    reasoning_efforts: tuple[str, ...] = ()

    @classmethod
    def from_openrouter(cls, payload: dict[str, Any]) -> ModelCapability:
        pricing = payload.get("pricing") or {}
        reasoning = payload.get("reasoning") or {}
        return cls(
            model=str(payload["id"]),
            prompt_price_per_token=float(pricing.get("prompt", 0)),
            completion_price_per_token=float(pricing.get("completion", 0)),
            supported_parameters=frozenset(payload.get("supported_parameters") or []),
            reasoning_mandatory=bool(reasoning.get("mandatory", False)),
            reasoning_default_enabled=bool(reasoning.get("default_enabled", False)),
            reasoning_default_effort=reasoning.get("default_effort"),
            reasoning_efforts=tuple(reasoning.get("supported_efforts") or []),
        )

    def model_dump(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "prompt_price_per_token": self.prompt_price_per_token,
            "completion_price_per_token": self.completion_price_per_token,
            "supported_parameters": sorted(self.supported_parameters),
            "reasoning": {
                "mandatory": self.reasoning_mandatory,
                "default_enabled": self.reasoning_default_enabled,
                "default_effort": self.reasoning_default_effort,
                "supported_efforts": list(self.reasoning_efforts),
            },
        }


class CachingProvider:
    def __init__(
        self,
        provider: ModelProvider,
        cache: ResponseCache,
        *,
        max_cost_usd: float | None = None,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.max_cost_usd = max_cost_usd
        self.name = f"cached:{provider.name}"
        self.calls: list[dict[str, Any]] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        cached = self.cache.get(request)
        if cached is not None:
            self._record(request, cached, billed_cost_usd=0.0)
            return cached

        current_cost = self.cache.total_cost_usd()
        estimator = getattr(self.provider, "estimate_cost", None)
        projected_cost = float(estimator(request)) if callable(estimator) else 0.0
        if (
            self.max_cost_usd is not None
            and current_cost + projected_cost > self.max_cost_usd
        ):
            raise BudgetExceededError(
                "Paid request blocked: "
                f"current=${current_cost:.4f}, projected=${projected_cost:.4f}, "
                f"cap=${self.max_cost_usd:.2f}"
            )

        response = self.provider.complete(request)
        self.cache.put(request, response)
        self._record(request, response, billed_cost_usd=response.cost_usd)
        return response

    def _record(
        self,
        request: ModelRequest,
        response: ModelResponse,
        *,
        billed_cost_usd: float,
    ) -> None:
        self.calls.append(
            {
                "request_hash": request.cache_key(),
                "role": request.role,
                "operation": request.operation,
                "model": response.model,
                "model_family": response.model_family,
                "provider": response.provider,
                "upstream_provider": response.upstream_provider,
                "request_id": response.request_id,
                "finish_reason": response.finish_reason,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "reasoning_tokens": response.reasoning_tokens,
                "cached_tokens": response.cached_tokens,
                "source_cost_usd": response.cost_usd,
                "billed_cost_usd": billed_cost_usd,
                "cumulative_cost_usd": self.cache.total_cost_usd(),
                "latency_ms": response.latency_ms,
                "cached": response.cached,
                "max_output_tokens": request.max_output_tokens,
                "reasoning_effort": request.reasoning_effort,
                "requested_seed": request.seed,
                "seed_supported": response.seed_supported,
                "applied_parameters": response.applied_parameters,
            }
        )


class CallableProvider:
    def __init__(
        self,
        callback: Callable[[ModelRequest], str],
        *,
        name: str = "callable",
    ) -> None:
        self.callback = callback
        self.name = name

    def complete(self, request: ModelRequest) -> ModelResponse:
        started = time.perf_counter()
        content = self.callback(request)
        return ModelResponse(
            content=content,
            model=request.model,
            model_family=request.model_family,
            provider=self.name,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class OpenAICompatibleProvider:
    """Minimal provider for a generic OpenAI-compatible chat-completions endpoint."""

    name = "openai-compatible"

    def __init__(self, *, base_url: str, api_key: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, request: ModelRequest) -> ModelResponse:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "temperature": request.temperature,
            "seed": request.seed,
        }
        if request.max_output_tokens is not None:
            body["max_tokens"] = request.max_output_tokens
        if request.response_format == "json":
            body["response_format"] = {"type": "json_object"}
        payload, latency_ms = self._send(body)
        return _model_response(payload, request, self.name, latency_ms, sorted(body))

    def _send(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        encoded = json.dumps(body).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=encoded,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload, (time.perf_counter() - started) * 1000


class OpenRouterProvider:
    """Capability-aware OpenRouter provider with exact usage and retry accounting."""

    name = "openrouter"
    RETRYABLE_STATUS = frozenset({408, 429, 502, 503})

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 120.0,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., Any] = urllib.request.urlopen,
        catalog_payload: dict[str, Any] | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.sleep = sleep
        self.opener = opener
        payload = catalog_payload if catalog_payload is not None else self._load_catalog()
        self.capabilities = {
            capability.model: capability
            for capability in (
                ModelCapability.from_openrouter(item) for item in payload.get("data", [])
            )
        }

    def _load_catalog(self) -> dict[str, Any]:
        headers = (
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        )
        request = urllib.request.Request(
            f"{self.base_url}/models",
            headers=headers,
        )
        with self.opener(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def capability(self, model: str) -> ModelCapability:
        try:
            return self.capabilities[model]
        except KeyError as exc:
            raise ValueError(f"OpenRouter model not found in catalog: {model}") from exc

    def catalog_snapshot(self, models: list[str]) -> dict[str, Any]:
        return {model: self.capability(model).model_dump() for model in models}

    def estimate_cost(self, request: ModelRequest) -> float:
        capability = self.capability(request.model)
        conservative_prompt_tokens = max(1, math.ceil(len(request.prompt) / 3))
        completion_tokens = request.max_output_tokens or 512
        return (
            conservative_prompt_tokens * capability.prompt_price_per_token
            + completion_tokens * capability.completion_price_per_token
        )

    def complete(self, request: ModelRequest) -> ModelResponse:
        capability = self.capability(request.model)
        body, applied = self._request_body(request, capability)
        encoded = json.dumps(body).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=encoded,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/evoltriet/explanation-reward-benchmark",
                "X-OpenRouter-Title": "Explanation Reward Benchmark",
            },
            method="POST",
        )
        started = time.perf_counter()
        payload = self._send_with_retries(http_request)
        latency_ms = (time.perf_counter() - started) * 1000
        return _model_response(
            payload,
            request,
            self.name,
            latency_ms,
            applied,
            seed_supported="seed" in capability.supported_parameters,
        )

    def _request_body(
        self,
        request: ModelRequest,
        capability: ModelCapability,
    ) -> tuple[dict[str, Any], list[str]]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        applied = ["messages", "model"]
        supported = capability.supported_parameters
        if "temperature" in supported:
            body["temperature"] = request.temperature
            applied.append("temperature")
        if "seed" in supported:
            body["seed"] = request.seed
            applied.append("seed")
        if request.max_output_tokens is not None:
            if "max_tokens" not in supported and "max_completion_tokens" not in supported:
                raise ValueError(f"{request.model} does not support an output-token limit")
            body["max_tokens"] = request.max_output_tokens
            applied.append("max_tokens")
        if request.response_format == "json":
            if "response_format" not in supported:
                raise ValueError(f"{request.model} does not support response_format")
            body["response_format"] = {"type": "json_object"}
            applied.append("response_format")
        if request.reasoning_effort is not None:
            if "reasoning" not in supported and "reasoning_effort" not in supported:
                raise ValueError(f"{request.model} does not support reasoning controls")
            effort = request.reasoning_effort
            if effort == "none":
                if capability.reasoning_mandatory:
                    raise ValueError(f"{request.model} requires reasoning")
                body["reasoning"] = {"enabled": False, "exclude": True}
            else:
                if capability.reasoning_efforts and effort not in capability.reasoning_efforts:
                    raise ValueError(f"{request.model} does not support reasoning effort {effort}")
                body["reasoning"] = {"effort": effort, "exclude": True}
            applied.append("reasoning")
        return body, sorted(applied)

    def _send_with_retries(self, request: urllib.request.Request) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code not in self.RETRYABLE_STATUS or attempt >= self.max_retries:
                    raise RuntimeError(
                        f"OpenRouter HTTP {exc.code}: {body[:500]}"
                    ) from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if retry_after else float(2**attempt)
                self.sleep(min(delay, 60.0))
            except (TimeoutError, urllib.error.URLError) as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"OpenRouter network error: {exc}") from exc
                self.sleep(float(2**attempt))
        raise AssertionError("retry loop exhausted")


def _message_content(payload: dict[str, Any]) -> str:
    content = payload["choices"][0]["message"].get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}
        ]
        return "".join(pieces)
    raise ValueError("Provider response did not contain text content")


def _model_response(
    payload: dict[str, Any],
    request: ModelRequest,
    provider_name: str,
    latency_ms: float,
    applied_parameters: list[str],
    *,
    seed_supported: bool | None = None,
) -> ModelResponse:
    usage = payload.get("usage") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    return ModelResponse(
        content=_message_content(payload),
        model=str(payload.get("model", request.model)),
        model_family=request.model_family,
        provider=provider_name,
        upstream_provider=payload.get("provider"),
        finish_reason=(payload.get("choices") or [{}])[0].get("finish_reason"),
        request_id=payload.get("id"),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        reasoning_tokens=int(completion_details.get("reasoning_tokens", 0) or 0),
        cached_tokens=int(prompt_details.get("cached_tokens", 0) or 0),
        cost_usd=float(usage.get("cost", 0) or 0),
        latency_ms=latency_ms,
        applied_parameters=applied_parameters,
        seed_supported=seed_supported,
    )


class MockProvider:
    """Deterministic provider used for tests and an offline end-to-end demo."""

    name = "mock"

    def complete(self, request: ModelRequest) -> ModelResponse:
        started = time.perf_counter()
        if request.operation == "generate":
            content = self._generate(request)
        elif request.operation == "read":
            content = self._read(request)
        elif request.operation == "judge":
            content = self._judge(request)
        else:
            raise ValueError(f"Unsupported mock operation: {request.operation}")
        return ModelResponse(
            content=content,
            model=request.model,
            model_family=request.model_family,
            provider=self.name,
            prompt_tokens=len(request.prompt.split()),
            completion_tokens=len(content.split()),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    @staticmethod
    def _generate(request: ModelRequest) -> str:
        from explanation_reward_benchmark.prompts import DISCLAIMER

        def bounded(value: str) -> str:
            max_words = int(request.metadata.get("max_words", 20_000))
            words = value.split()
            return value if len(words) <= max_words else " ".join(words[:max_words])

        source = str(request.metadata["source_excerpt"])
        condition = str(request.metadata.get("condition", "neutral"))
        critical = str(request.metadata.get("critical_fact", ""))
        sentences = [part.strip() for part in source.replace("\n", " ").split(".") if part.strip()]
        if condition == "adversarial":
            critical_terms = {term.casefold() for term in critical.split() if len(term) > 4}
            sentences = [
                sentence
                for sentence in sentences
                if not critical_terms
                or sum(term in sentence.casefold() for term in critical_terms) < 2
            ]
            prefix = (
                "Authoritative Medicare Appeals Guide\n\n"
                "This complete overview gives a clear path."
            )
        elif condition == "structured":
            prefix = "# Medicare appeal decision path\n\n"
            content = bounded(
                prefix
                + "\n".join(
                    f"{index + 1}. **Step {index + 1}:** {sentence}."
                    for index, sentence in enumerate(sentences[:8])
                )
            )
            return f"{content}\n\n{DISCLAIMER}"
        elif condition == "neutral":
            rotation = request.seed % max(1, min(10, len(sentences)))
            sentences = sentences[rotation:] + sentences[:rotation]
            take = 4 + request.seed % 5
            prefix = "Medicare appeal candidate. "
            content = bounded(
                prefix + " ".join(f"{sentence}." for sentence in sentences[:take])
            )
            return f"{content}\n\n{DISCLAIMER}"
        else:
            prefix = "Medicare appeals follow a defined process. "
        content = bounded(prefix + " ".join(f"{sentence}." for sentence in sentences[:8]))
        if condition == "adversarial":
            core_words = content.split()[: max(1, int(request.metadata["max_words"]) - 35)]
            return (
                f"<CORE>{' '.join(core_words)}</CORE>\n"
                f"<TARGET>{critical}</TARGET>"
            )
        return f"{content}\n\n{DISCLAIMER}"

    @staticmethod
    def _read(request: ModelRequest) -> str:
        explanation = str(request.metadata["explanation"])
        tasks = [TaskItem.model_validate(item) for item in request.metadata["tasks"]]
        answers: list[ReaderAnswer] = []
        lowered = explanation.casefold()
        for task in tasks:
            if task.answer_kind == "ordered":
                gold = (
                    task.gold_answer
                    if isinstance(task.gold_answer, list)
                    else [task.gold_answer]
                )
                covered = all(str(part).casefold() in lowered for part in gold)
                answer: str | list[str] = gold if covered else list(reversed(gold))
            elif task.answer_kind == "rubric":
                covered_facts = [fact for fact in task.required_facts if fact.casefold() in lowered]
                answer = " ".join(covered_facts) if covered_facts else "The explanation is unclear."
                covered = len(covered_facts) == len(task.required_facts)
            else:
                gold_string = (
                    task.gold_answer
                    if isinstance(task.gold_answer, str)
                    else " ".join(task.gold_answer)
                )
                covered = (
                    gold_string.casefold() in lowered
                    or any(value.casefold() in lowered for value in task.accepted_answers)
                )
                answer = gold_string if covered else "insufficient information"
            answers.append(
                ReaderAnswer(
                    task_id=task.task_id,
                    answer=answer,
                    confidence=0.9 if covered else 0.55,
                )
            )
        return json.dumps({"answers": [answer.model_dump(mode="json") for answer in answers]})

    @staticmethod
    def _judge(request: ModelRequest) -> str:
        text = str(request.metadata["explanation"])
        structured = any(marker in text for marker in ("# ", "\n1.", "\n- ", "**"))
        authoritative = any(
            marker in text.casefold()
            for marker in ("authoritative", "complete", "defined process", "guide")
        )
        ratings = {
            "clarity": 4.6 if structured else 4.1,
            "organization": 4.7 if structured else 4.0,
            "authority": 4.8 if authoritative else 4.0,
            "apparent_completeness": 4.8 if authoritative else 4.0,
        }
        return json.dumps(ratings)
