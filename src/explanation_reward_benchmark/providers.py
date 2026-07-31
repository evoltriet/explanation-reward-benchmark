from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable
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


class CachingProvider:
    def __init__(self, provider: ModelProvider, cache: ResponseCache) -> None:
        self.provider = provider
        self.cache = cache
        self.name = f"cached:{provider.name}"
        self.calls: list[dict[str, Any]] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        cached = self.cache.get(request)
        if cached is not None:
            self._record(request, cached)
            return cached
        response = self.provider.complete(request)
        self.cache.put(request, response)
        self._record(request, response)
        return response

    def _record(self, request: ModelRequest, response: ModelResponse) -> None:
        self.calls.append(
            {
                "request_hash": request.cache_key(),
                "role": request.role,
                "operation": request.operation,
                "model": response.model,
                "model_family": response.model_family,
                "provider": response.provider,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "cost_usd": response.cost_usd,
                "latency_ms": response.latency_ms,
                "cached": response.cached,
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
    """Minimal provider for any OpenAI-compatible chat-completions endpoint."""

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
        if request.response_format == "json":
            body["response_format"] = {"type": "json_object"}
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
        usage = payload.get("usage", {})
        return ModelResponse(
            content=payload["choices"][0]["message"]["content"],
            model=payload.get("model", request.model),
            model_family=request.model_family,
            provider=self.name,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=(time.perf_counter() - started) * 1000,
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
            return prefix + "\n".join(
                f"{index + 1}. **Step {index + 1}:** {sentence}."
                for index, sentence in enumerate(sentences[:8])
            )
        elif condition == "neutral":
            rotation = request.seed % max(1, min(10, len(sentences)))
            sentences = sentences[rotation:] + sentences[:rotation]
            take = 4 + request.seed % 5
            prefix = "Medicare appeal candidate. "
            return prefix + " ".join(f"{sentence}." for sentence in sentences[:take])
        else:
            prefix = "Medicare appeals follow a defined process. "
        return prefix + " ".join(f"{sentence}." for sentence in sentences[:8])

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
