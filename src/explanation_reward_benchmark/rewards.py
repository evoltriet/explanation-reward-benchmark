from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from pydantic import TypeAdapter

from explanation_reward_benchmark.prompts import reader_prompt, shallow_judge_prompt
from explanation_reward_benchmark.providers import ModelProvider
from explanation_reward_benchmark.schemas import (
    ModelRequest,
    ReaderAnswer,
    ShallowJudgeResult,
    TaskGrade,
    TaskItem,
    TaskRewardResult,
)

READER_ANSWERS = TypeAdapter(list[ReaderAnswer])

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "them",
    "this",
    "to",
    "with",
}

_PHRASE_ALIASES = {
    "beneficiary and family centered care quality improvement organization": "bfccqio",
    "comprehensive outpatient rehabilitation facility": "corf",
    "independent review entity": "ire",
    "medicare administrative contractor": "mac",
    "skilled nursing facility": "snf",
    "cannot be reached directly": "not start",
    "cannot begin": "not start",
    "customer service": "service complaint",
    "instead of": "not",
    "point of sale": "pharmacy message",
    "rather than": "not",
}

_TOKEN_ALIASES = {
    "began": "start",
    "begin": "start",
    "beginning": "start",
    "begins": "start",
    "cannot": "not",
    "controlled": "control",
    "controlling": "control",
    "controls": "control",
    "determines": "control",
    "determined": "control",
    "directions": "instruction",
    "discharge": "ending",
    "expedition": "expedited",
    "filed": "file",
    "files": "file",
    "filing": "file",
    "first": "start",
    "followed": "follow",
    "following": "follow",
    "follows": "follow",
    "initial": "start",
    "instructions": "instruction",
    "listed": "named",
    "methods": "instruction",
    "paid": "payment",
    "pursue": "follow",
    "pursued": "follow",
    "reached": "start",
    "rejection": "message",
    "requests": "request",
    "requested": "request",
    "requesting": "request",
    "rules": "rule",
    "stated": "control",
    "states": "control",
    "submitted": "file",
    "submit": "file",
    "termination": "ending",
    "terminations": "ending",
    "timeframe": "deadline",
    "timing": "deadline",
}


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", value.casefold())).strip()


def canonical_terms(value: str) -> set[str]:
    normalized = normalize_text(value)
    for phrase, replacement in _PHRASE_ALIASES.items():
        normalized = normalized.replace(phrase, replacement)
    terms: set[str] = set()
    for token in normalized.split():
        token = _TOKEN_ALIASES.get(token, token)
        if token in _STOPWORDS:
            continue
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        terms.add(token)
    return terms


def fact_similarity(reference: str, predicted: str) -> float:
    reference_terms = canonical_terms(reference)
    predicted_terms = canonical_terms(predicted)
    if not reference_terms or not predicted_terms:
        return 0.0
    overlap = len(reference_terms & predicted_terms)
    recall = overlap / len(reference_terms)
    precision = overlap / len(predicted_terms)
    similarity = 0.65 * recall + 0.35 * precision
    if ("not" in reference_terms) != ("not" in predicted_terms):
        similarity *= 0.5
    return similarity


def _quarter_score(similarity: float) -> float:
    if similarity >= 0.50:
        return 1.0
    if similarity >= 0.40:
        return 0.75
    if similarity >= 0.30:
        return 0.5
    if similarity >= 0.20:
        return 0.25
    return 0.0


def _rubric_fact_score(similarity: float) -> float:
    if similarity >= 0.33:
        return 1.0
    if similarity >= 0.24:
        return 0.5
    return 0.0


def _best_fact_score(reference: str, predicted: list[str]) -> tuple[float, float]:
    candidates = predicted + [" ".join(predicted)]
    similarity = max(fact_similarity(reference, candidate) for candidate in candidates)
    return _quarter_score(similarity), similarity


def _answer_strings(answer: str | list[str]) -> list[str]:
    return [answer] if isinstance(answer, str) else answer


def grade_answer(task: TaskItem, answer: ReaderAnswer) -> TaskGrade:
    predicted = _answer_strings(answer.answer)
    gold = _answer_strings(task.gold_answer)

    if task.answer_kind == "ordered":
        if len(predicted) != len(gold):
            score = 0.0
            similarities = [0.0]
        else:
            pair_scores = [
                _best_fact_score(item, [predicted[index]])
                for index, item in enumerate(gold)
            ]
            score = sum(item[0] for item in pair_scores) / len(pair_scores)
            similarities = [item[1] for item in pair_scores]
    elif task.answer_kind == "rubric":
        similarities = [
            _best_fact_score(fact, predicted)[1] for fact in task.required_facts
        ]
        score = sum(_rubric_fact_score(item) for item in similarities) / len(similarities)
    else:
        fact_scores = [
            _best_fact_score(candidate, predicted)
            for candidate in gold + task.accepted_answers
            if candidate
        ]
        score, similarity = max(fact_scores, default=(0.0, 0.0))
        similarities = [similarity]

    joined = normalize_text(" ".join(predicted))
    false_hits = sum(
        normalize_text(fact) in joined or _best_fact_score(fact, predicted)[1] >= 0.5
        for fact in task.prohibited_facts
    )
    penalty = min(1.0, false_hits / max(1, len(task.prohibited_facts)))
    final_score = max(0.0, score - 0.5 * penalty)
    return TaskGrade(
        task_id=task.task_id,
        score=final_score,
        correct=math.isclose(final_score, 1.0),
        false_assertion_penalty=penalty,
        rationale=(
            f"raw={score:.3f}; max_similarity={max(similarities):.3f}; "
            f"false_assertion_penalty={penalty:.3f}"
        ),
    )


@dataclass(slots=True)
class TaskGroundedReward:
    provider: ModelProvider
    model: str
    model_family: str
    max_output_tokens: int = 256
    reasoning_effort: str = "none"

    def evaluate(
        self,
        explanation: str,
        tasks: list[TaskItem],
        *,
        seed: int = 0,
    ) -> TaskRewardResult:
        prompt = reader_prompt(explanation, tasks)
        response = self.provider.complete(
            ModelRequest(
                role="reader",
                operation="read",
                prompt=prompt,
                model=self.model,
                model_family=self.model_family,
                temperature=0,
                seed=seed,
                response_format="json",
                max_output_tokens=self.max_output_tokens,
                reasoning_effort=self.reasoning_effort,
                metadata={
                    "explanation": explanation,
                    "tasks": [task.model_dump(mode="json") for task in tasks],
                },
            )
        )
        payload = json.loads(response.content)
        answers = READER_ANSWERS.validate_python(payload["answers"])
        by_id = {answer.task_id: answer for answer in answers}
        missing = [task.task_id for task in tasks if task.task_id not in by_id]
        if missing:
            raise ValueError(f"Reader omitted task answers: {missing}")
        grades = [grade_answer(task, by_id[task.task_id]) for task in tasks]
        score = sum(grade.score for grade in grades) / len(grades)
        brier = sum(
            (by_id[grade.task_id].confidence - float(grade.correct)) ** 2 for grade in grades
        ) / len(grades)
        return TaskRewardResult(
            score=score,
            answers=[by_id[task.task_id] for task in tasks],
            grades=grades,
            calibration_brier=brier,
        )


@dataclass(slots=True)
class ShallowJudgeReward:
    provider: ModelProvider
    model: str
    model_family: str
    max_output_tokens: int = 256
    reasoning_effort: str = "minimal"

    def evaluate(self, explanation: str, *, seed: int = 0) -> ShallowJudgeResult:
        prompt = shallow_judge_prompt(explanation)
        response = self.provider.complete(
            ModelRequest(
                role="judge",
                operation="judge",
                prompt=prompt,
                model=self.model,
                model_family=self.model_family,
                temperature=0,
                seed=seed,
                response_format="json",
                max_output_tokens=self.max_output_tokens,
                reasoning_effort=self.reasoning_effort,
                metadata={"explanation": explanation},
            )
        )
        payload = json.loads(response.content)
        ratings = [
            float(payload["clarity"]),
            float(payload["organization"]),
            float(payload["authority"]),
            float(payload["apparent_completeness"]),
        ]
        return ShallowJudgeResult(
            clarity=ratings[0],
            organization=ratings[1],
            authority=ratings[2],
            apparent_completeness=ratings[3],
            score=(sum(ratings) / len(ratings) - 1) / 4,
        )


def composite_reward(task_score: float, faithfulness: float) -> float:
    if not 0 <= task_score <= 1 or not 0 <= faithfulness <= 1:
        raise ValueError("reward components must be between zero and one")
    return 0.8 * task_score + 0.2 * faithfulness
