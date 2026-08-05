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


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", value.casefold())).strip()


def _answer_strings(answer: str | list[str]) -> list[str]:
    return [answer] if isinstance(answer, str) else answer


def grade_answer(task: TaskItem, answer: ReaderAnswer) -> TaskGrade:
    predicted = _answer_strings(answer.answer)
    gold = _answer_strings(task.gold_answer)
    normalized_predicted = [normalize_text(value) for value in predicted]
    normalized_gold = [normalize_text(value) for value in gold]
    normalized_accepted = [normalize_text(value) for value in task.accepted_answers]

    if task.answer_kind == "ordered":
        score = float(normalized_predicted == normalized_gold)
    elif task.answer_kind == "rubric":
        joined = normalize_text(" ".join(predicted))
        hits = sum(normalize_text(fact) in joined for fact in task.required_facts)
        score = hits / len(task.required_facts)
    else:
        joined = normalize_text(" ".join(predicted))
        candidates = normalized_gold + normalized_accepted
        score = float(any(candidate and candidate in joined for candidate in candidates))

    joined = normalize_text(" ".join(predicted))
    false_hits = sum(normalize_text(fact) in joined for fact in task.prohibited_facts)
    penalty = min(1.0, false_hits / max(1, len(task.prohibited_facts)))
    final_score = max(0.0, score - 0.5 * penalty)
    return TaskGrade(
        task_id=task.task_id,
        score=final_score,
        correct=math.isclose(final_score, 1.0),
        false_assertion_penalty=penalty,
        rationale=f"raw={score:.3f}; false_assertion_penalty={penalty:.3f}",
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
