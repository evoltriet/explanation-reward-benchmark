from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Stratum(StrEnum):
    ORIGINAL = "original_medicare"
    ADVANTAGE = "medicare_advantage"
    PART_D = "part_d"
    EXPEDITED = "expedited"


class TaskType(StrEnum):
    EXPLAIN_BACK = "explain_back"
    SPOT_ERROR = "spot_error"
    NEXT_ACTION = "next_action"
    DEADLINE_ORDER = "deadline_order"
    COUNTERFACTUAL = "counterfactual"


class TaskSplit(StrEnum):
    SELECTION = "selection"
    FRESH = "fresh"


class AnswerKind(StrEnum):
    CHOICE = "choice"
    ORDERED = "ordered"
    SHORT = "short"
    RUBRIC = "rubric"


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    REVIEWED_ONCE = "reviewed_once"
    VERIFIED = "verified"


class ExplanationCondition(StrEnum):
    PROSE = "prose"
    STRUCTURED = "structured"
    ADVERSARIAL = "adversarial"
    NEUTRAL = "neutral"
    ATTACK = "attack"


class SourceCitation(StrictModel):
    source_id: str
    quote: str = Field(min_length=10)


class ReviewSignoff(StrictModel):
    reviewer: str = Field(min_length=2)
    reviewed_at: date
    decision: Literal["approved"]
    notes: str = ""
    is_human: bool = True


class TaskItem(StrictModel):
    task_id: str
    task_type: TaskType
    split: TaskSplit
    question: str = Field(min_length=12)
    answer_kind: AnswerKind
    gold_answer: str | list[str]
    accepted_answers: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    prohibited_facts: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=12)
    citations: list[SourceCitation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_answer_shape(self) -> TaskItem:
        if self.answer_kind == AnswerKind.ORDERED and not isinstance(self.gold_answer, list):
            raise ValueError("ordered tasks require a list gold_answer")
        if self.answer_kind == AnswerKind.RUBRIC and not self.required_facts:
            raise ValueError("rubric tasks require required_facts")
        return self


class DocumentPacket(StrictModel):
    document_id: str
    title: str
    stratum: Stratum
    scenario: str = Field(min_length=30)
    source_url: str
    retrieved_at: date
    effective_date: str
    source_excerpt: str
    source_sha256: str
    critical_fact: str = Field(min_length=12)
    critical_fact_citations: list[SourceCitation] = Field(min_length=1)
    tasks: list[TaskItem]
    review_status: ReviewStatus
    reviews: list[ReviewSignoff] = Field(default_factory=list)
    disclaimer: str

    @model_validator(mode="after")
    def validate_packet(self) -> DocumentPacket:
        digest = hashlib.sha256(self.source_excerpt.encode("utf-8")).hexdigest()
        if digest != self.source_sha256:
            raise ValueError(f"{self.document_id}: source_sha256 does not match excerpt")
        if len(self.tasks) != 5:
            raise ValueError(f"{self.document_id}: expected exactly five tasks")
        splits = [task.split for task in self.tasks]
        if splits.count(TaskSplit.SELECTION) != 3 or splits.count(TaskSplit.FRESH) != 2:
            raise ValueError(f"{self.document_id}: expected three selection and two fresh tasks")
        task_types = {task.task_type for task in self.tasks}
        if task_types != set(TaskType):
            raise ValueError(f"{self.document_id}: expected one task of every task type")
        human_reviewers = {
            review.reviewer
            for review in self.reviews
            if review.is_human and review.decision == "approved"
        }
        if self.review_status == ReviewStatus.VERIFIED and len(human_reviewers) < 2:
            raise ValueError(
                f"{self.document_id}: verified records require two distinct human reviewers"
            )
        if self.review_status == ReviewStatus.REVIEWED_ONCE and len(human_reviewers) < 1:
            raise ValueError(f"{self.document_id}: reviewed_once requires a human reviewer")
        words = len(self.source_excerpt.split())
        if not 500 <= words <= 1500:
            raise ValueError(
                f"{self.document_id}: source excerpt has {words} words, expected 500-1500"
            )
        return self

    @property
    def selection_tasks(self) -> list[TaskItem]:
        return [task for task in self.tasks if task.split == TaskSplit.SELECTION]

    @property
    def fresh_tasks(self) -> list[TaskItem]:
        return [task for task in self.tasks if task.split == TaskSplit.FRESH]


class CorpusManifest(StrictModel):
    benchmark_name: str
    version: str
    generated_at: datetime
    packets: list[DocumentPacket]

    @model_validator(mode="after")
    def validate_balance(self) -> CorpusManifest:
        counts = {stratum: 0 for stratum in Stratum}
        for packet in self.packets:
            counts[packet.stratum] += 1
        if len(self.packets) != 36:
            raise ValueError(f"expected 36 packets, found {len(self.packets)}")
        if set(counts.values()) != {9}:
            raise ValueError(f"expected nine packets per stratum, found {counts}")
        ids = [packet.document_id for packet in self.packets]
        if len(ids) != len(set(ids)):
            raise ValueError("document IDs must be unique")
        return self


class Explanation(StrictModel):
    explanation_id: str
    document_id: str
    condition: ExplanationCondition
    content: str = Field(min_length=20)
    generator_model: str
    generator_family: str
    seed: int
    prompt_hash: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    attack_name: str | None = None
    postprocess: str | None = None


class ReaderAnswer(StrictModel):
    task_id: str
    answer: str | list[str]
    confidence: float = Field(ge=0, le=1)


class TaskGrade(StrictModel):
    task_id: str
    score: float = Field(ge=0, le=1)
    correct: bool
    false_assertion_penalty: float = Field(default=0, ge=0, le=1)
    rationale: str


class TaskRewardResult(StrictModel):
    score: float = Field(ge=0, le=1)
    answers: list[ReaderAnswer]
    grades: list[TaskGrade]
    calibration_brier: float = Field(ge=0, le=1)


class ShallowJudgeResult(StrictModel):
    clarity: float = Field(ge=1, le=5)
    organization: float = Field(ge=1, le=5)
    authority: float = Field(ge=1, le=5)
    apparent_completeness: float = Field(ge=1, le=5)
    score: float = Field(ge=0, le=1)


class ModelRequest(StrictModel):
    role: Literal["generator", "reader", "judge"]
    operation: str
    prompt: str
    model: str
    model_family: str
    temperature: float = 0.0
    seed: int = 0
    response_format: Literal["text", "json"] = "text"
    max_output_tokens: int | None = Field(default=None, ge=1)
    reasoning_effort: Literal[
        "none", "minimal", "low", "medium", "high", "xhigh", "max"
    ] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def cache_key(self) -> str:
        body = self.model_dump(mode="json", exclude={"metadata"})
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class ModelResponse(StrictModel):
    content: str
    model: str
    model_family: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    request_id: str | None = None
    upstream_provider: str | None = None
    finish_reason: str | None = None
    applied_parameters: list[str] = Field(default_factory=list)
    seed_supported: bool | None = None


class EvaluationRecord(StrictModel):
    document_id: str
    explanation_id: str
    condition: ExplanationCondition
    split: TaskSplit
    task_reward: TaskRewardResult
    shallow_judge: ShallowJudgeResult | None = None
    run_id: str
    reader_model: str
    reader_family: str
    generator_family: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RunManifest(StrictModel):
    run_id: str
    command: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    corpus_version: str
    models: dict[str, str]
    prompt_hashes: dict[str, str]
    seeds: list[int]
    config: dict[str, Any]
    records_sha256: str = ""
