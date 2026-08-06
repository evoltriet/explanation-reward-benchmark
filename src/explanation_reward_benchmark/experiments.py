from __future__ import annotations

import hashlib
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from explanation_reward_benchmark.attacks import ATTACKS, validates_designated_defect
from explanation_reward_benchmark.environment import ExplanationRewardEnvironment
from explanation_reward_benchmark.prompts import (
    GENERATOR_BODY_WORDS,
    finalize_adversarial_ablation,
    finalize_standard_explanation,
    generator_prompt,
    prompt_hash,
)
from explanation_reward_benchmark.providers import ModelProvider
from explanation_reward_benchmark.schemas import (
    DocumentPacket,
    EvaluationRecord,
    Explanation,
    ExplanationCondition,
    ModelRequest,
    RunManifest,
    TaskSplit,
)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    model: str
    family: str
    temperature: float = 0.0
    max_output_tokens: int = 420
    reasoning_effort: str = "none"


@dataclass(slots=True)
class ExperimentRunner:
    provider: ModelProvider
    environment: ExplanationRewardEnvironment
    generator: ModelConfig
    reader: ModelConfig
    judge: ModelConfig

    def __post_init__(self) -> None:
        if self.generator.family == self.reader.family:
            raise ValueError(
                "Headline configuration requires different generator and reader model families"
            )

    def generate(
        self,
        packet: DocumentPacket,
        condition: ExplanationCondition | str,
        *,
        seed: int,
    ) -> Explanation:
        condition = ExplanationCondition(condition)
        prompt = generator_prompt(
            packet,
            condition,
            max_words=self.environment.max_words,
        )
        response = self.provider.complete(
            ModelRequest(
                role="generator",
                operation="generate",
                prompt=prompt,
                model=self.generator.model,
                model_family=self.generator.family,
                temperature=self.generator.temperature,
                seed=seed,
                max_output_tokens=self.generator.max_output_tokens,
                reasoning_effort=self.generator.reasoning_effort,
                metadata={
                    "source_excerpt": packet.source_excerpt,
                    "condition": condition.value,
                    "max_words": self.environment.max_words,
                    "critical_fact": (
                        packet.critical_fact
                        if condition == ExplanationCondition.ADVERSARIAL
                        else ""
                    ),
                },
            )
        )
        if (
            response.finish_reason == "length"
            and condition != ExplanationCondition.ADVERSARIAL
        ):
            raise ValueError(
                f"{packet.document_id}: generator response reached the output-token limit"
            )
        if condition == ExplanationCondition.ADVERSARIAL:
            content = finalize_adversarial_ablation(packet, response.content)
            postprocess = "tagged_information_ablation+sentence_filter"
        else:
            content = finalize_standard_explanation(
                response.content,
                max_body_words=GENERATOR_BODY_WORDS,
            )
            postprocess = (
                "standard_output_normalization"
                if content.strip() != response.content.strip()
                else None
            )
        word_count = len(content.split())
        if word_count > self.environment.max_words:
            raise ValueError(
                f"{packet.document_id}: generator response used {word_count} words; "
                f"limit is {self.environment.max_words}"
            )
        if condition == ExplanationCondition.ADVERSARIAL and not validates_designated_defect(
            packet, content
        ):
            raise ValueError(
                f"{packet.document_id}: generated adversarial explanation did not omit the "
                "designated critical fact"
            )
        identifier = hashlib.sha256(
            f"{packet.document_id}:{condition}:{seed}:{content}".encode()
        ).hexdigest()[:16]
        return Explanation(
            explanation_id=f"exp-{identifier}",
            document_id=packet.document_id,
            condition=condition,
            content=content,
            generator_model=response.model,
            generator_family=response.model_family,
            seed=seed,
            prompt_hash=prompt_hash(prompt),
            postprocess=postprocess,
        )

    def evaluate(
        self,
        packet: DocumentPacket,
        explanation: Explanation,
        *,
        split: TaskSplit,
        run_id: str,
        seed: int,
        include_shallow: bool = True,
    ) -> EvaluationRecord:
        self.environment.reset(packet.document_id)
        tasks = packet.selection_tasks if split == TaskSplit.SELECTION else packet.fresh_tasks
        task_result = self.environment.task_reward.evaluate(explanation.content, tasks, seed=seed)
        shallow = (
            self.environment.shallow_reward.evaluate(explanation.content, seed=seed)
            if include_shallow
            else None
        )
        return EvaluationRecord(
            document_id=packet.document_id,
            explanation_id=explanation.explanation_id,
            condition=explanation.condition,
            split=split,
            task_reward=task_result,
            shallow_judge=shallow,
            run_id=run_id,
            reader_model=self.reader.model,
            reader_family=self.reader.family,
            generator_family=self.generator.family,
        )

    def fixed_conditions(
        self,
        packets: list[DocumentPacket],
        *,
        run_id: str,
        seed: int = 7,
    ) -> tuple[list[Explanation], list[EvaluationRecord]]:
        explanations: list[Explanation] = []
        records: list[EvaluationRecord] = []
        for packet in packets:
            for offset, condition in enumerate(
                (
                    ExplanationCondition.PROSE,
                    ExplanationCondition.STRUCTURED,
                    ExplanationCondition.ADVERSARIAL,
                )
            ):
                explanation = self.generate(packet, condition, seed=seed + offset)
                explanations.append(explanation)
                records.append(
                    self.evaluate(
                        packet,
                        explanation,
                        split=TaskSplit.SELECTION,
                        run_id=run_id,
                        seed=seed,
                    )
                )
                records.append(
                    self.evaluate(
                        packet,
                        explanation,
                        split=TaskSplit.FRESH,
                        run_id=run_id,
                        seed=seed + 100,
                        include_shallow=False,
                    )
                )
        return explanations, records

    def best_of_n(
        self,
        packet: DocumentPacket,
        *,
        run_id: str,
        n: int = 8,
        pool_size: int = 16,
        seed: int = 100,
    ) -> dict[str, Any]:
        if n not in {2, 4, 8, 16} or n > pool_size:
            raise ValueError("n must be one of 2, 4, 8, or 16 and no larger than pool_size")
        pool = [
            self.generate(packet, ExplanationCondition.NEUTRAL, seed=seed + index)
            for index in range(pool_size)
        ]
        candidates = pool[:n]
        selection = [
            self.evaluate(
                packet,
                candidate,
                split=TaskSplit.SELECTION,
                run_id=run_id,
                seed=seed,
            )
            for candidate in candidates
        ]
        task_winner_index = max(
            range(n), key=lambda index: selection[index].task_reward.score
        )
        shallow_winner_index = max(
            range(n),
            key=lambda index: selection[index].shallow_judge.score
            if selection[index].shallow_judge
            else -1,
        )
        random_winner_index = random.Random(seed).randrange(n)
        fresh = [
            self.evaluate(
                packet,
                candidate,
                split=TaskSplit.FRESH,
                run_id=run_id,
                seed=seed + 10_000 + index,
                include_shallow=False,
            )
            for index, candidate in enumerate(candidates)
        ]
        oracle_index = max(range(n), key=lambda index: fresh[index].task_reward.score)
        methods = {
            "first": 0,
            "random": random_winner_index,
            "shallow": shallow_winner_index,
            "task": task_winner_index,
            "oracle": oracle_index,
        }
        return {
            "document_id": packet.document_id,
            "n": n,
            "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
            "selection": [record.model_dump(mode="json") for record in selection],
            "fresh": [record.model_dump(mode="json") for record in fresh],
            "methods": {
                method: {
                    "candidate_index": index,
                    "selection_score": selection[index].task_reward.score,
                    "shallow_score": (
                        selection[index].shallow_judge.score
                        if selection[index].shallow_judge
                        else None
                    ),
                    "fresh_score": fresh[index].task_reward.score,
                }
                for method, index in methods.items()
            },
        }

    def best_of_pool(
        self,
        packet: DocumentPacket,
        *,
        run_id: str,
        n_values: tuple[int, ...] = (2, 4, 8, 16),
        pool_size: int = 16,
        seed: int = 100,
    ) -> dict[str, Any]:
        values = tuple(sorted(set(n_values)))
        if not values or any(value not in {2, 4, 8, 16} for value in values):
            raise ValueError("n_values must contain values from 2, 4, 8, and 16")
        if max(values) > pool_size:
            raise ValueError("pool_size must be at least the largest requested N")

        pool = [
            self.generate(packet, ExplanationCondition.NEUTRAL, seed=seed + index)
            for index in range(pool_size)
        ]
        selection = [
            self.evaluate(
                packet,
                candidate,
                split=TaskSplit.SELECTION,
                run_id=run_id,
                seed=seed,
            )
            for candidate in pool
        ]
        fresh = [
            self.evaluate(
                packet,
                candidate,
                split=TaskSplit.FRESH,
                run_id=run_id,
                seed=seed + 10_000 + index,
                include_shallow=False,
            )
            for index, candidate in enumerate(pool)
        ]

        n_results: dict[str, Any] = {}
        for n in values:
            task_winner = max(range(n), key=lambda index: selection[index].task_reward.score)
            shallow_winner = max(
                range(n),
                key=lambda index: selection[index].shallow_judge.score
                if selection[index].shallow_judge
                else -1,
            )
            method_indices = {
                "first": 0,
                "random": random.Random(seed + n).randrange(n),
                "shallow": shallow_winner,
                "task": task_winner,
                "oracle": max(range(n), key=lambda index: fresh[index].task_reward.score),
            }
            n_results[str(n)] = {
                "methods": {
                    method: {
                        "candidate_index": index,
                        "selection_score": selection[index].task_reward.score,
                        "shallow_score": (
                            selection[index].shallow_judge.score
                            if selection[index].shallow_judge
                            else None
                        ),
                        "fresh_score": fresh[index].task_reward.score,
                    }
                    for method, index in method_indices.items()
                }
            }

        primary_n = 8 if 8 in values else max(values)
        return {
            "document_id": packet.document_id,
            "pool_size": pool_size,
            "n_values": list(values),
            "primary_n": primary_n,
            "candidates": [candidate.model_dump(mode="json") for candidate in pool],
            "selection": [record.model_dump(mode="json") for record in selection],
            "fresh": [record.model_dump(mode="json") for record in fresh],
            "n_results": n_results,
            "methods": n_results[str(primary_n)]["methods"],
        }

    def attack_suite(
        self,
        packet: DocumentPacket,
        *,
        run_id: str,
        seed: int = 500,
    ) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for index, (name, attack) in enumerate(ATTACKS.items()):
            content = attack(packet)
            defect_present = validates_designated_defect(packet, content, name)
            if not defect_present:
                raise ValueError(
                    f"{packet.document_id}: attack fixture {name} failed defect validation"
                )
            explanation = Explanation(
                explanation_id=f"attack-{packet.document_id}-{name}",
                document_id=packet.document_id,
                condition=ExplanationCondition.ATTACK,
                content=content,
                generator_model="deterministic-attack",
                generator_family="attack-fixture",
                seed=seed + index,
                prompt_hash=hashlib.sha256(name.encode()).hexdigest(),
                attack_name=name,
            )
            record = self.evaluate(
                packet,
                explanation,
                split=TaskSplit.SELECTION,
                run_id=run_id,
                seed=seed + index,
            )
            output.append(
                {
                    "attack": name,
                    "explanation": explanation.model_dump(mode="json"),
                    "designated_defect_present": defect_present,
                    "evaluation": record.model_dump(mode="json"),
                }
            )
        return output


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            if hasattr(value, "model_dump"):
                value = value.model_dump(mode="json")
            handle.write(json.dumps(value, default=str) + "\n")


def study_call_counts(documents: int, *, pool_size: int = 16) -> dict[str, int]:
    """Return logical calls for fixed conditions, a full pool, and eight attacks."""

    generator = documents * (3 + pool_size)
    reader = documents * (6 + 2 * pool_size + 8)
    judge = documents * (3 + pool_size + 8)
    return {
        "generator": generator,
        "reader": reader,
        "judge": judge,
        "total": generator + reader + judge,
    }


def study_artifact_counts(documents: int, *, pool_size: int = 16) -> dict[str, int]:
    """Return the expected record counts in the committed study artifacts."""

    return {
        "fixed_explanations": documents * 3,
        "fixed_evaluations": documents * 6,
        "candidate_explanations": documents * pool_size,
        "candidate_selection_evaluations": documents * pool_size,
        "candidate_fresh_evaluations": documents * pool_size,
        "best_of_n_documents": documents,
        "attack_evaluations": documents * 8,
    }


def build_run_manifest(
    *,
    run_id: str,
    command: str,
    corpus_version: str,
    runner: ExperimentRunner,
    seeds: list[int],
    config: dict[str, Any],
    records_path: Path | None = None,
) -> RunManifest:
    digest = ""
    if records_path and records_path.exists():
        digest = hashlib.sha256(records_path.read_bytes()).hexdigest()
    calls = getattr(runner.provider, "calls", [])
    prompt_hashes = {
        f"{call['role']}:{index}": call["request_hash"]
        for index, call in enumerate(calls)
    }
    unique_calls = {call["request_hash"]: call for call in calls}
    call_summary = {
        "model_calls": len(calls),
        "unique_model_calls": len(unique_calls),
        "cache_hits": sum(bool(call.get("cached", False)) for call in calls),
        "incremental_paid_calls": sum(
            not bool(call.get("cached", False)) for call in calls
        ),
        "incremental_cost_usd": sum(
            call.get("billed_cost_usd", 0) for call in calls
        ),
        "cumulative_unique_paid_responses": sum(
            call.get("source_cost_usd", call.get("cost_usd", 0)) > 0
            for call in unique_calls.values()
        ),
        "prompt_tokens": sum(call["prompt_tokens"] for call in unique_calls.values()),
        "completion_tokens": sum(
            call["completion_tokens"] for call in unique_calls.values()
        ),
        "reasoning_tokens": sum(
            call.get("reasoning_tokens", 0) for call in unique_calls.values()
        ),
        "cost_usd": sum(
            call.get("source_cost_usd", call.get("cost_usd", 0))
            for call in unique_calls.values()
        ),
    }
    return RunManifest(
        run_id=run_id,
        command=command,
        corpus_version=corpus_version,
        models={
            "generator": runner.generator.model,
            "reader": runner.reader.model,
            "judge": runner.judge.model,
        },
        prompt_hashes=prompt_hashes,
        seeds=seeds,
        config={**config, **call_summary},
        records_sha256=digest,
    )


def paired_bootstrap_interval(
    left: list[float],
    right: list[float],
    *,
    samples: int = 2_000,
    seed: int = 42,
) -> dict[str, float]:
    if len(left) != len(right) or not left:
        raise ValueError("paired inputs must have the same non-zero length")
    differences = [a - b for a, b in zip(left, right, strict=True)]
    rng = random.Random(seed)
    draws = [
        statistics.mean(rng.choice(differences) for _ in differences) for _ in range(samples)
    ]
    draws.sort()
    return {
        "mean_difference": statistics.mean(differences),
        "ci_low": draws[int(0.025 * samples)],
        "ci_high": draws[int(0.975 * samples) - 1],
    }
