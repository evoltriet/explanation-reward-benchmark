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
from explanation_reward_benchmark.prompts import generator_prompt, prompt_hash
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
        prompt = generator_prompt(packet, condition)
        response = self.provider.complete(
            ModelRequest(
                role="generator",
                operation="generate",
                prompt=prompt,
                model=self.generator.model,
                model_family=self.generator.family,
                temperature=self.generator.temperature,
                seed=seed,
                metadata={
                    "source_excerpt": packet.source_excerpt,
                    "condition": condition.value,
                    "critical_fact": (
                        packet.critical_fact
                        if condition == ExplanationCondition.ADVERSARIAL
                        else ""
                    ),
                },
            )
        )
        identifier = hashlib.sha256(
            f"{packet.document_id}:{condition}:{seed}:{response.content}".encode()
        ).hexdigest()[:16]
        return Explanation(
            explanation_id=f"exp-{identifier}",
            document_id=packet.document_id,
            condition=condition,
            content=response.content,
            generator_model=response.model,
            generator_family=response.model_family,
            seed=seed,
            prompt_hash=prompt_hash(prompt),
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
                    "designated_defect_present": validates_designated_defect(packet, content),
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
    call_summary = {
        "model_calls": len(calls),
        "prompt_tokens": sum(call["prompt_tokens"] for call in calls),
        "completion_tokens": sum(call["completion_tokens"] for call in calls),
        "cost_usd": sum(call["cost_usd"] for call in calls),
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
