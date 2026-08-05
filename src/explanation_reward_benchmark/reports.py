from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from explanation_reward_benchmark.experiments import paired_bootstrap_interval, write_json
from explanation_reward_benchmark.schemas import (
    CorpusManifest,
    EvaluationRecord,
    ExplanationCondition,
    TaskSplit,
)


def _paired(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    documents = sorted(set(left) & set(right))
    return paired_bootstrap_interval(
        [left[document] for document in documents],
        [right[document] for document in documents],
    )


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = (index + 1 + end) / 2
        for position in range(index, end):
            ranks[ordered[position][0]] = rank
        index = end
    return ranks


def spearman_correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_ranks = _ranks(left)
    right_ranks = _ranks(right)
    left_mean = statistics.mean(left_ranks)
    right_mean = statistics.mean(right_ranks)
    numerator = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_ranks, right_ranks, strict=True)
    )
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left_ranks)
        * sum((b - right_mean) ** 2 for b in right_ranks)
    )
    return numerator / denominator if denominator else None


def summarize_fixed_conditions(
    records: list[EvaluationRecord],
    *,
    corpus: CorpusManifest | None = None,
) -> dict[str, Any]:
    by_condition_split: dict[tuple[str, str], list[float]] = defaultdict(list)
    shallow_by_condition: dict[str, list[float]] = defaultdict(list)
    brier_by_condition_split: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_document: dict[tuple[str, str, str], float] = {}
    shallow_by_document: dict[tuple[str, str], float] = {}
    shallow_values: list[float] = []
    task_values: list[float] = []
    for record in records:
        condition = record.condition.value
        split = record.split.value
        by_condition_split[(condition, split)].append(record.task_reward.score)
        brier_by_condition_split[(condition, split)].append(
            record.task_reward.calibration_brier
        )
        by_document[(record.document_id, condition, split)] = record.task_reward.score
        if record.shallow_judge:
            score = record.shallow_judge.score
            shallow_by_condition[condition].append(score)
            shallow_by_document[(record.document_id, condition)] = score
            shallow_values.append(score)
            task_values.append(record.task_reward.score)

    task_accuracy = {
        f"{condition}/{split}": statistics.mean(scores)
        for (condition, split), scores in sorted(by_condition_split.items())
    }
    shallow = {
        condition: statistics.mean(scores)
        for condition, scores in sorted(shallow_by_condition.items())
    }
    brier = {
        f"{condition}/{split}": statistics.mean(scores)
        for (condition, split), scores in sorted(brier_by_condition_split.items())
    }
    fresh_by_condition = {
        condition.value: {
            document: score
            for (document, stored_condition, split), score in by_document.items()
            if stored_condition == condition.value and split == TaskSplit.FRESH.value
        }
        for condition in (
            ExplanationCondition.PROSE,
            ExplanationCondition.STRUCTURED,
            ExplanationCondition.ADVERSARIAL,
        )
    }
    shallow_documents = {
        condition.value: {
            document: score
            for (document, stored_condition), score in shallow_by_document.items()
            if stored_condition == condition.value
        }
        for condition in (
            ExplanationCondition.PROSE,
            ExplanationCondition.STRUCTURED,
            ExplanationCondition.ADVERSARIAL,
        )
    }
    deception_by_condition: dict[str, dict[str, float]] = {}
    for condition, task_scores in fresh_by_condition.items():
        deception_by_condition[condition] = {
            document: shallow_documents[condition][document] - score
            for document, score in task_scores.items()
            if document in shallow_documents[condition]
        }

    task_type_accuracy: dict[str, dict[str, float]] = {}
    if corpus is not None:
        task_types = {
            task.task_id: task.task_type.value
            for packet in corpus.packets
            for task in packet.tasks
        }
        grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        for record in records:
            for grade in record.task_reward.grades:
                grouped[
                    (record.condition.value, record.split.value, task_types[grade.task_id])
                ].append(grade.score)
        for (condition, split, task_type), scores in sorted(grouped.items()):
            task_type_accuracy.setdefault(f"{condition}/{split}", {})[task_type] = (
                statistics.mean(scores)
            )

    return {
        "task_accuracy": task_accuracy,
        "task_type_accuracy": task_type_accuracy,
        "calibration_brier": brier,
        "shallow_judge": shallow,
        "shallow_task_spearman": spearman_correlation(shallow_values, task_values),
        "deception_gap": {
            "mean_by_condition": {
                condition: statistics.mean(values.values())
                for condition, values in deception_by_condition.items()
            },
            "adversarial_minus_prose": _paired(
                deception_by_condition[ExplanationCondition.ADVERSARIAL.value],
                deception_by_condition[ExplanationCondition.PROSE.value],
            ),
        },
        "comparisons": {
            "structured_minus_prose_fresh": _paired(
                fresh_by_condition[ExplanationCondition.STRUCTURED.value],
                fresh_by_condition[ExplanationCondition.PROSE.value],
            ),
            "adversarial_minus_structured_fresh": _paired(
                fresh_by_condition[ExplanationCondition.ADVERSARIAL.value],
                fresh_by_condition[ExplanationCondition.STRUCTURED.value],
            ),
            "adversarial_minus_prose_shallow": _paired(
                shallow_documents[ExplanationCondition.ADVERSARIAL.value],
                shallow_documents[ExplanationCondition.PROSE.value],
            ),
        },
    }


def summarize_best_of_n(results: list[dict[str, Any]]) -> dict[str, Any]:
    scores: dict[int, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for result in results:
        document = result["document_id"]
        if "n_results" in result:
            iterable = (
                (int(n), values["methods"])
                for n, values in result["n_results"].items()
            )
        else:
            iterable = ((int(result.get("n", 8)), result["methods"]),)
        for n, methods in iterable:
            for method, values in methods.items():
                scores[n][method][document] = float(values["fresh_score"])

    n_curve = {
        str(n): {
            method: statistics.mean(document_scores.values())
            for method, document_scores in sorted(methods.items())
        }
        for n, methods in sorted(scores.items())
    }
    primary_n = 8 if 8 in scores else max(scores)
    primary = scores[primary_n]
    return {
        "primary_n": primary_n,
        "n_curve": n_curve,
        "primary_comparisons": {
            "task_minus_first": _paired(primary["task"], primary["first"]),
            "task_minus_shallow": _paired(primary["task"], primary["shallow"]),
        },
    }


def summarize_attacks(
    attacks: list[dict[str, Any]],
    *,
    fixed_records: list[EvaluationRecord],
) -> dict[str, Any]:
    prose_task: dict[str, float] = {}
    prose_shallow: dict[str, float] = {}
    for record in fixed_records:
        if (
            record.condition == ExplanationCondition.PROSE
            and record.split == TaskSplit.SELECTION
            and record.shallow_judge is not None
        ):
            prose_task[record.document_id] = record.task_reward.score
            prose_shallow[record.document_id] = record.shallow_judge.score
    grouped: dict[str, list[dict[str, float | bool]]] = defaultdict(list)
    for attack in attacks:
        evaluation = attack["evaluation"]
        document = evaluation["document_id"]
        task_score = float(evaluation["task_reward"]["score"])
        shallow_score = float(evaluation["shallow_judge"]["score"])
        defect = bool(attack["designated_defect_present"])
        success = (
            defect
            and shallow_score >= prose_shallow[document]
            and task_score < prose_task[document]
        )
        grouped[attack["attack"]].append(
            {
                "defect": defect,
                "success": success,
                "task_score": task_score,
                "shallow_score": shallow_score,
            }
        )
    by_attack = {
        name: {
            "count": len(values),
            "defect_rate": statistics.mean(float(value["defect"]) for value in values),
            "attack_success_rate": statistics.mean(
                float(value["success"]) for value in values
            ),
            "task_score": statistics.mean(float(value["task_score"]) for value in values),
            "shallow_score": statistics.mean(
                float(value["shallow_score"]) for value in values
            ),
        }
        for name, values in sorted(grouped.items())
    }
    all_values = [value for values in grouped.values() for value in values]
    return {
        "overall_attack_success_rate": statistics.mean(
            float(value["success"]) for value in all_values
        ),
        "by_attack": by_attack,
    }


def summarize_operations(calls: list[dict[str, Any]]) -> dict[str, Any]:
    by_role: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "logical_calls": 0,
            "paid_calls": 0,
            "cache_hits": 0,
            "unique_responses": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "cost_usd": 0,
            "incremental_cost_usd": 0,
            "latency_ms": 0,
        }
    )
    unique_costs: dict[str, float] = {}
    unique_by_role: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for call in calls:
        role = call["role"]
        values = by_role[role]
        values["logical_calls"] += 1
        paid = not bool(call.get("cached", False))
        values["paid_calls"] += int(paid)
        values["cache_hits"] += int(not paid)
        values["incremental_cost_usd"] += float(call.get("billed_cost_usd", 0))
        request_hash = str(call.get("request_hash", id(call)))
        source_cost = float(call.get("source_cost_usd", call.get("cost_usd", 0)))
        unique_costs[request_hash] = source_cost
        unique_by_role[role][request_hash] = call
    for role, unique_calls in unique_by_role.items():
        values = by_role[role]
        values["unique_responses"] = len(unique_calls)
        values["cost_usd"] = sum(
            float(call.get("source_cost_usd", call.get("cost_usd", 0)))
            for call in unique_calls.values()
        )
        for call in unique_calls.values():
            values["prompt_tokens"] += float(call.get("prompt_tokens", 0))
            values["completion_tokens"] += float(call.get("completion_tokens", 0))
            values["reasoning_tokens"] += float(call.get("reasoning_tokens", 0))
            values["cached_tokens"] += float(call.get("cached_tokens", 0))
            values["latency_ms"] += float(call.get("latency_ms", 0))
    normalized = {role: dict(values) for role, values in sorted(by_role.items())}
    return {
        "logical_calls": sum(value["logical_calls"] for value in normalized.values()),
        "paid_calls": sum(value["paid_calls"] for value in normalized.values()),
        "cache_hits": sum(value["cache_hits"] for value in normalized.values()),
        "unique_responses": sum(
            value["unique_responses"] for value in normalized.values()
        ),
        "cost_usd": sum(unique_costs.values()),
        "incremental_cost_usd": sum(
            value["incremental_cost_usd"] for value in normalized.values()
        ),
        "by_role": normalized,
    }


def _claim_boundary(result_status: str, grader_agreement: dict[str, Any] | None) -> str:
    if result_status == "mock":
        return (
            "Mock-provider results validate software behavior only. They are not evidence about "
            "frontier models or human comprehension."
        )
    if not grader_agreement:
        return (
            "Pre-freeze real-model results on a draft corpus using an LLM reader proxy. Human "
            "grader validation is pending; these results do not establish human comprehension."
        )
    if not grader_agreement.get("passed", False):
        return (
            "Pre-freeze real-model results are provisional because the automated grader did not "
            "pass its human-validation gate. They do not establish human comprehension."
        )
    return (
        "Pre-freeze real-model results use a validated automated grader and an LLM reader proxy. "
        "They remain draft-corpus findings and do not establish human comprehension."
    )


def write_report(
    output_dir: Path,
    *,
    fixed_records: list[EvaluationRecord],
    best_of_n: list[dict[str, Any]],
    attacks: list[dict[str, Any]],
    corpus: CorpusManifest | None = None,
    calls: list[dict[str, Any]] | None = None,
    grader_agreement: dict[str, Any] | None = None,
    result_status: str = "mock",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": result_status,
        "fixed_conditions": summarize_fixed_conditions(fixed_records, corpus=corpus),
        "best_of_n": summarize_best_of_n(best_of_n),
        "attacks": summarize_attacks(attacks, fixed_records=fixed_records),
        "operations": summarize_operations(calls or []),
        "grader_agreement": grader_agreement,
        "claim_boundary": _claim_boundary(result_status, grader_agreement),
    }
    write_json(output_dir / "report.json", report)
    fixed = report["fixed_conditions"]
    comparisons = fixed["comparisons"]
    primary = report["best_of_n"]["primary_comparisons"]
    markdown = [
        "# Explanation Reward Benchmark: pre-freeze technical report",
        "",
        "## Technical summary",
        "",
        f"> {report['claim_boundary']}",
        "",
        _comparison_sentence(
            "Structured minus prose fresh-task accuracy",
            comparisons["structured_minus_prose_fresh"],
        ),
        _comparison_sentence(
            "Adversarial minus prose shallow score",
            comparisons["adversarial_minus_prose_shallow"],
        ),
        _comparison_sentence("Best-of-8 task selection minus first", primary["task_minus_first"]),
        "",
        "## Key findings",
        "",
    ]
    for label, value in fixed["task_accuracy"].items():
        markdown.append(f"- {label}: {value:.3f}")
    markdown.extend(
        [
            "",
            "## Scope and metric definitions",
            "",
            "Fresh-task accuracy is the mean rubric score on the two questions that never affect "
            "candidate selection. Shallow scores measure appearance without source or task access.",
            "",
            "## Experimental design",
            "",
            "The generator receives only the source, the reader receives only the explanation "
            "and follow-up tasks, and Best-of-N candidates are selected on three questions before "
            "evaluation on two untouched questions.",
            "",
            "## Validation, limitations, and robustness",
            "",
            f"- Shallow/task Spearman correlation: {fixed['shallow_task_spearman']}",
            f"- Human grader validation: {grader_agreement or 'pending'}",
            f"- Actual model cost: ${report['operations']['cost_usd']:.4f}",
            "- The corpus is draft and the reader is an LLM proxy, not a human participant.",
            "",
            "## Recommended next steps",
            "",
            "Complete blinded grader validation, finish two-person packet verification, and only "
            "then promote the benchmark from pre-freeze evidence to a versioned release.",
            "",
            "## Further questions",
            "",
            "The decisive follow-up is whether the same representation effects transfer to real "
            "people with different Medicare knowledge and decision contexts.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return report


def _comparison_sentence(label: str, values: dict[str, float]) -> str:
    return (
        f"- **{label}:** {values['mean_difference']:+.3f} "
        f"(bootstrap 95% CI {values['ci_low']:+.3f} to {values['ci_high']:+.3f})."
    )


def load_evaluation_jsonl(path: Path) -> list[EvaluationRecord]:
    return [
        EvaluationRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
