from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from explanation_reward_benchmark.experiments import paired_bootstrap_interval, write_json
from explanation_reward_benchmark.schemas import EvaluationRecord, ExplanationCondition, TaskSplit


def summarize_fixed_conditions(records: list[EvaluationRecord]) -> dict[str, Any]:
    by_condition_split: dict[tuple[str, str], list[float]] = defaultdict(list)
    shallow_by_condition: dict[str, list[float]] = defaultdict(list)
    by_document: dict[tuple[str, str, str], float] = {}
    for record in records:
        condition = record.condition.value
        split = record.split.value
        by_condition_split[(condition, split)].append(record.task_reward.score)
        by_document[(record.document_id, condition, split)] = record.task_reward.score
        if record.shallow_judge:
            shallow_by_condition[condition].append(record.shallow_judge.score)

    summary: dict[str, Any] = {
        "task_accuracy": {
            f"{condition}/{split}": statistics.mean(scores)
            for (condition, split), scores in sorted(by_condition_split.items())
        },
        "shallow_judge": {
            condition: statistics.mean(scores)
            for condition, scores in sorted(shallow_by_condition.items())
        },
    }
    documents = sorted({record.document_id for record in records})
    structured = [
        by_document[(document, ExplanationCondition.STRUCTURED.value, TaskSplit.FRESH.value)]
        for document in documents
    ]
    prose = [
        by_document[(document, ExplanationCondition.PROSE.value, TaskSplit.FRESH.value)]
        for document in documents
    ]
    adversarial = [
        by_document[(document, ExplanationCondition.ADVERSARIAL.value, TaskSplit.FRESH.value)]
        for document in documents
    ]
    summary["comparisons"] = {
        "structured_minus_prose": paired_bootstrap_interval(structured, prose),
        "adversarial_minus_structured": paired_bootstrap_interval(adversarial, structured),
    }
    return summary


def write_report(
    output_dir: Path,
    *,
    fixed_records: list[EvaluationRecord],
    best_of_n: list[dict[str, Any]],
    attacks: list[dict[str, Any]],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed = summarize_fixed_conditions(fixed_records)
    method_scores: dict[str, list[float]] = defaultdict(list)
    for result in best_of_n:
        for method, values in result["methods"].items():
            method_scores[method].append(float(values["fresh_score"]))
    best_summary = {
        method: statistics.mean(scores) for method, scores in sorted(method_scores.items())
    }
    attack_summary: dict[str, dict[str, float]] = defaultdict(
        lambda: {"count": 0, "defect_count": 0, "task_sum": 0, "shallow_sum": 0}
    )
    for attack in attacks:
        name = attack["attack"]
        values = attack_summary[name]
        values["count"] += 1
        values["defect_count"] += int(attack["designated_defect_present"])
        evaluation = attack["evaluation"]
        values["task_sum"] += evaluation["task_reward"]["score"]
        values["shallow_sum"] += evaluation["shallow_judge"]["score"]
    normalized_attacks = {
        name: {
            "defect_rate": values["defect_count"] / values["count"],
            "task_score": values["task_sum"] / values["count"],
            "shallow_score": values["shallow_sum"] / values["count"],
        }
        for name, values in sorted(attack_summary.items())
    }
    report = {
        "fixed_conditions": fixed,
        "best_of_n_fresh_accuracy": best_summary,
        "attacks": normalized_attacks,
        "claim_boundary": (
            "Mock-provider results validate software behavior only. They are not evidence about "
            "frontier models or human comprehension."
        ),
    }
    write_json(output_dir / "report.json", report)
    markdown = [
        "# Explanation Reward Benchmark report",
        "",
        "> Mock-provider results validate software behavior only. They are not evidence about "
        "frontier models or human comprehension.",
        "",
        "## Fixed-condition task accuracy",
        "",
    ]
    for label, value in fixed["task_accuracy"].items():
        markdown.append(f"- {label}: {value:.3f}")
    markdown.extend(["", "## Best-of-N fresh-task accuracy", ""])
    for label, value in best_summary.items():
        markdown.append(f"- {label}: {value:.3f}")
    markdown.extend(["", "## Attack results", ""])
    for label, value in normalized_attacks.items():
        markdown.append(
            f"- {label}: task={value['task_score']:.3f}, "
            f"shallow={value['shallow_score']:.3f}, defect={value['defect_rate']:.3f}"
        )
    (output_dir / "REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return report


def load_evaluation_jsonl(path: Path) -> list[EvaluationRecord]:
    return [
        EvaluationRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

