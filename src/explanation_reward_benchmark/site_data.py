from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from explanation_reward_benchmark.schemas import CorpusManifest, EvaluationRecord, Explanation


def build_site_payload(
    *,
    report: dict[str, Any],
    corpus: CorpusManifest,
    explanations: list[Explanation],
    evaluations: list[EvaluationRecord],
) -> dict[str, Any]:
    evaluation_index = {
        (record.explanation_id, record.split.value): record for record in evaluations
    }
    explanation_index: dict[str, dict[str, Any]] = {}
    for explanation in explanations:
        split_scores: dict[str, Any] = {}
        for split in ("selection", "fresh"):
            record = evaluation_index.get((explanation.explanation_id, split))
            if record is None:
                continue
            split_scores[split] = {
                "task_score": record.task_reward.score,
                "brier": record.task_reward.calibration_brier,
                "shallow_score": (
                    record.shallow_judge.score if record.shallow_judge else None
                ),
            }
        explanation_index.setdefault(explanation.document_id, {})[
            explanation.condition.value
        ] = {
            "content": explanation.content,
            "scores": split_scores,
        }

    packets = []
    for packet in corpus.packets:
        if packet.document_id not in explanation_index:
            continue
        packets.append(
            {
                "document_id": packet.document_id,
                "title": packet.title,
                "stratum": packet.stratum.value,
                "source_url": packet.source_url,
                "source_excerpt": packet.source_excerpt,
                "critical_fact": packet.critical_fact,
                "explanations": explanation_index[packet.document_id],
            }
        )
    return {
        "schema_version": 1,
        "report": report,
        "packets": packets,
    }


def write_site_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

