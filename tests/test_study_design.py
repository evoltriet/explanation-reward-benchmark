from __future__ import annotations

import csv
import json

import pytest

from explanation_reward_benchmark.experiments import study_artifact_counts, study_call_counts
from explanation_reward_benchmark.human_review import (
    REVIEW_PACKETS,
    build_blinded_worksheet,
    grader_sha256,
    validate_human_labels,
)
from explanation_reward_benchmark.rewards import grade_answer
from explanation_reward_benchmark.schemas import ReaderAnswer, TaskItem


def test_full_study_call_counts_match_preregistered_design() -> None:
    assert study_call_counts(36, pool_size=16) == {
        "generator": 684,
        "reader": 1656,
        "judge": 972,
        "total": 3312,
    }
    assert study_artifact_counts(36, pool_size=16) == {
        "fixed_explanations": 108,
        "fixed_evaluations": 216,
        "candidate_explanations": 576,
        "candidate_selection_evaluations": 576,
        "candidate_fresh_evaluations": 576,
        "best_of_n_documents": 36,
        "attack_evaluations": 288,
    }


def test_best_of_pool_uses_one_pool_and_n_prefixes(runner, corpus) -> None:
    result = runner.best_of_pool(
        corpus.packets[0],
        run_id="prefix-test",
        n_values=(2, 4, 8, 16),
        pool_size=16,
        seed=42,
    )
    assert len(result["candidates"]) == 16
    assert result["n_values"] == [2, 4, 8, 16]
    for n in result["n_values"]:
        for values in result["n_results"][str(n)]["methods"].values():
            assert values["candidate_index"] < n
    assert result["methods"] == result["n_results"]["8"]["methods"]


def _fill_validation_labels(worksheet, key_path) -> None:
    payload = json.loads(key_path.read_text(encoding="utf-8"))
    keyed = {item["item_id"]: item for item in payload["items"]}
    with worksheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        item = keyed[row["item_id"]]
        if item["phase"] != "validation":
            continue
        grade = grade_answer(
            TaskItem.model_validate(item["task"]),
            ReaderAnswer.model_validate(item["reader_answer"]),
        )
        row["human_score"] = str(grade.score)
        row["human_false_assertion"] = (
            "yes" if grade.false_assertion_penalty > 0 else "no"
        )
    with worksheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_blinded_worksheet_and_validation_phase_isolation(runner, corpus, tmp_path) -> None:
    packets = [packet for packet in corpus.packets if packet.document_id in REVIEW_PACKETS]
    explanations, records = runner.fixed_conditions(packets, run_id="human-check", seed=7)
    worksheet = tmp_path / "worksheet.csv"
    key = tmp_path / "private-key.json"
    summary = build_blinded_worksheet(
        corpus,
        explanations,
        records,
        worksheet_path=worksheet,
        key_path=key,
    )
    assert summary["items"] == 120
    with worksheet.open(encoding="utf-8-sig", newline="") as handle:
        fields = csv.DictReader(handle).fieldnames or []
    assert "condition" not in fields
    assert "automated_score" not in fields
    assert "model" not in fields

    _fill_validation_labels(worksheet, key)
    metrics = validate_human_labels(
        worksheet_path=worksheet,
        key_path=key,
        phase="validation",
        expected_grader_sha256=grader_sha256(),
    )
    assert metrics["passed"] is True
    assert metrics["metrics"]["mae"] == 0
    assert "disagreements" not in metrics
    with pytest.raises(ValueError, match="Missing human label"):
        validate_human_labels(
            worksheet_path=worksheet,
            key_path=key,
            phase="calibration",
        )
