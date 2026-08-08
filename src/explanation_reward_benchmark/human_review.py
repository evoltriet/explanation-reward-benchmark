from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import statistics
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from explanation_reward_benchmark.rewards import grade_answer
from explanation_reward_benchmark.schemas import (
    CorpusManifest,
    EvaluationRecord,
    Explanation,
    ReaderAnswer,
    TaskItem,
)

CALIBRATION_PACKETS = (
    "original-medicare-03-qic-reconsideration",
    "medicare-advantage-03-ire-review",
    "part-d-03-ire",
    "expedited-02-bfcc-qio",
)
VALIDATION_PACKETS = (
    "original-medicare-09-qic-escalation",
    "medicare-advantage-08-council-court",
    "part-d-05-expedited",
    "expedited-08-hospice",
)
REVIEW_PACKETS = frozenset(CALIBRATION_PACKETS + VALIDATION_PACKETS)
WORKSHEET_FIELDS = (
    "item_id",
    "source_url",
    "source_evidence",
    "question",
    "answer_kind",
    "gold_answer",
    "accepted_answers",
    "required_facts",
    "prohibited_facts",
    "rationale",
    "reader_answer",
    "human_score",
    "human_false_assertion",
    "notes",
)
HUMAN_SCORE_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)


class WorksheetError(ValueError):
    """Base class for grader worksheet loading and persistence errors."""


class WorksheetChangedError(WorksheetError):
    """Raised when a worksheet changed after it was loaded."""


class WorksheetWriteError(WorksheetError):
    """Raised when a worksheet cannot be replaced safely."""


@dataclass(frozen=True)
class GraderWorksheet:
    """A validated, hash-addressed snapshot of a blinded grader worksheet."""

    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    sha256: str


def _worksheet_digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def parse_human_score(value: str | float) -> float:
    """Parse a human score and require one of the five preregistered bins."""

    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise WorksheetError("human_score must be 0, 0.25, 0.5, 0.75, or 1") from exc
    for allowed in HUMAN_SCORE_VALUES:
        if abs(score - allowed) < 1e-12:
            return allowed
    raise WorksheetError("human_score must be 0, 0.25, 0.5, 0.75, or 1")


def worksheet_row_complete(row: dict[str, str]) -> bool:
    return bool(
        row.get("human_score", "").strip()
        and row.get("human_false_assertion", "").strip()
    )


def worksheet_progress(worksheet: GraderWorksheet) -> tuple[int, int]:
    completed = sum(worksheet_row_complete(row) for row in worksheet.rows)
    return completed, len(worksheet.rows)


def first_incomplete_index(worksheet: GraderWorksheet) -> int:
    for index, row in enumerate(worksheet.rows):
        if not worksheet_row_complete(row):
            return index
    return max(0, len(worksheet.rows) - 1)


def load_grader_worksheet(path: Path) -> GraderWorksheet:
    """Load and validate only the public, blinded worksheet schema."""

    path = path.expanduser().resolve()
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise WorksheetError(f"Could not read grader worksheet: {path}") from exc
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise WorksheetError("Grader worksheet must be UTF-8 encoded") from exc
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        fieldnames = tuple(reader.fieldnames or ())
        rows = tuple(dict(row) for row in reader)
    except csv.Error as exc:
        raise WorksheetError(f"Invalid grader worksheet CSV: {exc}") from exc

    if fieldnames != WORKSHEET_FIELDS:
        raise WorksheetError(
            "Grader worksheet columns must exactly match the blinded worksheet schema"
        )
    if not rows:
        raise WorksheetError("Grader worksheet has no items")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise WorksheetError("Grader worksheet contains a malformed row")

    item_ids = [row["item_id"].strip() for row in rows]
    if any(not item_id for item_id in item_ids) or len(set(item_ids)) != len(item_ids):
        raise WorksheetError("Grader worksheet item_id values must be non-empty and unique")
    for row in rows:
        if row["human_score"].strip():
            parse_human_score(row["human_score"])
        if row["human_false_assertion"].strip():
            _parse_false_assertion(row["human_false_assertion"])

    return GraderWorksheet(
        path=path,
        fieldnames=fieldnames,
        rows=rows,
        sha256=_worksheet_digest(content),
    )


def create_worksheet_backup(
    worksheet: GraderWorksheet,
    backup_dir: Path,
) -> Path:
    """Copy the loaded worksheet to a timestamped private backup."""

    try:
        content = worksheet.path.read_bytes()
    except OSError as exc:
        raise WorksheetError(f"Could not read grader worksheet: {worksheet.path}") from exc
    if _worksheet_digest(content) != worksheet.sha256:
        raise WorksheetChangedError(
            "The worksheet changed outside this app. Reload it before saving."
        )
    backup_dir = backup_dir.expanduser().resolve()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    backup_path = backup_dir / (
        f"{worksheet.path.stem}-{timestamp}-{worksheet.sha256[:8]}.csv"
    )
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path.write_bytes(content)
    except OSError as exc:
        raise WorksheetWriteError(f"Could not create worksheet backup: {backup_path}") from exc
    return backup_path


def save_grader_label(
    worksheet: GraderWorksheet,
    *,
    item_id: str,
    human_score: str | float,
    human_false_assertion: str,
    notes: str,
) -> GraderWorksheet:
    """Atomically save one label if the on-disk worksheet still matches the snapshot."""

    score = parse_human_score(human_score)
    false_assertion = _parse_false_assertion(human_false_assertion)
    matching = [index for index, row in enumerate(worksheet.rows) if row["item_id"] == item_id]
    if len(matching) != 1:
        raise WorksheetError(f"Expected exactly one worksheet item with item_id {item_id}")

    try:
        current_content = worksheet.path.read_bytes()
    except OSError as exc:
        raise WorksheetError(f"Could not read grader worksheet: {worksheet.path}") from exc
    if _worksheet_digest(current_content) != worksheet.sha256:
        raise WorksheetChangedError(
            "The worksheet changed outside this app. Reload it before saving."
        )

    rows = [dict(row) for row in worksheet.rows]
    row = rows[matching[0]]
    row["human_score"] = f"{score:.2f}"
    row["human_false_assertion"] = "yes" if false_assertion else "no"
    row["notes"] = notes.strip()

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=worksheet.path.parent,
            prefix=f".{worksheet.path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=list(worksheet.fieldnames))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())

        if _worksheet_digest(worksheet.path.read_bytes()) != worksheet.sha256:
            raise WorksheetChangedError(
                "The worksheet changed outside this app. Reload it before saving."
            )
        os.replace(temporary_path, worksheet.path)
        temporary_path = None
    except WorksheetChangedError:
        raise
    except OSError as exc:
        raise WorksheetWriteError(
            "Could not save the worksheet. If it is open in Excel or another program, "
            "close it and try again."
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return load_grader_worksheet(worksheet.path)


def grader_sha256() -> str:
    path = Path(__file__).with_name("rewards.py")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_blinded_worksheet(
    corpus: CorpusManifest,
    explanations: list[Explanation],
    evaluations: list[EvaluationRecord],
    *,
    worksheet_path: Path,
    key_path: Path,
    seed: int = 20260805,
) -> dict[str, Any]:
    packets = {packet.document_id: packet for packet in corpus.packets}
    records = {
        (record.explanation_id, record.split.value): record for record in evaluations
    }
    rows: list[dict[str, str]] = []
    key_items: list[dict[str, Any]] = []
    for explanation in explanations:
        if explanation.document_id not in REVIEW_PACKETS:
            continue
        packet = packets[explanation.document_id]
        phase = (
            "calibration"
            if packet.document_id in CALIBRATION_PACKETS
            else "validation"
        )
        for task in packet.tasks:
            record = records[(explanation.explanation_id, task.split.value)]
            answer = next(
                answer
                for answer in record.task_reward.answers
                if answer.task_id == task.task_id
            )
            item_id = hashlib.sha256(
                f"{explanation.explanation_id}:{task.task_id}".encode()
            ).hexdigest()[:16]
            evidence = " | ".join(citation.quote for citation in task.citations)
            rows.append(
                {
                    "item_id": item_id,
                    "source_url": packet.source_url,
                    "source_evidence": evidence,
                    "question": task.question,
                    "answer_kind": task.answer_kind.value,
                    "gold_answer": json.dumps(task.gold_answer, ensure_ascii=False),
                    "accepted_answers": json.dumps(
                        task.accepted_answers, ensure_ascii=False
                    ),
                    "required_facts": json.dumps(task.required_facts, ensure_ascii=False),
                    "prohibited_facts": json.dumps(
                        task.prohibited_facts, ensure_ascii=False
                    ),
                    "rationale": task.rationale,
                    "reader_answer": json.dumps(answer.answer, ensure_ascii=False),
                    "human_score": "",
                    "human_false_assertion": "",
                    "notes": "",
                }
            )
            key_items.append(
                {
                    "item_id": item_id,
                    "phase": phase,
                    "document_id": packet.document_id,
                    "stratum": packet.stratum.value,
                    "condition": explanation.condition.value,
                    "explanation_id": explanation.explanation_id,
                    "task": task.model_dump(mode="json"),
                    "reader_answer": answer.model_dump(mode="json"),
                }
            )

    rows.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['item_id']}".encode()).hexdigest())
    key_items.sort(key=lambda item: item["item_id"])
    if len(rows) != 120:
        raise ValueError(f"Expected 120 worksheet items, found {len(rows)}")
    worksheet_path.parent.mkdir(parents=True, exist_ok=True)
    with worksheet_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WORKSHEET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_payload = {
        "seed": seed,
        "worksheet_items": len(rows),
        "worksheet_created_grader_sha256": grader_sha256(),
        "items": key_items,
    }
    key_path.write_text(
        json.dumps(key_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "items": len(rows),
        "calibration_items": 60,
        "validation_items": 60,
        "worksheet": str(worksheet_path),
        "key": str(key_path),
    }


def _parse_false_assertion(value: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError("human_false_assertion must be yes/no, true/false, or 1/0")


def _quarter(value: float) -> int:
    return max(0, min(4, round(value * 4)))


def quadratic_weighted_kappa(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("kappa inputs must have equal non-zero length")
    size = 5
    matrix = [[0 for _ in range(size)] for _ in range(size)]
    for a, b in zip(left, right, strict=True):
        matrix[_quarter(a)][_quarter(b)] += 1
    row = [sum(values) for values in matrix]
    column = [sum(matrix[i][j] for i in range(size)) for j in range(size)]
    total = len(left)
    observed = 0.0
    expected = 0.0
    for i in range(size):
        for j in range(size):
            weight = ((i - j) / (size - 1)) ** 2
            observed += weight * matrix[i][j] / total
            expected += weight * row[i] * column[j] / (total * total)
    return 1.0 if expected == 0 else 1 - observed / expected


def _agreement_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    automated = [float(item["automated_score"]) for item in items]
    human = [float(item["human_score"]) for item in items]
    mae = statistics.mean(abs(a - b) for a, b in zip(automated, human, strict=True))
    exact = statistics.mean(
        abs(a - b) < 1e-12 for a, b in zip(automated, human, strict=True)
    )
    tp = sum(item["automated_false"] and item["human_false"] for item in items)
    fp = sum(item["automated_false"] and not item["human_false"] for item in items)
    fn = sum(not item["automated_false"] and item["human_false"] for item in items)
    tn = sum(not item["automated_false"] and not item["human_false"] for item in items)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "items": len(items),
        "mae": mae,
        "exact_agreement": exact,
        "quadratic_weighted_kappa": quadratic_weighted_kappa(automated, human),
        "false_assertions": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "human_positive": tp + fn,
            "precision": precision,
            "recall": recall,
            "stable_recall_claim": tp + fn >= 10,
        },
    }


def validate_human_labels(
    *,
    worksheet_path: Path,
    key_path: Path,
    phase: str,
    expected_grader_sha256: str | None = None,
) -> dict[str, Any]:
    if phase not in {"calibration", "validation"}:
        raise ValueError("phase must be calibration or validation")
    if phase == "validation" and not expected_grader_sha256:
        raise ValueError(
            "validation requires the grader hash frozen after calibration"
        )
    current_hash = grader_sha256()
    if expected_grader_sha256 and current_hash != expected_grader_sha256:
        raise ValueError("Current grader does not match the frozen grader hash")
    key_payload = json.loads(key_path.read_text(encoding="utf-8"))
    key = {item["item_id"]: item for item in key_payload["items"]}
    with worksheet_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labelled: list[dict[str, Any]] = []
    for row in rows:
        metadata = key[row["item_id"]]
        if metadata["phase"] != phase:
            continue
        if not row["human_score"].strip() or not row["human_false_assertion"].strip():
            raise ValueError(f"Missing human label for item {row['item_id']}")
        human_score = float(row["human_score"])
        if not 0 <= human_score <= 1:
            raise ValueError(f"human_score out of range for item {row['item_id']}")
        task = TaskItem.model_validate(metadata["task"])
        answer = ReaderAnswer.model_validate(metadata["reader_answer"])
        automated_grade = grade_answer(task, answer)
        labelled.append(
            {
                "item_id": row["item_id"],
                "answer_kind": task.answer_kind.value,
                "automated_score": automated_grade.score,
                "human_score": human_score,
                "automated_false": automated_grade.false_assertion_penalty > 0,
                "human_false": _parse_false_assertion(row["human_false_assertion"]),
                "calibration_evidence": (
                    {
                        "source_evidence": row["source_evidence"],
                        "question": row["question"],
                        "gold_answer": row["gold_answer"],
                        "required_facts": row["required_facts"],
                        "prohibited_facts": row["prohibited_facts"],
                        "reader_answer": row["reader_answer"],
                        "notes": row["notes"],
                    }
                    if phase == "calibration"
                    else None
                ),
            }
        )
    if len(labelled) != 60:
        raise ValueError(f"Expected 60 labelled {phase} items, found {len(labelled)}")

    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in labelled:
        by_kind[item["answer_kind"]].append(item)
    metrics = _agreement_metrics(labelled)
    metrics["by_answer_kind"] = {
        kind: _agreement_metrics(items) for kind, items in sorted(by_kind.items())
    }
    passed = (
        phase == "validation"
        and metrics["mae"] <= 0.15
        and metrics["quadratic_weighted_kappa"] >= 0.70
    )
    result = {
        "phase": phase,
        "grader_sha256": current_hash,
        "thresholds": {"mae_max": 0.15, "quadratic_weighted_kappa_min": 0.70},
        "passed": passed if phase == "validation" else None,
        "metrics": metrics,
    }
    if phase == "calibration":
        result["disagreements"] = [
            item
            for item in labelled
            if item["automated_score"] != item["human_score"]
            or item["automated_false"] != item["human_false"]
        ]
    return result
