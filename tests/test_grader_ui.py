from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from explanation_reward_benchmark import cli
from explanation_reward_benchmark.human_review import (
    WORKSHEET_FIELDS,
    WorksheetChangedError,
    WorksheetError,
    WorksheetWriteError,
    create_worksheet_backup,
    first_incomplete_index,
    load_grader_worksheet,
    parse_human_score,
    save_grader_label,
    worksheet_progress,
)


def _worksheet_row(index: int) -> dict[str, str]:
    return {
        "item_id": f"item-{index}",
        "source_url": "https://example.gov/source",
        "source_evidence": f'Evidence {index}, including "quoted text".\nSecond line.',
        "question": f"What should the person do in scenario {index}?",
        "answer_kind": "short",
        "gold_answer": '"File the appeal"',
        "accepted_answers": '["appeal", "request review"]',
        "required_facts": '["act before the deadline"]',
        "prohibited_facts": '["wait indefinitely"]',
        "rationale": "The evidence identifies the required next step.",
        "reader_answer": '"The person should request review."',
        "human_score": "",
        "human_false_assertion": "",
        "notes": "",
    }


def _write_worksheet(path: Path, *, rows: int = 3) -> list[dict[str, str]]:
    values = [_worksheet_row(index) for index in range(rows)]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WORKSHEET_FIELDS)
        writer.writeheader()
        writer.writerows(values)
    return values


@pytest.mark.parametrize("value", ["0", "0.25", "0.50", "0.75", "1.00", 1.0])
def test_human_score_accepts_only_preregistered_bins(value: str | float) -> None:
    assert parse_human_score(value) in {0.0, 0.25, 0.5, 0.75, 1.0}


@pytest.mark.parametrize("value", ["", "0.1", "0.3", "1.1", "not-a-score"])
def test_human_score_rejects_invalid_values(value: str) -> None:
    with pytest.raises(WorksheetError, match="human_score"):
        parse_human_score(value)


def test_worksheet_schema_and_atomic_label_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "grader.csv"
    original = _write_worksheet(path)
    worksheet = load_grader_worksheet(path)
    assert worksheet_progress(worksheet) == (0, 3)
    assert first_incomplete_index(worksheet) == 0

    updated = save_grader_label(
        worksheet,
        item_id="item-0",
        human_score=0.75,
        human_false_assertion="no",
        notes="Close paraphrase, with a small omission.",
    )
    assert worksheet_progress(updated) == (1, 3)
    assert first_incomplete_index(updated) == 1
    assert updated.rows[0]["human_score"] == "0.75"
    assert updated.rows[0]["human_false_assertion"] == "no"
    assert updated.rows[0]["notes"] == "Close paraphrase, with a small omission."
    assert updated.rows[0]["source_evidence"] == original[0]["source_evidence"]
    assert tuple(updated.rows[0]) == WORKSHEET_FIELDS
    assert [row["item_id"] for row in updated.rows] == ["item-0", "item-1", "item-2"]
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert not list(tmp_path.glob("*.tmp"))


def test_worksheet_rejects_nonblinded_or_malformed_schema(tmp_path: Path) -> None:
    path = tmp_path / "grader.csv"
    row = _worksheet_row(0) | {"condition": "adversarial"}
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*WORKSHEET_FIELDS, "condition"])
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(WorksheetError, match="blinded worksheet schema"):
        load_grader_worksheet(path)


def test_backup_is_timestamped_and_byte_identical(tmp_path: Path) -> None:
    path = tmp_path / "grader.csv"
    _write_worksheet(path)
    worksheet = load_grader_worksheet(path)
    backup = create_worksheet_backup(worksheet, tmp_path / "private" / "backups")
    assert backup.is_file()
    assert worksheet.sha256[:8] in backup.name
    assert backup.read_bytes() == path.read_bytes()


def test_external_change_is_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "grader.csv"
    _write_worksheet(path)
    worksheet = load_grader_worksheet(path)
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(WorksheetChangedError, match="changed outside"):
        save_grader_label(
            worksheet,
            item_id="item-0",
            human_score=1,
            human_false_assertion="no",
            notes="",
        )
    with pytest.raises(WorksheetChangedError, match="changed outside"):
        create_worksheet_backup(worksheet, tmp_path / "backups")


def test_locked_file_error_preserves_original_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "grader.csv"
    _write_worksheet(path)
    worksheet = load_grader_worksheet(path)
    original = path.read_bytes()

    def locked_replace(source: Path, destination: Path) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr("explanation_reward_benchmark.human_review.os.replace", locked_replace)
    with pytest.raises(WorksheetWriteError, match="open in Excel"):
        save_grader_label(
            worksheet,
            item_id="item-0",
            human_score=1,
            human_false_assertion="no",
            notes="keep this selection",
        )
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def test_streamlit_labeler_is_blinded_and_saves_one_item(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worksheet_path = tmp_path / "grader.csv"
    _write_worksheet(worksheet_path, rows=2)
    backup_dir = tmp_path / "private" / "backups"
    monkeypatch.setenv("EXPLANATION_REWARD_GRADER_WORKSHEET", str(worksheet_path))
    monkeypatch.setenv("EXPLANATION_REWARD_GRADER_BACKUP_DIR", str(backup_dir))

    app = AppTest.from_file(
        str(repo_root / "src" / "explanation_reward_benchmark" / "grader_app.py"),
        default_timeout=10,
    ).run()
    assert not app.exception
    assert app.title[0].value == "Grader Spot-Check"
    assert any("0 / 2 items labeled" in caption.value for caption in app.caption)
    assert "human_score" in " ".join(markdown.value for markdown in app.markdown)
    rendered = " ".join(
        str(element.value)
        for collection in (app.markdown, app.caption, app.info)
        for element in collection
    )
    assert "adversarial" not in rendered
    assert "openai/gpt" not in rendered
    assert "calibration" not in rendered
    assert _button(app, "Save & Next").disabled

    app.radio[0].set_value(0.75)
    app.radio[1].set_value("no")
    app.text_area[0].set_value("Minor omission.")
    app = _button(app, "Save & Next").click().run()
    assert not app.exception
    assert any("Saved item item-0" in message.value for message in app.success)

    saved = load_grader_worksheet(worksheet_path)
    assert saved.rows[0]["human_score"] == "0.75"
    assert saved.rows[0]["human_false_assertion"] == "no"
    assert saved.rows[0]["notes"] == "Minor omission."
    assert len(list(backup_dir.glob("*.csv"))) == 1

    app.radio[0].set_value(1.0)
    app.radio[1].set_value("yes")
    app = _button(app, "Save & Next").click().run()
    assert not app.exception
    assert any("All items are labeled" in message.value for message in app.success)
    assert worksheet_progress(load_grader_worksheet(worksheet_path)) == (2, 2)
    assert len(list(backup_dir.glob("*.csv"))) == 1


def test_streamlit_skip_and_previous_do_not_write(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worksheet_path = tmp_path / "grader.csv"
    _write_worksheet(worksheet_path, rows=2)
    original = worksheet_path.read_bytes()
    monkeypatch.setenv("EXPLANATION_REWARD_GRADER_WORKSHEET", str(worksheet_path))
    monkeypatch.setenv(
        "EXPLANATION_REWARD_GRADER_BACKUP_DIR", str(tmp_path / "backups")
    )
    app = AppTest.from_file(
        str(repo_root / "src" / "explanation_reward_benchmark" / "grader_app.py"),
        default_timeout=10,
    ).run()
    app = _button(app, "Skip →").click().run()
    assert "Item 2 of 2" in app.subheader[0].value
    app = _button(app, "← Previous").click().run()
    assert "Item 1 of 2" in app.subheader[0].value
    assert worksheet_path.read_bytes() == original


def test_cli_grader_ui_passes_paths_to_streamlit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worksheet = tmp_path / "grader.csv"
    _write_worksheet(worksheet, rows=1)
    backup_dir = tmp_path / "backups"
    called: dict[str, object] = {}

    def fake_run(command, **kwargs) -> None:
        called["command"] = command
        called["kwargs"] = kwargs

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    result = cli.command_grader_ui(
        argparse.Namespace(worksheet=str(worksheet), backup_dir=str(backup_dir))
    )
    assert result == 0
    assert called["command"][1:4] == ["-m", "streamlit", "run"]
    environment = called["kwargs"]["env"]
    assert environment["EXPLANATION_REWARD_GRADER_WORKSHEET"] == str(worksheet.resolve())
    assert environment["EXPLANATION_REWARD_GRADER_BACKUP_DIR"] == str(
        backup_dir.resolve()
    )


def test_committed_120_item_worksheet_round_trips_from_copy(
    repo_root: Path, tmp_path: Path
) -> None:
    source = (
        repo_root
        / "results"
        / "pre-freeze-openrouter-balanced-v1"
        / "grader-spotcheck.csv"
    )
    worksheet_path = tmp_path / "grader-spotcheck.csv"
    shutil.copyfile(source, worksheet_path)
    worksheet = load_grader_worksheet(worksheet_path)
    assert len(worksheet.rows) == 120
    first_item = worksheet.rows[0]["item_id"]
    worksheet = save_grader_label(
        worksheet,
        item_id=first_item,
        human_score=0.5,
        human_false_assertion="no",
        notes="Round-trip test.",
    )
    assert worksheet_progress(worksheet) == (1, 120)
    assert [row["item_id"] for row in worksheet.rows] == [
        row["item_id"] for row in load_grader_worksheet(source).rows
    ]
