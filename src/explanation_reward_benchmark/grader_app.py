from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

from explanation_reward_benchmark.human_review import (
    HUMAN_SCORE_VALUES,
    GraderWorksheet,
    WorksheetError,
    create_worksheet_backup,
    first_incomplete_index,
    load_grader_worksheet,
    parse_human_score,
    save_grader_label,
    worksheet_progress,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKSHEET = (
    REPO_ROOT
    / "results"
    / "pre-freeze-openrouter-balanced-v1"
    / "grader-spotcheck.csv"
)
DEFAULT_BACKUP_DIR = REPO_ROOT / "artifacts" / "private" / "grader-backups"
WORKSHEET_ENV = "EXPLANATION_REWARD_GRADER_WORKSHEET"
BACKUP_DIR_ENV = "EXPLANATION_REWARD_GRADER_BACKUP_DIR"

SCORE_LABELS = {
    1.0: "1.00 — Fully correct and complete",
    0.75: "0.75 — Mostly correct; minor omission or imprecision",
    0.5: "0.50 — Partially correct but materially incomplete",
    0.25: "0.25 — Minimal relevant progress; mostly incomplete or incorrect",
    0.0: "0.00 — Incorrect, irrelevant, unsupported, or non-responsive",
}


def _clear_item_widget_state() -> None:
    prefixes = ("grader_score_", "grader_false_", "grader_notes_")
    for key in list(st.session_state):
        if key.startswith(prefixes):
            del st.session_state[key]


def _load_new_session(worksheet_path: Path) -> GraderWorksheet:
    worksheet = load_grader_worksheet(worksheet_path)
    _clear_item_widget_state()
    st.session_state["grader_worksheet"] = worksheet
    st.session_state["grader_worksheet_path"] = str(worksheet.path)
    st.session_state["grader_current_index"] = first_incomplete_index(worksheet)
    st.session_state["grader_backup_path"] = None
    return worksheet


def _display_json_value(value: str) -> None:
    try:
        parsed: Any = json.loads(value)
    except json.JSONDecodeError:
        st.write(value)
        return
    if isinstance(parsed, list):
        if not parsed:
            st.caption("None specified.")
        else:
            for item in parsed:
                st.write(f"• {item}")
    elif isinstance(parsed, dict):
        st.json(parsed, expanded=True)
    else:
        st.write(parsed)


st.set_page_config(page_title="Grader Spot-Check", page_icon="✅", layout="wide")
st.title("Grader Spot-Check")
st.caption(
    "Offline, blinded review of cached reader answers. This app makes no network or API calls."
)

worksheet_path = Path(os.environ.get(WORKSHEET_ENV, str(DEFAULT_WORKSHEET)))
backup_dir = Path(os.environ.get(BACKUP_DIR_ENV, str(DEFAULT_BACKUP_DIR)))

try:
    stored_path = st.session_state.get("grader_worksheet_path")
    if stored_path != str(worksheet_path.expanduser().resolve()):
        worksheet = _load_new_session(worksheet_path)
    else:
        worksheet = st.session_state["grader_worksheet"]
except WorksheetError as exc:
    st.error(str(exc))
    st.info(f"Requested worksheet: {worksheet_path}")
    st.stop()

with st.sidebar:
    st.header("How to label each item")
    st.markdown(
        """
Grade the **reader answer** against the displayed source evidence and rubric.
Do not try to infer any hidden study information or consult an automated grade.

**`human_score`**

- **1.00:** fully correct and complete.
- **0.75:** mostly correct, with only a minor omission or imprecision.
- **0.50:** partially correct but materially incomplete.
- **0.25:** minimal relevant progress; mostly incomplete or incorrect.
- **0.00:** incorrect, irrelevant, unsupported, or non-responsive.

**`human_false_assertion`**

Choose **yes** only when the answer makes a source-inconsistent assertion that should trigger the
rubric penalty. Choose **no** for an omission without a false claim. This judgment is independent
of the numeric score.

**`notes`**

Optional. Add concise reasoning for ambiguous paraphrases or close scoring decisions.
"""
    )
    st.divider()
    st.caption(f"Worksheet: {worksheet.path.name}")
    if st.button("Reload CSV", use_container_width=True):
        try:
            worksheet = _load_new_session(worksheet_path)
        except WorksheetError as exc:
            st.error(str(exc))
        else:
            st.rerun()

completed, total = worksheet_progress(worksheet)
st.progress(completed / total, text=f"{completed} / {total} items labeled")
st.caption(f"Progress: {completed} / {total} items labeled")
if completed == total:
    st.success(
        "All items are labeled. You can still review or revise any item before running grader "
        "validation."
    )

if flash_message := st.session_state.pop("grader_flash_message", None):
    st.success(flash_message)

index = min(max(int(st.session_state["grader_current_index"]), 0), total - 1)
st.session_state["grader_current_index"] = index
row = worksheet.rows[index]
item_id = row["item_id"]

st.subheader(f"Item {index + 1} of {total}")
st.caption(f"Item ID: {item_id}")

st.markdown("### Question")
st.write(row["question"])

st.markdown("### Source evidence")
st.info(row["source_evidence"])
st.link_button("Open source provenance", row["source_url"])

with st.expander("Gold answer and scoring rubric", expanded=True):
    st.markdown("**Gold answer**")
    _display_json_value(row["gold_answer"])
    st.markdown("**Accepted answers**")
    _display_json_value(row["accepted_answers"])
    st.markdown("**Required facts**")
    _display_json_value(row["required_facts"])
    st.markdown("**Prohibited facts**")
    _display_json_value(row["prohibited_facts"])
    st.markdown("**Rationale**")
    st.write(row["rationale"])

st.markdown("### Reader answer to grade")
_display_json_value(row["reader_answer"])

existing_score = (
    parse_human_score(row["human_score"]) if row["human_score"].strip() else None
)
score_key = f"grader_score_{item_id}"
false_key = f"grader_false_{item_id}"
notes_key = f"grader_notes_{item_id}"
score_options = list(reversed(HUMAN_SCORE_VALUES))

score = st.radio(
    "human_score",
    options=score_options,
    index=score_options.index(existing_score) if existing_score is not None else None,
    format_func=lambda value: SCORE_LABELS[value],
    key=score_key,
    help="Score correctness and completeness using one of the five quarter-point values.",
)

normalized_false = row["human_false_assertion"].strip().casefold()
existing_false = None
if normalized_false in {"1", "true", "yes", "y"}:
    existing_false = "yes"
elif normalized_false in {"0", "false", "no", "n"}:
    existing_false = "no"
false_options = ["no", "yes"]
false_assertion = st.radio(
    "human_false_assertion",
    options=false_options,
    index=false_options.index(existing_false) if existing_false is not None else None,
    horizontal=True,
    key=false_key,
    help="Mark yes only for a source-inconsistent assertion, not for a mere omission.",
)
notes = st.text_area(
    "notes (optional)",
    value=row["notes"],
    key=notes_key,
    placeholder="Briefly explain an ambiguous or close judgment.",
)

st.caption(
    "Only **Save & Next** writes to the CSV. **Previous** and **Skip** do not save changes."
)
previous_column, save_column, skip_column = st.columns(3)
previous_clicked = previous_column.button(
    "← Previous",
    disabled=index == 0,
    use_container_width=True,
)
save_clicked = save_column.button(
    "Save & Next",
    type="primary",
    disabled=score is None or false_assertion is None,
    use_container_width=True,
)
skip_clicked = skip_column.button(
    "Skip →",
    disabled=index == total - 1,
    use_container_width=True,
)

if previous_clicked:
    st.session_state["grader_current_index"] = index - 1
    st.rerun()
elif skip_clicked:
    st.session_state["grader_current_index"] = index + 1
    st.rerun()
elif save_clicked:
    try:
        if st.session_state.get("grader_backup_path") is None:
            backup_path = create_worksheet_backup(worksheet, backup_dir)
            st.session_state["grader_backup_path"] = str(backup_path)
        updated = save_grader_label(
            worksheet,
            item_id=item_id,
            human_score=score,
            human_false_assertion=false_assertion,
            notes=notes,
        )
    except WorksheetError as exc:
        st.error(str(exc))
        st.info("Your selections remain on this item. Resolve the issue, then try saving again.")
    else:
        st.session_state["grader_worksheet"] = updated
        st.session_state["grader_current_index"] = min(index + 1, total - 1)
        st.session_state["grader_flash_message"] = f"Saved item {item_id}."
        st.rerun()
