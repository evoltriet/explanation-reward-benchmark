from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from explanation_reward_benchmark.corpus import DEFAULT_CORPUS_PATH, load_corpus
from explanation_reward_benchmark.renderers import structured_markdown_to_svg

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO_ROOT / "artifacts" / "demo"

st.set_page_config(page_title="Explanation Reward Audit", layout="wide")
st.title("Explanation Reward Benchmark")
st.caption(
    "Researcher audit view. No participant data, telemetry, or remote requests are collected."
)

corpus = load_corpus(DEFAULT_CORPUS_PATH)
packet_by_id = {packet.document_id: packet for packet in corpus.packets}
selected_id = st.selectbox(
    "Document packet",
    options=sorted(packet_by_id),
    format_func=lambda value: f"{value} · {packet_by_id[value].title}",
)
packet = packet_by_id[selected_id]

overview, source_tab, tasks_tab, results_tab = st.tabs(
    ["Overview", "Frozen source", "Tasks and review", "Run artifacts"]
)

with overview:
    left, right = st.columns(2)
    with left:
        st.subheader(packet.title)
        st.write(packet.scenario)
        st.warning(packet.disclaimer)
    with right:
        st.metric("Stratum", packet.stratum.value)
        st.metric("Review status", packet.review_status.value)
        st.write(f"Retrieved: {packet.retrieved_at}")
        st.link_button("Open canonical source", packet.source_url)
    st.subheader("Designated critical fact")
    st.write(packet.critical_fact)

with source_tab:
    st.code(packet.source_sha256, language=None)
    st.write(packet.source_excerpt)

with tasks_tab:
    st.write(
        "Selection tasks are available to the reward evaluator but never enter generator prompts. "
        "Fresh tasks are reserved for post-selection evaluation."
    )
    for task in packet.tasks:
        with st.expander(f"{task.split.value} · {task.task_type.value} · {task.task_id}"):
            st.write(task.question)
            st.code(json.dumps(task.gold_answer, indent=2), language="json")
            st.write(task.rationale)
            for citation in task.citations:
                st.caption(f"{citation.source_id}: “{citation.quote}”")
    st.subheader("Human review sign-offs")
    if packet.reviews:
        st.dataframe([review.model_dump(mode="json") for review in packet.reviews])
    else:
        st.info("No human review sign-offs recorded yet.")

with results_tab:
    explanation_path = ARTIFACTS / "explanations.jsonl"
    evaluation_path = ARTIFACTS / "evaluations.jsonl"
    if not explanation_path.exists() or not evaluation_path.exists():
        st.info("Run `explanation-reward demo` to create local audit artifacts.")
    else:
        explanations = [
            json.loads(line)
            for line in explanation_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        evaluations = [
            json.loads(line)
            for line in evaluation_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        document_explanations = [
            item for item in explanations if item["document_id"] == packet.document_id
        ]
        condition = st.selectbox(
            "Condition",
            options=[item["condition"] for item in document_explanations],
        )
        explanation = next(
            item for item in document_explanations if item["condition"] == condition
        )
        st.markdown(explanation["content"])
        if condition == "structured":
            st.markdown(
                structured_markdown_to_svg(explanation["content"]),
                unsafe_allow_html=True,
            )
        matching = [
            item
            for item in evaluations
            if item["explanation_id"] == explanation["explanation_id"]
        ]
        st.json(matching)

