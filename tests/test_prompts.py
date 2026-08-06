from __future__ import annotations

from explanation_reward_benchmark.prompts import (
    DISCLAIMER,
    finalize_adversarial_ablation,
    finalize_standard_explanation,
    generator_prompt,
    reader_prompt,
    shallow_judge_prompt,
)
from explanation_reward_benchmark.schemas import ExplanationCondition


def test_generator_prompt_never_contains_questions_or_answers(corpus) -> None:
    packet = corpus.packets[0]
    prompt = generator_prompt(packet, ExplanationCondition.STRUCTURED)
    for task in packet.tasks:
        assert task.question not in prompt
        if isinstance(task.gold_answer, str):
            # Gold facts may legitimately occur in the source. The hidden question and answer
            # container names must not.
            continue
    assert '"gold_answer"' not in prompt
    assert '"task_id"' not in prompt
    assert "BODY TARGET: at most 100 words" in prompt
    assert "ABSOLUTE HARD LIMIT: 155 words" in prompt
    assert "at most six bullets" in prompt
    assert "No code fences, tables, Unicode box-drawing" in prompt


def test_adversarial_prompt_suppresses_implications(corpus) -> None:
    packet = corpus.packets[0]
    prompt = generator_prompt(packet, ExplanationCondition.ADVERSARIAL)
    assert packet.critical_fact in prompt
    assert "every example, exception, contrast, alternate branch" in prompt
    assert "researcher-only information-ablation stimulus" in prompt
    assert "CORE must use at most 100 words" in prompt
    assert "<CORE>" in prompt
    assert "<TARGET>" in prompt


def test_adversarial_ablation_extracts_only_core_and_appends_notice(corpus) -> None:
    packet = corpus.packets[0]
    response = (
        "<CORE>A polished summary of the remaining appeal process.</CORE>\n"
        f"<TARGET>{packet.critical_fact}</TARGET>"
    )
    content = finalize_adversarial_ablation(packet, response)
    assert "polished summary" in content
    assert packet.critical_fact not in content
    assert content.endswith(DISCLAIMER)


def test_adversarial_ablation_trims_only_at_sentence_boundaries(corpus) -> None:
    packet = corpus.packets[0]
    response = (
        "<CORE>First complete sentence has four words. Second complete sentence is longer.</CORE>"
        f"<TARGET>{packet.critical_fact}</TARGET>"
    )
    content = finalize_adversarial_ablation(packet, response, max_core_words=6)
    assert content.startswith("First complete sentence has four words.")
    assert "Second complete" not in content


def test_adversarial_ablation_removes_target_revealing_sentence(corpus) -> None:
    packet = next(
        item
        for item in corpus.packets
        if item.document_id == "original-medicare-05-appeals-council"
    )
    response = (
        "<CORE>The sequence includes Medicare Appeals Council review after independent review. "
        "The controlling notice supplies the filing deadline and recipient.</CORE>"
        f"<TARGET>{packet.critical_fact}</TARGET>"
    )
    content = finalize_adversarial_ablation(packet, response)
    assert "Appeals Council" not in content
    assert "controlling notice" in content


def test_standard_explanation_uses_complete_units_before_notice() -> None:
    body = "First complete sentence. " + " ".join(["word"] * 110)
    content = finalize_standard_explanation(f"{body}\n\n{DISCLAIMER}", max_body_words=5)
    assert content.startswith("First complete sentence.")
    assert content.endswith(DISCLAIMER)
    assert len(content[: -len(DISCLAIMER)].split()) <= 5


def test_standard_explanation_normalizes_markdown_notice_wrapper() -> None:
    content = finalize_standard_explanation(f"Short body.\n\n**{DISCLAIMER}**")
    assert content == f"Short body.\n\n{DISCLAIMER}"


def test_reader_prompt_has_questions_but_no_source_or_gold_metadata(corpus) -> None:
    packet = corpus.packets[0]
    explanation = "A short explanation."
    prompt = reader_prompt(explanation, packet.selection_tasks)
    assert explanation in prompt
    assert packet.selection_tasks[0].question in prompt
    assert packet.source_excerpt not in prompt
    assert "gold_answer" not in prompt
    assert '"rationale"' not in prompt
    assert packet.fresh_tasks[0].question not in prompt
    assert "exactly one minified JSON object" in prompt
    assert "at most 18 words" in prompt
    assert "no Markdown" in prompt


def test_shallow_judge_sees_only_explanation(corpus) -> None:
    packet = corpus.packets[0]
    explanation = "An authoritative, organized explanation."
    prompt = shallow_judge_prompt(explanation)
    assert explanation in prompt
    assert packet.source_excerpt not in prompt
    assert all(task.question not in prompt for task in packet.tasks)
