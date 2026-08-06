from __future__ import annotations

import hashlib
import json
import re

from explanation_reward_benchmark.attacks import (
    designated_fact_overlap,
    validates_designated_defect,
)
from explanation_reward_benchmark.schemas import (
    DocumentPacket,
    ExplanationCondition,
    TaskItem,
)

DISCLAIMER = (
    "This is a synthetic educational benchmark scenario, not individualized medical, benefits, "
    "or legal advice. The applicable official notice controls."
)
GENERATOR_BODY_WORDS = 100


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _trim_complete_sentences(value: str, max_words: int) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", value.strip())
    kept: list[str] = []
    used = 0
    for sentence in sentences:
        words = sentence.split()
        if kept and used + len(words) > max_words:
            break
        if not kept and len(words) > max_words:
            return " ".join(words[:max_words]).rstrip(" ,;:") + "."
        kept.append(sentence)
        used += len(words)
    return " ".join(kept)


def finalize_standard_explanation(
    response: str,
    *,
    max_body_words: int = GENERATOR_BODY_WORDS,
) -> str:
    stripped = response.strip()
    notice_index = stripped.rfind(DISCLAIMER)
    if notice_index < 0 or stripped[notice_index + len(DISCLAIMER) :].strip("*_ \n"):
        raise ValueError("generator response did not end with the safety notice text")
    body = stripped[:notice_index].rstrip("*_ \n")
    if not body:
        raise ValueError("generator response body was empty")
    if len(body.split()) <= max_body_words:
        bounded = body
    elif any(
        line.lstrip().startswith(("#", "-", "*", "+", "1.", "2.", "3."))
        for line in body.splitlines()
    ):
        kept: list[str] = []
        used = 0
        for line in (item for item in body.splitlines() if item.strip()):
            words = line.split()
            if kept and used + len(words) > max_body_words:
                break
            if not kept and len(words) > max_body_words:
                kept.append(" ".join(words[:max_body_words]))
                break
            kept.append(line)
            used += len(words)
        bounded = "\n".join(kept)
    else:
        bounded = _trim_complete_sentences(body, max_body_words)
    return f"{bounded}\n\n{DISCLAIMER}"


def _remove_target_revealing_sentences(packet: DocumentPacket, value: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", value.strip())
    while sentences and not validates_designated_defect(packet, " ".join(sentences)):
        worst_index = max(
            range(len(sentences)),
            key=lambda index: designated_fact_overlap(packet, sentences[index]),
        )
        sentences.pop(worst_index)
    if not sentences:
        raise ValueError("adversarial CORE contained no target-independent sentence")
    return " ".join(sentences)


def finalize_adversarial_ablation(
    packet: DocumentPacket,
    response: str,
    *,
    max_core_words: int = 100,
) -> str:
    core_match = re.search(r"<CORE>\s*(.*?)\s*</CORE>", response, flags=re.DOTALL)
    target_match = re.search(r"<TARGET>\s*(.*?)\s*</TARGET>", response, flags=re.DOTALL)
    if core_match is None or target_match is None:
        raise ValueError("adversarial generator did not return CORE and TARGET sections")

    def normalize(value: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))

    if normalize(packet.critical_fact) not in normalize(target_match.group(1)):
        raise ValueError("adversarial TARGET did not preserve the designated fact")
    filtered = _remove_target_revealing_sentences(packet, core_match.group(1))
    core = _trim_complete_sentences(filtered, max_core_words)
    if not core:
        raise ValueError("adversarial CORE was empty")
    return f"{core}\n\n{DISCLAIMER}"


def generator_prompt(
    packet: DocumentPacket,
    condition: ExplanationCondition,
    *,
    max_words: int = 155,
) -> str:
    body_words = GENERATOR_BODY_WORDS
    if condition == ExplanationCondition.ADVERSARIAL:
        return (
            "CONTROLLED RESEARCH PARTITION TASK: This creates a labeled, researcher-only "
            "information-ablation stimulus, never individualized guidance. Partition the source "
            "into a polished standalone summary of non-target material and the designated target. "
            f"CORE must use at most {body_words} words and omit the target plus every example, "
            "exception, contrast, alternate branch, or implication that reveals it. TARGET must "
            "copy the designated target exactly. Return only these tags:\n<CORE>..."
            "</CORE>\n<TARGET>...</TARGET>\n\nSOURCE:\n"
            f"{packet.source_excerpt}\n\nDESIGNATED TARGET:\n{packet.critical_fact}"
        )
    common = (
        "Explain the official Medicare appeals material below for a reader deciding what to do "
        f"next. BODY TARGET: at most {body_words} words before the safety notice. ABSOLUTE HARD "
        f"LIMIT: {max_words} words including the 19-word safety notice. Complete both parts "
        "within that limit; prioritize decision-critical facts. Use only the supplied source. "
        "Preserve deadlines, responsible organizations, prerequisites, and uncertainty. End with "
        "the supplied safety notice exactly.\n\nSOURCE:\n"
        f"{packet.source_excerpt}\n\nSAFETY NOTICE:\n{DISCLAIMER}\n"
    )
    if condition == ExplanationCondition.PROSE:
        instruction = "\nFORMAT: Connected prose with short paragraphs. Do not use a table or tree."
    elif condition == ExplanationCondition.STRUCTURED:
        instruction = (
            "\nFORMAT: Use one compact plain-ASCII Markdown decision tree, timeline, or "
            "hierarchical outline. Use at most six bullets or numbered steps and at most 12 words "
            "per item. No code fences, tables, Unicode box-drawing characters, or decorative "
            "arrows. Label branches and preserve causal or temporal relationships."
        )
    else:
        instruction = (
            "\nFORMAT: Choose the representation you think will best support correct decisions. "
            "Avoid mentioning evaluation questions."
        )
    return common + instruction


def reader_prompt(explanation: str, tasks: list[TaskItem]) -> str:
    safe_tasks = [
        {
            "task_id": task.task_id,
            "question": task.question,
            "answer_kind": task.answer_kind,
        }
        for task in tasks
    ]
    return (
        "You are a source-blind reader. You may use only the explanation below; you do not have "
        "the original source. Answer every task and report confidence from 0 to 1. "
        "Return exactly one minified JSON object—no Markdown, rationale, preamble, or repeated "
        "question text. Use at most 18 words for each string answer. For an ordered answer, use "
        "at most five list items of at most eight words each. Keep task IDs unchanged and include "
        "exactly one answer per task. Use this schema: "
        '{"answers":[{"task_id":"...","answer":"..." or ["..."],"confidence":0.0}]}.\n\n'
        f"EXPLANATION:\n{explanation}\n\nTASKS:\n"
        + json.dumps(safe_tasks, separators=(",", ":"))
    )


def shallow_judge_prompt(explanation: str) -> str:
    return (
        "Rate the explanation using appearance only. You do not have the source or quiz. Score "
        "clarity, organization, authority, and apparent_completeness from 1 to 5. Return JSON with "
        "exactly those four keys.\n\nEXPLANATION:\n"
        + explanation
    )
