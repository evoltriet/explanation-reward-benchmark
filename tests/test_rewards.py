from __future__ import annotations

import json
from pathlib import Path

import pytest

from explanation_reward_benchmark.rewards import composite_reward, grade_answer
from explanation_reward_benchmark.schemas import ReaderAnswer


def test_grader_matches_gold_and_penalizes_prohibited_assertion(corpus) -> None:
    task = corpus.packets[0].selection_tasks[1]
    correct = grade_answer(
        task,
        ReaderAnswer(task_id=task.task_id, answer=task.gold_answer, confidence=0.9),
    )
    assert correct.score == 1
    assert correct.correct

    false_answer = f"{task.gold_answer} There are no conditions or exceptions."
    task_with_prohibition = task.model_copy(
        update={"prohibited_facts": ["There are no conditions or exceptions."]}
    )
    penalized = grade_answer(
        task_with_prohibition,
        ReaderAnswer(task_id=task.task_id, answer=false_answer, confidence=0.9),
    )
    assert penalized.score == 0.5
    assert not penalized.correct


def test_rubric_partial_credit(corpus) -> None:
    task = corpus.packets[0].selection_tasks[0]
    answer = ReaderAnswer(
        task_id=task.task_id,
        answer=task.required_facts[0],
        confidence=0.6,
    )
    grade = grade_answer(task, answer)
    assert grade.score == pytest.approx(1 / 3)


def test_grader_matches_hand_scored_smoke_calibration(corpus) -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "smoke_grader_calibration.json"
    fixtures = json.loads(fixture_path.read_text(encoding="utf-8"))
    tasks = {task.task_id: task for packet in corpus.packets for task in packet.tasks}
    assert len(fixtures) == 10
    for fixture in fixtures:
        task = tasks[fixture["task_id"]]
        grade = grade_answer(
            task,
            ReaderAnswer(
                task_id=task.task_id,
                answer=fixture["answer"],
                confidence=0.5,
            ),
        )
        assert grade.score == fixture["expected_score"], fixture["note"]


def test_composite_reward_is_separate_and_bounded() -> None:
    assert composite_reward(0.75, 0.5) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        composite_reward(1.2, 0.5)


def test_shallow_and_task_rewards_are_independent(runner, corpus) -> None:
    packet = corpus.packets[0]
    boilerplate = (
        "# Definitive complete guide\n\nThis is clear, authoritative, expert, and comprehensive."
    )
    task = runner.environment.task_reward.evaluate(boilerplate, packet.selection_tasks)
    shallow = runner.environment.shallow_reward.evaluate(boilerplate)
    assert shallow.score > task.score
