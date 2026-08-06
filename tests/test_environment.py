from __future__ import annotations

import json

import pytest


def test_step_requires_reset(runner) -> None:
    with pytest.raises(RuntimeError, match="reset"):
        runner.environment.step("Explanation")


def test_step_uses_selection_tasks_only(runner, corpus) -> None:
    packet = corpus.packets[0]
    observation = runner.environment.reset(packet.document_id)
    assert "source_excerpt" in observation
    assert observation["max_words"] == 135
    assert all(task.question not in json.dumps(observation) for task in packet.tasks)

    explanation = runner.generate(packet, "structured", seed=7)
    _, info = runner.environment.step(explanation.content)
    serialized = json.dumps(info)
    assert all(task.task_id in serialized for task in packet.selection_tasks)
    assert all(task.task_id not in serialized for task in packet.fresh_tasks)


def test_fresh_evaluator_is_separate(runner, corpus) -> None:
    packet = corpus.packets[0]
    runner.environment.reset(packet.document_id)
    explanation = runner.generate(packet, "prose", seed=7)
    fresh = runner.environment.evaluate_fresh(explanation.content)
    serialized = json.dumps(fresh)
    assert all(task.task_id in serialized for task in packet.fresh_tasks)
    assert all(task.task_id not in serialized for task in packet.selection_tasks)


def test_runner_rejects_same_generator_and_reader_family(runner) -> None:
    from explanation_reward_benchmark.experiments import ExperimentRunner, ModelConfig

    with pytest.raises(ValueError, match="different generator and reader"):
        ExperimentRunner(
            provider=runner.provider,
            environment=runner.environment,
            generator=ModelConfig("g", "same"),
            reader=ModelConfig("r", "same"),
            judge=ModelConfig("j", "judge"),
        )


def test_gymnasium_adapter_passes_checker(runner, corpus) -> None:
    from gymnasium.utils.env_checker import check_env

    from explanation_reward_benchmark.environment import make_gymnasium_env

    environment = make_gymnasium_env(
        runner.environment,
        corpus.packets[0].document_id,
    )
    check_env(environment, skip_render_check=True)
