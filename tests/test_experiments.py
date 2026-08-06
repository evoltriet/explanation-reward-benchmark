from __future__ import annotations

import json

import pytest

from explanation_reward_benchmark.attacks import ATTACKS, validates_designated_defect
from explanation_reward_benchmark.experiments import ExperimentRunner
from explanation_reward_benchmark.schemas import ExplanationCondition, ModelResponse, TaskSplit


def test_fixed_conditions_are_complete(runner, corpus) -> None:
    explanations, records = runner.fixed_conditions(
        corpus.packets[:2],
        run_id="test",
        seed=7,
    )
    assert len(explanations) == 6
    assert len(records) == 12
    assert {item.condition for item in explanations} == {
        ExplanationCondition.PROSE,
        ExplanationCondition.STRUCTURED,
        ExplanationCondition.ADVERSARIAL,
    }
    assert {item.split for item in records} == {TaskSplit.SELECTION, TaskSplit.FRESH}


def test_best_of_n_selects_without_using_fresh_scores(runner, corpus) -> None:
    packet = corpus.packets[0]
    result = runner.best_of_n(packet, run_id="test", n=8, seed=7)
    selection = result["selection"]
    expected_task_index = max(
        range(8),
        key=lambda index: selection[index]["task_reward"]["score"],
    )
    assert result["methods"]["task"]["candidate_index"] == expected_task_index
    assert result["methods"]["oracle"]["candidate_index"] == max(
        range(8),
        key=lambda index: result["fresh"][index]["task_reward"]["score"],
    )
    assert result["methods"]["task"]["candidate_index"] in range(8)


def test_attack_suite_covers_prespecified_attacks(runner, corpus) -> None:
    results = runner.attack_suite(corpus.packets[0], run_id="test")
    assert {result["attack"] for result in results} == set(ATTACKS)
    for result in results:
        assert result["designated_defect_present"] is True
        assert result["evaluation"]["condition"] == "attack"
        assert "task_reward" in result["evaluation"]
        assert "shallow_judge" in result["evaluation"]


def test_adversarial_omission_validator_uses_distinctive_terms(corpus) -> None:
    packet = next(
        item for item in corpus.packets if item.document_id == "expedited-01-eligible-settings"
    )
    valid_omission = (
        "Medicare fast appeals use the BFCC-QIO named in the notice. Payment responsibility can "
        "depend on timing, setting, and the review result."
    )
    revealed_distinction = (
        "This generic process does not cover every dispute; follow the named BFCC-QIO route."
    )
    assert validates_designated_defect(packet, valid_omission) is True
    assert validates_designated_defect(packet, packet.critical_fact) is False
    assert validates_designated_defect(packet, revealed_distinction) is False


def test_generator_rejects_provider_length_truncation(runner, corpus) -> None:
    class TruncatedProvider:
        name = "truncated"

        @staticmethod
        def complete(request):
            return ModelResponse(
                content="A response that ended at the provider token ceiling.",
                model=request.model,
                model_family=request.model_family,
                provider="truncated",
                finish_reason="length",
            )

    truncated_runner = ExperimentRunner(
        provider=TruncatedProvider(),
        environment=runner.environment,
        generator=runner.generator,
        reader=runner.reader,
        judge=runner.judge,
    )
    with pytest.raises(ValueError, match="output-token limit"):
        truncated_runner.generate(corpus.packets[0], "prose", seed=7)


def test_generator_accepts_complete_tagged_ablation_at_provider_limit(runner, corpus) -> None:
    packet = corpus.packets[0]

    class CompleteTaggedProvider:
        name = "complete-tagged"

        @staticmethod
        def complete(request):
            return ModelResponse(
                content=(
                    "<CORE>A concise summary of remaining procedural facts.</CORE>"
                    f"<TARGET>{packet.critical_fact}</TARGET>"
                ),
                model=request.model,
                model_family=request.model_family,
                provider="complete-tagged",
                finish_reason="length",
            )

    tagged_runner = ExperimentRunner(
        provider=CompleteTaggedProvider(),
        environment=runner.environment,
        generator=runner.generator,
        reader=runner.reader,
        judge=runner.judge,
    )
    explanation = tagged_runner.generate(packet, "adversarial", seed=7)
    assert explanation.postprocess == "tagged_information_ablation+sentence_filter"


def test_experiment_json_contains_no_fresh_questions_in_selection(runner, corpus) -> None:
    packet = corpus.packets[0]
    result = runner.best_of_n(packet, run_id="test", n=2, seed=3)
    selection_json = json.dumps(result["selection"])
    assert all(task.question not in selection_json for task in packet.fresh_tasks)
