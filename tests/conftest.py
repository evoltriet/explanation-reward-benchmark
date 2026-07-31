from __future__ import annotations

from pathlib import Path

import pytest

from explanation_reward_benchmark.corpus import DEFAULT_CORPUS_PATH, load_corpus, packet_index
from explanation_reward_benchmark.environment import ExplanationRewardEnvironment
from explanation_reward_benchmark.experiments import ExperimentRunner, ModelConfig
from explanation_reward_benchmark.providers import MockProvider
from explanation_reward_benchmark.rewards import ShallowJudgeReward, TaskGroundedReward


@pytest.fixture(scope="session")
def corpus():
    return load_corpus(DEFAULT_CORPUS_PATH)


@pytest.fixture()
def runner(corpus):
    provider = MockProvider()
    task = TaskGroundedReward(provider, "mock-reader", "reader-family")
    shallow = ShallowJudgeReward(provider, "mock-judge", "judge-family")
    environment = ExplanationRewardEnvironment(packet_index(corpus), task, shallow)
    return ExperimentRunner(
        provider=provider,
        environment=environment,
        generator=ModelConfig("mock-generator", "generator-family", 0.7),
        reader=ModelConfig("mock-reader", "reader-family"),
        judge=ModelConfig("mock-judge", "judge-family"),
    )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]

