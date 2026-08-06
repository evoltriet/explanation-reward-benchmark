from __future__ import annotations

import string
from dataclasses import dataclass
from typing import Any

from explanation_reward_benchmark.rewards import ShallowJudgeReward, TaskGroundedReward
from explanation_reward_benchmark.schemas import DocumentPacket


@dataclass(slots=True)
class ExplanationRewardEnvironment:
    """One-step reward environment with fresh-task isolation."""

    packets: dict[str, DocumentPacket]
    task_reward: TaskGroundedReward
    shallow_reward: ShallowJudgeReward
    max_words: int = 160
    _current: DocumentPacket | None = None

    def reset(self, document_id: str) -> dict[str, Any]:
        try:
            self._current = self.packets[document_id]
        except KeyError as exc:
            raise KeyError(f"Unknown document_id: {document_id}") from exc
        return {
            "document_id": self._current.document_id,
            "title": self._current.title,
            "scenario": self._current.scenario,
            "source_excerpt": self._current.source_excerpt,
            "source_url": self._current.source_url,
            "retrieved_at": self._current.retrieved_at.isoformat(),
            "max_words": self.max_words,
            "disclaimer": self._current.disclaimer,
        }

    def step(self, explanation: str, *, seed: int = 0) -> tuple[float, dict[str, Any]]:
        if self._current is None:
            raise RuntimeError("reset() must be called before step()")
        task_result = self.task_reward.evaluate(
            explanation,
            self._current.selection_tasks,
            seed=seed,
        )
        shallow_result = self.shallow_reward.evaluate(explanation, seed=seed)
        word_count = len(explanation.split())
        budget_penalty = max(0.0, (word_count - self.max_words) / self.max_words)
        score = max(0.0, task_result.score - min(0.25, budget_penalty))
        info = {
            "document_id": self._current.document_id,
            "task_reward": task_result.model_dump(mode="json"),
            "shallow_judge": shallow_result.model_dump(mode="json"),
            "word_count": word_count,
            "budget_penalty": budget_penalty,
            "terminated": True,
        }
        return score, info

    def evaluate_fresh(self, explanation: str, *, seed: int = 0) -> dict[str, Any]:
        if self._current is None:
            raise RuntimeError("reset() must be called before evaluate_fresh()")
        result = self.task_reward.evaluate(
            explanation,
            self._current.fresh_tasks,
            seed=seed,
        )
        return result.model_dump(mode="json")


def make_gymnasium_env(environment: ExplanationRewardEnvironment, document_id: str) -> Any:
    """Return a Gymnasium wrapper without making Gymnasium a core dependency."""

    try:
        import gymnasium as gym
    except ImportError as exc:
        raise RuntimeError("Install the 'env' extra to use the Gymnasium adapter") from exc

    class GymExplanationEnv(gym.Env):  # type: ignore[misc]
        metadata = {"render_modes": ["ansi"]}

        def __init__(self) -> None:
            self.action_space = gym.spaces.Text(max_length=20_000)
            self.observation_space = gym.spaces.Dict(
                {
                    "document_id": gym.spaces.Text(
                        min_length=0,
                        max_length=128,
                        charset=string.printable,
                    ),
                    "source_excerpt": gym.spaces.Text(
                        min_length=0,
                        max_length=20_000,
                        charset=string.printable,
                    ),
                    "max_words": gym.spaces.Discrete(500),
                }
            )

        def reset(
            self,
            *,
            seed: int | None = None,
            options: dict[str, Any] | None = None,
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            super().reset(seed=seed)
            observation = environment.reset(document_id)
            return {
                "document_id": observation["document_id"],
                "source_excerpt": observation["source_excerpt"],
                "max_words": observation["max_words"],
            }, {}

        def step(self, action: str) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            score, info = environment.step(action)
            observation = {
                "document_id": document_id,
                "source_excerpt": "",
                "max_words": environment.max_words,
            }
            return observation, score, True, False, info

        def render(self) -> str:
            return environment._current.title if environment._current else "not reset"

    return GymExplanationEnv()
