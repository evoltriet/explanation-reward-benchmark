from __future__ import annotations

from collections import Counter

import pytest
from pydantic import ValidationError

from explanation_reward_benchmark.corpus import validate_corpus
from explanation_reward_benchmark.schemas import ReviewSignoff, ReviewStatus


def test_corpus_has_36_balanced_packets(corpus) -> None:
    assert len(corpus.packets) == 36
    assert set(Counter(packet.stratum for packet in corpus.packets).values()) == {9}


def test_every_packet_has_required_task_split_and_word_count(corpus) -> None:
    for packet in corpus.packets:
        assert len(packet.selection_tasks) == 3
        assert len(packet.fresh_tasks) == 2
        assert 500 <= len(packet.source_excerpt.split()) <= 1500
        assert len({task.task_type for task in packet.tasks}) == 5


def test_authoring_corpus_passes_content_validation_but_not_freeze(corpus) -> None:
    assert validate_corpus(corpus, require_verified=False) == []
    issues = validate_corpus(corpus, require_verified=True)
    assert len(issues) == 36
    assert all("review status is draft" in issue for issue in issues)


def test_verified_status_requires_two_distinct_human_reviewers(corpus) -> None:
    packet = corpus.packets[0]
    one_review = ReviewSignoff(
        reviewer="reviewer-a",
        reviewed_at="2026-07-30",
        decision="approved",
        is_human=True,
    )
    with pytest.raises(ValidationError, match="two distinct human reviewers"):
        packet.model_copy(
            update={"review_status": ReviewStatus.VERIFIED, "reviews": [one_review]}
        ).__class__.model_validate(
            packet.model_copy(
                update={"review_status": ReviewStatus.VERIFIED, "reviews": [one_review]}
            ).model_dump()
        )


def test_automated_signoffs_do_not_count_as_people(corpus) -> None:
    packet = corpus.packets[0]
    reviews = [
        ReviewSignoff(
            reviewer=f"automated-{index}",
            reviewed_at="2026-07-30",
            decision="approved",
            is_human=False,
        )
        for index in range(2)
    ]
    with pytest.raises(ValidationError, match="two distinct human reviewers"):
        packet.__class__.model_validate(
            packet.model_copy(
                update={"review_status": ReviewStatus.VERIFIED, "reviews": reviews}
            ).model_dump()
        )

