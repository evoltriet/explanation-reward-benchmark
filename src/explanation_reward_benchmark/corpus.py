from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from explanation_reward_benchmark.schemas import (
    CorpusManifest,
    DocumentPacket,
    ReviewStatus,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "benchmark.json"


class CorpusValidationError(ValueError):
    """Raised when corpus validation fails."""


def load_corpus(path: Path | str = DEFAULT_CORPUS_PATH) -> CorpusManifest:
    corpus_path = Path(path)
    try:
        return CorpusManifest.model_validate_json(corpus_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, json.JSONDecodeError) as exc:
        raise CorpusValidationError(f"Could not validate {corpus_path}: {exc}") from exc


def packet_index(corpus: CorpusManifest) -> dict[str, DocumentPacket]:
    return {packet.document_id: packet for packet in corpus.packets}


def validate_corpus(
    corpus: CorpusManifest,
    *,
    require_verified: bool = True,
) -> list[str]:
    issues: list[str] = []
    for packet in corpus.packets:
        if require_verified and packet.review_status != ReviewStatus.VERIFIED:
            issues.append(f"{packet.document_id}: review status is {packet.review_status}")
        citation_ids = {
            citation.source_id
            for task in packet.tasks
            for citation in task.citations
        } | {citation.source_id for citation in packet.critical_fact_citations}
        if not citation_ids:
            issues.append(f"{packet.document_id}: no citations")
        for task in packet.tasks:
            for citation in task.citations:
                if citation.quote.casefold() not in packet.source_excerpt.casefold():
                    issues.append(
                        f"{packet.document_id}/{task.task_id}: citation quote not in source excerpt"
                    )
        for citation in packet.critical_fact_citations:
            if citation.quote.casefold() not in packet.source_excerpt.casefold():
                issues.append(
                    f"{packet.document_id}: critical-fact citation quote not in source excerpt"
                )
    return issues


def iter_packets(
    corpus: CorpusManifest,
    *,
    verified_only: bool = False,
) -> Iterable[DocumentPacket]:
    for packet in corpus.packets:
        if verified_only and packet.review_status != ReviewStatus.VERIFIED:
            continue
        yield packet
