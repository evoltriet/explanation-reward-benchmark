from __future__ import annotations

import argparse
import json
from pathlib import Path

from explanation_reward_benchmark.corpus import DEFAULT_CORPUS_PATH, load_corpus
from explanation_reward_benchmark.reports import load_evaluation_jsonl
from explanation_reward_benchmark.schemas import Explanation
from explanation_reward_benchmark.site_data import build_site_payload, write_site_payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=Path("site/data.json"))
    args = parser.parse_args()
    report = json.loads((args.results / "report.json").read_text(encoding="utf-8"))
    explanations = [
        Explanation.model_validate_json(line)
        for line in (args.results / "explanations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    evaluations = load_evaluation_jsonl(args.results / "evaluations.jsonl")
    payload = build_site_payload(
        report=report,
        corpus=load_corpus(args.corpus),
        explanations=explanations,
        evaluations=evaluations,
    )
    write_site_payload(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
