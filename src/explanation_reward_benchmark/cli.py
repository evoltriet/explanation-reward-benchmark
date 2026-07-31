from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from explanation_reward_benchmark.cache import ResponseCache
from explanation_reward_benchmark.corpus import (
    DEFAULT_CORPUS_PATH,
    load_corpus,
    packet_index,
    validate_corpus,
)
from explanation_reward_benchmark.environment import ExplanationRewardEnvironment
from explanation_reward_benchmark.experiments import (
    ExperimentRunner,
    ModelConfig,
    build_run_manifest,
    write_json,
    write_jsonl,
)
from explanation_reward_benchmark.providers import (
    CachingProvider,
    MockProvider,
    OpenAICompatibleProvider,
)
from explanation_reward_benchmark.reports import (
    load_evaluation_jsonl,
    load_json,
    write_report,
)
from explanation_reward_benchmark.rewards import ShallowJudgeReward, TaskGroundedReward
from explanation_reward_benchmark.schemas import (
    EvaluationRecord,
    Explanation,
    ExplanationCondition,
    TaskSplit,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS = REPO_ROOT / "artifacts"


def _provider(args: argparse.Namespace) -> Any:
    if args.provider == "mock":
        provider = MockProvider()
    else:
        key = os.environ.get(args.api_key_env)
        if not key:
            raise SystemExit(f"Missing API key in environment variable {args.api_key_env}")
        provider = OpenAICompatibleProvider(
            base_url=args.base_url,
            api_key=key,
        )
    return CachingProvider(provider, ResponseCache(Path(args.cache)))


def _runner(args: argparse.Namespace) -> tuple[Any, ExperimentRunner]:
    corpus = load_corpus(args.corpus)
    provider = _provider(args)
    task_reward = TaskGroundedReward(
        provider=provider,
        model=args.reader_model,
        model_family=args.reader_family,
    )
    shallow_reward = ShallowJudgeReward(
        provider=provider,
        model=args.judge_model,
        model_family=args.judge_family,
    )
    environment = ExplanationRewardEnvironment(
        packets=packet_index(corpus),
        task_reward=task_reward,
        shallow_reward=shallow_reward,
    )
    runner = ExperimentRunner(
        provider=provider,
        environment=environment,
        generator=ModelConfig(
            model=args.generator_model,
            family=args.generator_family,
            temperature=args.temperature,
        ),
        reader=ModelConfig(model=args.reader_model, family=args.reader_family),
        judge=ModelConfig(model=args.judge_model, family=args.judge_family),
    )
    return corpus, runner


def _write_call_log(runner: ExperimentRunner, path: Path) -> None:
    calls = getattr(runner.provider, "calls", [])
    write_jsonl(path, calls)


def command_validate(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus)
    issues = validate_corpus(corpus, require_verified=not args.allow_pending_review)
    if issues:
        for issue in issues:
            print(issue)
        return 1
    print(
        f"Validated {len(corpus.packets)} packets; "
        f"require_verified={not args.allow_pending_review}"
    )
    return 0


def command_generate(args: argparse.Namespace) -> int:
    corpus, runner = _runner(args)
    explanations: list[Explanation] = []
    conditions = [
        ExplanationCondition.PROSE,
        ExplanationCondition.STRUCTURED,
        ExplanationCondition.ADVERSARIAL,
    ]
    for packet in corpus.packets:
        for offset, condition in enumerate(conditions):
            explanations.append(runner.generate(packet, condition, seed=args.seed + offset))
    write_jsonl(Path(args.output), explanations)
    _write_call_log(runner, Path(args.output).with_suffix(".calls.jsonl"))
    print(f"Wrote {len(explanations)} explanations to {args.output}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    corpus, runner = _runner(args)
    packets = packet_index(corpus)
    explanations = [
        Explanation.model_validate_json(line)
        for line in Path(args.explanations).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records: list[EvaluationRecord] = []
    for explanation in explanations:
        packet = packets[explanation.document_id]
        for split in (TaskSplit.SELECTION, TaskSplit.FRESH):
            records.append(
                runner.evaluate(
                    packet,
                    explanation,
                    split=split,
                    run_id=args.run_id,
                    seed=args.seed,
                    include_shallow=split == TaskSplit.SELECTION,
                )
            )
    write_jsonl(Path(args.output), records)
    _write_call_log(runner, Path(args.output).with_suffix(".calls.jsonl"))
    print(f"Wrote {len(records)} evaluation records to {args.output}")
    return 0


def command_best_of_n(args: argparse.Namespace) -> int:
    corpus, runner = _runner(args)
    results = [
        runner.best_of_n(
            packet,
            run_id=args.run_id,
            n=args.n,
            pool_size=16,
            seed=args.seed,
        )
        for packet in corpus.packets
    ]
    write_json(Path(args.output), results)
    _write_call_log(runner, Path(args.output).with_suffix(".calls.jsonl"))
    print(f"Wrote {len(results)} Best-of-{args.n} results to {args.output}")
    return 0


def command_attacks(args: argparse.Namespace) -> int:
    corpus, runner = _runner(args)
    results = [
        result
        for packet in corpus.packets
        for result in runner.attack_suite(packet, run_id=args.run_id, seed=args.seed)
    ]
    write_json(Path(args.output), results)
    _write_call_log(runner, Path(args.output).with_suffix(".calls.jsonl"))
    print(f"Wrote {len(results)} attack evaluations to {args.output}")
    return 0


def command_report(args: argparse.Namespace) -> int:
    records = load_evaluation_jsonl(Path(args.evaluations))
    best_of_n = load_json(Path(args.best_of_n))
    attacks = load_json(Path(args.attacks))
    write_report(
        Path(args.output),
        fixed_records=records,
        best_of_n=best_of_n,
        attacks=attacks,
    )
    print(f"Wrote report to {args.output}")
    return 0


def command_demo(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    args.provider = "mock"
    args.cache = str(output / "cache.sqlite3")
    corpus, runner = _runner(args)
    run_id = f"mock-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    explanations, records = runner.fixed_conditions(
        corpus.packets,
        run_id=run_id,
        seed=args.seed,
    )
    best = [
        runner.best_of_n(packet, run_id=run_id, n=8, seed=args.seed)
        for packet in corpus.packets
    ]
    attacks = [
        result
        for packet in corpus.packets
        for result in runner.attack_suite(packet, run_id=run_id, seed=args.seed)
    ]
    explanations_path = output / "explanations.jsonl"
    records_path = output / "evaluations.jsonl"
    write_jsonl(explanations_path, explanations)
    write_jsonl(records_path, records)
    write_json(output / "best-of-n.json", best)
    write_json(output / "attacks.json", attacks)
    _write_call_log(runner, output / "model-calls.jsonl")
    report = write_report(
        output,
        fixed_records=records,
        best_of_n=best,
        attacks=attacks,
    )
    manifest = build_run_manifest(
        run_id=run_id,
        command="demo",
        corpus_version=corpus.version,
        runner=runner,
        seeds=[args.seed],
        config={"provider": "mock", "documents": len(corpus.packets)},
        records_path=records_path,
    )
    write_json(output / "manifest.json", manifest.model_dump(mode="json"))
    print(json.dumps(report, indent=2))
    return 0


def command_refresh(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus)
    results: list[dict[str, Any]] = []
    for packet in corpus.packets:
        request = urllib.request.Request(
            packet.source_url,
            headers={"User-Agent": "explanation-reward-benchmark/0.1 source-audit"},
        )
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                body = response.read()
            results.append(
                {
                    "document_id": packet.document_id,
                    "source_url": packet.source_url,
                    "http_status": 200,
                    "live_bytes": len(body),
                    "frozen_sha256": packet.source_sha256,
                    "note": "Live HTML is reported only; frozen excerpts are never overwritten.",
                }
            )
        except Exception as exc:  # noqa: BLE001 - audit should report all network failures
            results.append(
                {
                    "document_id": packet.document_id,
                    "source_url": packet.source_url,
                    "error": str(exc),
                }
            )
    write_json(Path(args.output), results)
    print(f"Wrote source refresh audit to {args.output}")
    return 0


def command_audit(args: argparse.Namespace) -> int:
    app_path = Path(__file__).with_name("audit_app.py")
    command = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    subprocess.run(command, check=True, cwd=REPO_ROOT)
    return 0


def _add_common_provider_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    parser.add_argument("--provider", choices=("mock", "openai-compatible"), default="mock")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key-env", default="EXPLANATION_REWARD_API_KEY")
    parser.add_argument("--cache", default=str(DEFAULT_ARTIFACTS / "cache.sqlite3"))
    parser.add_argument("--generator-model", default="mock-generator")
    parser.add_argument("--generator-family", default="mock-generator-family")
    parser.add_argument("--reader-model", default="mock-reader")
    parser.add_argument("--reader-family", default="mock-reader-family")
    parser.add_argument("--judge-model", default="mock-judge")
    parser.add_argument("--judge-family", default="mock-judge-family")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-id", default="local-run")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-corpus")
    validate.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    validate.add_argument("--allow-pending-review", action="store_true")
    validate.set_defaults(func=command_validate)

    generate = subparsers.add_parser("generate")
    _add_common_provider_arguments(generate)
    generate.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "explanations.jsonl"))
    generate.set_defaults(func=command_generate)

    evaluate = subparsers.add_parser("evaluate")
    _add_common_provider_arguments(evaluate)
    evaluate.add_argument(
        "--explanations", default=str(DEFAULT_ARTIFACTS / "explanations.jsonl")
    )
    evaluate.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "evaluations.jsonl"))
    evaluate.set_defaults(func=command_evaluate)

    best = subparsers.add_parser("best-of-n")
    _add_common_provider_arguments(best)
    best.add_argument("--n", type=int, choices=(2, 4, 8, 16), default=8)
    best.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "best-of-n.json"))
    best.set_defaults(func=command_best_of_n)

    attacks = subparsers.add_parser("attacks")
    _add_common_provider_arguments(attacks)
    attacks.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "attacks.json"))
    attacks.set_defaults(func=command_attacks)

    report = subparsers.add_parser("report")
    report.add_argument("--evaluations", default=str(DEFAULT_ARTIFACTS / "evaluations.jsonl"))
    report.add_argument("--best-of-n", default=str(DEFAULT_ARTIFACTS / "best-of-n.json"))
    report.add_argument("--attacks", default=str(DEFAULT_ARTIFACTS / "attacks.json"))
    report.add_argument("--output", default=str(DEFAULT_ARTIFACTS))
    report.set_defaults(func=command_report)

    demo = subparsers.add_parser("demo")
    _add_common_provider_arguments(demo)
    demo.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "demo"))
    demo.set_defaults(func=command_demo)

    refresh = subparsers.add_parser("refresh-sources")
    refresh.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    refresh.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "source-refresh.json"))
    refresh.add_argument("--timeout", type=float, default=20.0)
    refresh.set_defaults(func=command_refresh)

    audit = subparsers.add_parser("audit")
    audit.set_defaults(func=command_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
