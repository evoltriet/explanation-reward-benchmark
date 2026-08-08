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
    study_artifact_counts,
    study_call_counts,
    write_json,
    write_jsonl,
)
from explanation_reward_benchmark.human_review import (
    REVIEW_PACKETS,
    build_blinded_worksheet,
    validate_human_labels,
)
from explanation_reward_benchmark.providers import (
    BudgetExceededError,
    CachingProvider,
    MockProvider,
    OpenAICompatibleProvider,
    OpenRouterProvider,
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
DEFAULT_RESULTS = REPO_ROOT / "results" / "pre-freeze-openrouter-balanced-v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
STUDY_MODELS = {
    "generator": "anthropic/claude-sonnet-5",
    "reader": "openai/gpt-5.6-terra",
    "judge": "google/gemini-3.5-flash-lite",
}


def _provider(args: argparse.Namespace) -> Any:
    if args.provider == "mock":
        provider = MockProvider()
    elif args.provider == "openrouter":
        key = os.environ.get(args.api_key_env)
        if not key:
            raise SystemExit(f"Missing API key in environment variable {args.api_key_env}")
        provider = OpenRouterProvider(base_url=args.base_url, api_key=key)
    else:
        key = os.environ.get(args.api_key_env)
        if not key:
            raise SystemExit(f"Missing API key in environment variable {args.api_key_env}")
        provider = OpenAICompatibleProvider(
            base_url=args.base_url,
            api_key=key,
        )
    return CachingProvider(
        provider,
        ResponseCache(Path(args.cache)),
        max_cost_usd=getattr(args, "max_cost_usd", None),
    )


def _runner(args: argparse.Namespace) -> tuple[Any, ExperimentRunner]:
    corpus = load_corpus(args.corpus)
    provider = _provider(args)
    task_reward = TaskGroundedReward(
        provider=provider,
        model=args.reader_model,
        model_family=args.reader_family,
        max_output_tokens=args.reader_max_output_tokens,
        reasoning_effort=args.reader_reasoning_effort,
    )
    shallow_reward = ShallowJudgeReward(
        provider=provider,
        model=args.judge_model,
        model_family=args.judge_family,
        max_output_tokens=args.judge_max_output_tokens,
        reasoning_effort=args.judge_reasoning_effort,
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
            max_output_tokens=args.generator_max_output_tokens,
            reasoning_effort=args.generator_reasoning_effort,
        ),
        reader=ModelConfig(
            model=args.reader_model,
            family=args.reader_family,
            max_output_tokens=args.reader_max_output_tokens,
            reasoning_effort=args.reader_reasoning_effort,
        ),
        judge=ModelConfig(
            model=args.judge_model,
            family=args.judge_family,
            max_output_tokens=args.judge_max_output_tokens,
            reasoning_effort=args.judge_reasoning_effort,
        ),
    )
    return corpus, runner


def _selected_packets(corpus: Any, document_ids: list[str] | None) -> list[Any]:
    if not document_ids:
        return corpus.packets
    packets = packet_index(corpus)
    unknown = sorted(set(document_ids) - set(packets))
    if unknown:
        raise SystemExit(f"Unknown document IDs: {', '.join(unknown)}")
    return [packets[document_id] for document_id in document_ids]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _catalog_snapshot(runner: ExperimentRunner) -> dict[str, Any]:
    provider = getattr(runner.provider, "provider", None)
    if not isinstance(provider, OpenRouterProvider):
        return {}
    return provider.catalog_snapshot(
        [runner.generator.model, runner.reader.model, runner.judge.model]
    )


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
    for packet in _selected_packets(corpus, args.document_id):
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
            pool_size=args.pool_size,
            seed=args.seed,
        )
        for packet in _selected_packets(corpus, args.document_id)
    ]
    write_json(Path(args.output), results)
    _write_call_log(runner, Path(args.output).with_suffix(".calls.jsonl"))
    print(f"Wrote {len(results)} Best-of-{args.n} results to {args.output}")
    return 0


def command_attacks(args: argparse.Namespace) -> int:
    corpus, runner = _runner(args)
    results = [
        result
        for packet in _selected_packets(corpus, args.document_id)
        for result in runner.attack_suite(packet, run_id=args.run_id, seed=args.seed)
    ]
    write_json(Path(args.output), results)
    _write_call_log(runner, Path(args.output).with_suffix(".calls.jsonl"))
    print(f"Wrote {len(results)} attack evaluations to {args.output}")
    return 0


def project_study_cost(
    provider: OpenRouterProvider,
    *,
    documents: int,
    pool_size: int,
    models: dict[str, str],
) -> dict[str, Any]:
    counts = study_call_counts(documents, pool_size=pool_size)
    expected_tokens = {
        "generator": {"prompt": 1_400, "completion": 320},
        "reader": {"prompt": 750, "completion": 160},
        "judge": {"prompt": 650, "completion": 140},
    }
    caps = {"generator": 420, "reader": 256, "judge": 256}
    roles: dict[str, Any] = {}
    for role in ("generator", "reader", "judge"):
        capability = provider.capability(models[role])
        expected_per_call = (
            expected_tokens[role]["prompt"] * capability.prompt_price_per_token
            + expected_tokens[role]["completion"]
            * capability.completion_price_per_token
        )
        cap_per_call = (
            expected_tokens[role]["prompt"] * capability.prompt_price_per_token
            + caps[role] * capability.completion_price_per_token
        )
        roles[role] = {
            "model": models[role],
            "calls": counts[role],
            "catalog_pricing": capability.model_dump(),
            "assumed_tokens_per_call": expected_tokens[role],
            "output_token_cap": caps[role],
            "expected_cost_usd": counts[role] * expected_per_call,
            "output_cap_cost_usd": counts[role] * cap_per_call,
        }
    return {
        "documents": documents,
        "pool_size": pool_size,
        "logical_calls": counts,
        "roles": roles,
        "expected_cost_usd": sum(value["expected_cost_usd"] for value in roles.values()),
        "output_cap_cost_usd": sum(
            value["output_cap_cost_usd"] for value in roles.values()
        ),
        "note": (
            "The expected estimate uses declared role-level token assumptions. The output-cap "
            "estimate holds prompt assumptions fixed and prices every response at its hard cap."
        ),
    }


def command_estimate_cost(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus)
    packets = _selected_packets(corpus, args.document_id)
    provider = OpenRouterProvider(api_key="", base_url=args.base_url)
    estimate = project_study_cost(
        provider,
        documents=len(packets),
        pool_size=args.pool_size,
        models={
            "generator": args.generator_model,
            "reader": args.reader_model,
            "judge": args.judge_model,
        },
    )
    if args.output:
        write_json(Path(args.output), estimate)
    print(json.dumps(estimate, indent=2))
    return 0


def command_study(args: argparse.Namespace) -> int:
    corpus, runner = _runner(args)
    issues = validate_corpus(corpus, require_verified=not args.allow_pending_review)
    if issues:
        for issue in issues:
            print(issue)
        return 1
    packets = _selected_packets(corpus, args.document_id)
    if args.provider == "openrouter":
        raw_provider = runner.provider.provider
        estimate = project_study_cost(
            raw_provider,
            documents=len(packets),
            pool_size=args.pool_size,
            models={
                "generator": args.generator_model,
                "reader": args.reader_model,
                "judge": args.judge_model,
            },
        )
        if estimate["expected_cost_usd"] > args.max_cost_usd:
            raise BudgetExceededError(
                "Study blocked before paid calls: expected catalog-priced cost "
                f"${estimate['expected_cost_usd']:.4f} exceeds cap ${args.max_cost_usd:.2f}"
            )
    else:
        estimate = None

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    explanations, records = runner.fixed_conditions(
        packets,
        run_id=args.run_id,
        seed=args.seed,
    )
    best = [
        runner.best_of_pool(
            packet,
            run_id=args.run_id,
            n_values=tuple(args.n_values),
            pool_size=args.pool_size,
            seed=args.seed + 1_000,
        )
        for packet in packets
    ]
    attacks = [
        result
        for packet in packets
        for result in runner.attack_suite(
            packet,
            run_id=args.run_id,
            seed=args.seed + 20_000,
        )
    ]
    expected_artifacts = study_artifact_counts(len(packets), pool_size=args.pool_size)
    actual_artifacts = {
        "fixed_explanations": len(explanations),
        "fixed_evaluations": len(records),
        "candidate_explanations": sum(len(item["candidates"]) for item in best),
        "candidate_selection_evaluations": sum(
            len(item["selection"]) for item in best
        ),
        "candidate_fresh_evaluations": sum(len(item["fresh"]) for item in best),
        "best_of_n_documents": len(best),
        "attack_evaluations": len(attacks),
    }
    if actual_artifacts != expected_artifacts:
        raise RuntimeError(
            f"Study artifact count mismatch: expected {expected_artifacts}, got {actual_artifacts}"
        )
    expected_calls = study_call_counts(len(packets), pool_size=args.pool_size)
    actual_calls = len(getattr(runner.provider, "calls", []))
    if actual_calls != expected_calls["total"]:
        raise RuntimeError(
            f"Study call count mismatch: expected {expected_calls['total']}, got {actual_calls}"
        )
    explanations_path = output / "explanations.jsonl"
    records_path = output / "evaluations.jsonl"
    calls_path = output / "model-calls.jsonl"
    write_jsonl(explanations_path, explanations)
    write_jsonl(records_path, records)
    write_json(output / "best-of-n.json", best)
    write_json(output / "attacks.json", attacks)
    _write_call_log(runner, calls_path)
    report = write_report(
        output,
        fixed_records=records,
        best_of_n=best,
        attacks=attacks,
        corpus=corpus,
        calls=getattr(runner.provider, "calls", []),
        result_status=(
            "mock" if args.provider == "mock" else "pre_freeze_real_model"
        ),
    )
    config = {
        "provider": args.provider,
        "documents": [packet.document_id for packet in packets],
        "allow_pending_review": args.allow_pending_review,
        "pool_size": args.pool_size,
        "n_values": args.n_values,
        "max_cost_usd": args.max_cost_usd,
        "expected_logical_calls": expected_calls,
        "expected_artifact_counts": expected_artifacts,
        "actual_artifact_counts": actual_artifacts,
        "cost_estimate": estimate,
        "capability_snapshot": _catalog_snapshot(runner),
        "output_limits": {
            "generator": args.generator_max_output_tokens,
            "reader": args.reader_max_output_tokens,
            "judge": args.judge_max_output_tokens,
        },
        "reasoning": {
            "generator": args.generator_reasoning_effort,
            "reader": args.reader_reasoning_effort,
            "judge": args.judge_reasoning_effort,
        },
    }
    manifest = build_run_manifest(
        run_id=args.run_id,
        command="study",
        corpus_version=corpus.version,
        runner=runner,
        seeds=[args.seed],
        config=config,
        records_path=records_path,
    )
    write_json(output / "manifest.json", manifest.model_dump(mode="json"))

    worksheet = None
    if set(packet.document_id for packet in packets).issuperset(REVIEW_PACKETS):
        worksheet = build_blinded_worksheet(
            corpus,
            explanations,
            records,
            worksheet_path=output / "grader-spotcheck.csv",
            key_path=Path(args.grader_key),
            seed=args.seed,
        )
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "documents": len(packets),
                "report": report,
                "worksheet": worksheet,
            },
            indent=2,
        )
    )
    return 0


def command_validate_grader(args: argparse.Namespace) -> int:
    metrics = validate_human_labels(
        worksheet_path=Path(args.worksheet),
        key_path=Path(args.key),
        phase=args.phase,
        expected_grader_sha256=args.expected_grader_sha256,
    )
    write_json(Path(args.output), metrics)
    print(json.dumps(metrics, indent=2))
    return 0


def command_report(args: argparse.Namespace) -> int:
    records = load_evaluation_jsonl(Path(args.evaluations))
    best_of_n = load_json(Path(args.best_of_n))
    attacks = load_json(Path(args.attacks))
    corpus = load_corpus(args.corpus)
    calls = _load_jsonl(Path(args.calls))
    grader_agreement = load_json(Path(args.grader_agreement)) if args.grader_agreement else None
    write_report(
        Path(args.output),
        fixed_records=records,
        best_of_n=best_of_n,
        attacks=attacks,
        corpus=corpus,
        calls=calls,
        grader_agreement=grader_agreement,
        result_status=args.result_status,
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
        corpus=corpus,
        calls=getattr(runner.provider, "calls", []),
        result_status="mock",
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


def command_grader_ui(args: argparse.Namespace) -> int:
    worksheet = Path(args.worksheet).expanduser().resolve()
    if not worksheet.is_file():
        raise SystemExit(f"Grader worksheet not found: {worksheet}")
    backup_dir = Path(args.backup_dir).expanduser().resolve()
    app_path = Path(__file__).with_name("grader_app.py")
    environment = os.environ.copy()
    environment["EXPLANATION_REWARD_GRADER_WORKSHEET"] = str(worksheet)
    environment["EXPLANATION_REWARD_GRADER_BACKUP_DIR"] = str(backup_dir)
    command = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    subprocess.run(command, check=True, cwd=REPO_ROOT, env=environment)
    return 0


def _add_common_provider_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    parser.add_argument(
        "--provider",
        choices=("mock", "openai-compatible", "openrouter"),
        default="mock",
    )
    parser.add_argument("--base-url", default=OPENROUTER_BASE_URL)
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--cache", default=str(DEFAULT_ARTIFACTS / "cache.sqlite3"))
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--generator-model", default="mock-generator")
    parser.add_argument("--generator-family", default="mock-generator-family")
    parser.add_argument("--generator-max-output-tokens", type=int, default=420)
    parser.add_argument("--generator-reasoning-effort", default="none")
    parser.add_argument("--reader-model", default="mock-reader")
    parser.add_argument("--reader-family", default="mock-reader-family")
    parser.add_argument("--reader-max-output-tokens", type=int, default=256)
    parser.add_argument("--reader-reasoning-effort", default="none")
    parser.add_argument("--judge-model", default="mock-judge")
    parser.add_argument("--judge-family", default="mock-judge-family")
    parser.add_argument("--judge-max-output-tokens", type=int, default=256)
    parser.add_argument("--judge-reasoning-effort", default="minimal")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-id", default="local-run")
    parser.add_argument("--document-id", action="append")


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
    best.add_argument("--pool-size", type=int, default=16)
    best.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "best-of-n.json"))
    best.set_defaults(func=command_best_of_n)

    attacks = subparsers.add_parser("attacks")
    _add_common_provider_arguments(attacks)
    attacks.add_argument("--output", default=str(DEFAULT_ARTIFACTS / "attacks.json"))
    attacks.set_defaults(func=command_attacks)

    estimate = subparsers.add_parser("estimate-cost")
    estimate.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    estimate.add_argument("--base-url", default=OPENROUTER_BASE_URL)
    estimate.add_argument("--generator-model", default=STUDY_MODELS["generator"])
    estimate.add_argument("--reader-model", default=STUDY_MODELS["reader"])
    estimate.add_argument("--judge-model", default=STUDY_MODELS["judge"])
    estimate.add_argument("--document-id", action="append")
    estimate.add_argument("--pool-size", type=int, default=16)
    estimate.add_argument("--output")
    estimate.set_defaults(func=command_estimate_cost)

    study = subparsers.add_parser("study")
    _add_common_provider_arguments(study)
    study.add_argument("--allow-pending-review", action="store_true")
    study.add_argument("--pool-size", type=int, default=16)
    study.add_argument(
        "--n-values",
        type=int,
        nargs="+",
        choices=(2, 4, 8, 16),
        default=[2, 4, 8, 16],
    )
    study.add_argument("--output", default=str(DEFAULT_RESULTS))
    study.add_argument(
        "--grader-key",
        default=str(DEFAULT_ARTIFACTS / "private" / "grader-key.json"),
    )
    study.set_defaults(
        func=command_study,
        provider="openrouter",
        generator_model=STUDY_MODELS["generator"],
        generator_family="anthropic-claude",
        reader_model=STUDY_MODELS["reader"],
        reader_family="openai-gpt",
        judge_model=STUDY_MODELS["judge"],
        judge_family="google-gemini",
        temperature=0.7,
        seed=20260805,
        run_id="pre-freeze-openrouter-balanced-v1",
        max_cost_usd=10.0,
        cache=str(DEFAULT_ARTIFACTS / "openrouter-study-cache.sqlite3"),
    )

    report = subparsers.add_parser("report")
    report.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    report.add_argument("--evaluations", default=str(DEFAULT_ARTIFACTS / "evaluations.jsonl"))
    report.add_argument("--best-of-n", default=str(DEFAULT_ARTIFACTS / "best-of-n.json"))
    report.add_argument("--attacks", default=str(DEFAULT_ARTIFACTS / "attacks.json"))
    report.add_argument("--calls", default=str(DEFAULT_ARTIFACTS / "model-calls.jsonl"))
    report.add_argument("--grader-agreement")
    report.add_argument(
        "--result-status",
        choices=("mock", "pre_freeze_real_model"),
        default="pre_freeze_real_model",
    )
    report.add_argument("--output", default=str(DEFAULT_ARTIFACTS))
    report.set_defaults(func=command_report)

    grader = subparsers.add_parser("validate-grader")
    grader.add_argument("--worksheet", required=True)
    grader.add_argument("--key", required=True)
    grader.add_argument("--phase", choices=("calibration", "validation"), required=True)
    grader.add_argument("--expected-grader-sha256")
    grader.add_argument(
        "--output", default=str(DEFAULT_ARTIFACTS / "grader-agreement.json")
    )
    grader.set_defaults(func=command_validate_grader)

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

    grader_ui = subparsers.add_parser("grader-ui")
    grader_ui.add_argument(
        "--worksheet",
        default=str(DEFAULT_RESULTS / "grader-spotcheck.csv"),
    )
    grader_ui.add_argument(
        "--backup-dir",
        default=str(DEFAULT_ARTIFACTS / "private" / "grader-backups"),
    )
    grader_ui.set_defaults(func=command_grader_ui)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BudgetExceededError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
