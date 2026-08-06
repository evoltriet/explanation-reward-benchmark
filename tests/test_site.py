from __future__ import annotations

import json
import subprocess
import sys

from explanation_reward_benchmark.site_data import build_site_payload


def test_site_payload_matches_report_and_contains_auditable_packet(runner, corpus) -> None:
    explanations, records = runner.fixed_conditions(
        corpus.packets[:1], run_id="site", seed=9
    )
    report = {"status": "mock", "claim_boundary": "Mock only."}
    payload = build_site_payload(
        report=report,
        corpus=corpus,
        explanations=explanations,
        evaluations=records,
    )
    assert payload["report"] == report
    assert len(payload["packets"]) == 1
    packet = payload["packets"][0]
    assert set(packet["explanations"]) == {"prose", "structured", "adversarial"}
    assert packet["source_excerpt"] == corpus.packets[0].source_excerpt


def test_static_site_has_no_external_runtime_or_persistence(repo_root) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/validate_site.py"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads((repo_root / "site" / "data.json").read_text(encoding="utf-8"))
    report_path = (
        repo_root / "results" / "pre-freeze-openrouter-balanced-v1" / "report.json"
    )
    if report_path.exists():
        expected = json.loads(report_path.read_text(encoding="utf-8"))
        assert payload["report"] == expected
    else:
        assert payload["report"] is None
