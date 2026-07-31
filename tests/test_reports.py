from __future__ import annotations

import json

from explanation_reward_benchmark.reports import write_report


def test_report_is_reproducible_and_marks_mock_boundary(runner, corpus, tmp_path) -> None:
    explanations, records = runner.fixed_conditions(
        corpus.packets[:2],
        run_id="test",
        seed=7,
    )
    assert explanations
    best = [
        runner.best_of_n(packet, run_id="test", n=2, seed=7)
        for packet in corpus.packets[:2]
    ]
    attacks = [
        result
        for packet in corpus.packets[:2]
        for result in runner.attack_suite(packet, run_id="test")
    ]
    first = write_report(
        tmp_path / "one",
        fixed_records=records,
        best_of_n=best,
        attacks=attacks,
    )
    second = write_report(
        tmp_path / "two",
        fixed_records=records,
        best_of_n=best,
        attacks=attacks,
    )
    assert first == second
    assert "not evidence" in first["claim_boundary"]
    assert json.loads((tmp_path / "one" / "report.json").read_text()) == first

