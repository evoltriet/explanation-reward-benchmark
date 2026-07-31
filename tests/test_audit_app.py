from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_audit_app_loads_without_network_or_participant_data(repo_root) -> None:
    app = AppTest.from_file(
        str(
            repo_root
            / "src"
            / "explanation_reward_benchmark"
            / "audit_app.py"
        ),
        default_timeout=10,
    ).run()
    assert not app.exception
    assert app.title[0].value == "Explanation Reward Benchmark"
    assert "No participant data" in app.caption[0].value
