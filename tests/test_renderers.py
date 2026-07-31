from __future__ import annotations

from explanation_reward_benchmark.renderers import structured_markdown_to_svg


def test_svg_is_offline_and_accessible() -> None:
    svg = structured_markdown_to_svg("# Decision\n\n1. First\n2. Then")
    assert svg.startswith("<svg")
    assert 'role="img"' in svg
    assert "aria-label=" in svg
    assert "http://" not in svg.replace("http://www.w3.org/2000/svg", "")
    assert "<script" not in svg

