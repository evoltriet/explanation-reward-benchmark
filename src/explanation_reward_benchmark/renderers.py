from __future__ import annotations

import html
import textwrap


def structured_markdown_to_svg(markdown: str, *, width: int = 900) -> str:
    """Render a safe, offline audit visualization from Markdown lines."""

    lines = [line.strip(" #-*") for line in markdown.splitlines() if line.strip()]
    lines = lines[:12] or ["No structured content"]
    wrapped = [textwrap.wrap(line, width=72) or [""] for line in lines]
    heights = [max(48, 20 * len(parts) + 20) for parts in wrapped]
    total_height = 30 + sum(heights) + 18 * (len(lines) - 1)
    y = 20
    blocks: list[str] = []
    for index, (parts, height) in enumerate(zip(wrapped, heights, strict=True)):
        fill = "#e8f1fb" if index % 2 == 0 else "#f4f7fa"
        blocks.append(
            f'<rect x="30" y="{y}" width="{width - 60}" height="{height}" rx="8" '
            f'fill="{fill}" stroke="#24557a" />'
        )
        for part_index, part in enumerate(parts):
            text_y = y + 28 + part_index * 20
            blocks.append(
                f'<text x="48" y="{text_y}" font-family="Arial, sans-serif" '
                f'font-size="15" fill="#152536">{html.escape(part)}</text>'
            )
        if index < len(lines) - 1:
            arrow_y = y + height
            blocks.append(
                f'<line x1="{width / 2}" y1="{arrow_y}" x2="{width / 2}" '
                f'y2="{arrow_y + 18}" stroke="#24557a" stroke-width="2" />'
            )
        y += height + 18
    description = html.escape("Structured explanation: " + " then ".join(lines))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total_height}" '
        f'role="img" aria-label="{description}" viewBox="0 0 {width} {total_height}">'
        + "".join(blocks)
        + "</svg>"
    )

