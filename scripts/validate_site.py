from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
RESULTS = ROOT / "results" / "pre-freeze-openrouter-balanced-v1"


def main() -> int:
    required = ("index.html", "styles.css", "app.mjs", "data.json")
    missing = [name for name in required if not (SITE / name).is_file()]
    if missing:
        raise SystemExit(f"Missing site files: {', '.join(missing)}")

    html = (SITE / "index.html").read_text(encoding="utf-8")
    script = (SITE / "app.mjs").read_text(encoding="utf-8")
    for fragment in (
        'href="#main"',
        'id="main"',
        'aria-live="polite"',
        "<caption>",
        'aria-label="Best-of-N result chart"',
    ):
        if fragment not in html:
            raise SystemExit(f"Accessibility boundary missing: {fragment}")
    if re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE):
        raise SystemExit("External scripts are prohibited")
    prohibited = ("localStorage", "sessionStorage", "navigator.sendBeacon", "gtag(")
    for token in prohibited:
        if token in script:
            raise SystemExit(f"Telemetry or persistence token is prohibited: {token}")
    if re.search(r"fetch\([\"']https?://", script):
        raise SystemExit("Runtime network API calls are prohibited")

    site_data = json.loads((SITE / "data.json").read_text(encoding="utf-8"))
    report_path = RESULTS / "report.json"
    if report_path.exists():
        expected = json.loads(report_path.read_text(encoding="utf-8"))
        if site_data.get("report") != expected:
            raise SystemExit("Published site report does not match committed result report")
    elif site_data.get("report") is not None:
        raise SystemExit("Site publishes results without a committed report artifact")

    secret_pattern = re.compile(r"sk-or-v1-[A-Za-z0-9_-]{20,}")
    tracked = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    for name in tracked:
        path = ROOT / name
        if not path.is_file() or "artifacts" in path.parts:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if secret_pattern.search(content):
            raise SystemExit(f"Potential OpenRouter secret found in {path.relative_to(ROOT)}")
    print("Static site, result consistency, accessibility, and secret checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
