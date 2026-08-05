# Contributing

Use Python 3.11 or newer. Install the project with development extras:

```powershell
python -m pip install -e ".[env,study,dev]"
```

Before opening a pull request:

```powershell
python -m ruff check .
python -m pytest
explanation-reward validate-corpus --allow-pending-review
python scripts/validate_site.py
```

Corpus changes must preserve source provenance and hashes. A task can move to `verified` only when
two distinct people have independently checked the answer, rationale, and cited source span.
Generated model output is never accepted as a reviewer sign-off.

Changes to hidden-task boundaries, grading, or reward definitions must update the methodology,
reward specification, threat model, and corresponding leakage tests.
