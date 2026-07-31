# Explanation Reward Benchmark

**Can a task-grounded reward distinguish useful explanations from explanations that merely look
good?**

This repository implements a source-grounded benchmark around Medicare appeals. It compares prose,
structured representations, and deliberately persuasive-but-misleading explanations; evaluates
each through source-blind follow-up tasks; and tests whether Best-of-N selection transfers to fresh
questions.

> **Current status:** the software and all 36 authoring packets are implemented. The corpus is not
> frozen or headline-ready: every packet is intentionally marked `draft` until two independent
> people verify its answers, rationale, and cited source spans. Mock-provider results validate the
> pipeline only. They are not evidence about frontier models or people.

This is a reward-guided selection benchmark, not an RL fine-tuning project.

## Research design

Every document packet contains a dated, hashed source excerpt and five questions:

- three hidden selection questions: explain-back, spot-the-error, and next action;
- two untouched evaluation questions: deadline/order and a changed-condition scenario.

The generator receives the source but never the questions. The reader receives an explanation and
questions but never the source. A shallow judge sees only the explanation. This separation makes
the gap between apparent quality and task utility directly measurable.

The corpus has nine packets in each stratum:

| Stratum | Packets |
|---|---:|
| Original Medicare | 9 |
| Medicare Advantage | 9 |
| Part D | 9 |
| Fast/service-termination appeals | 9 |

Each packet is a synthetic educational scenario. It is not individualized medical, benefits, or
legal advice; the person's current official notice controls.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[env,study,dev]"

# Software/citation validation while human review is pending
explanation-reward validate-corpus --allow-pending-review

# Complete offline pipeline with deterministic mock models
explanation-reward demo --output artifacts/demo

python -m pytest
python -m ruff check .
```

Open the local researcher interface:

```powershell
explanation-reward audit
```

The app reads local corpus and run artifacts. It has no telemetry and collects no participant data.

## Provider-neutral runs

The built-in adapter supports any OpenAI-compatible chat-completions endpoint. Configure generator,
reader, and judge models independently, and use a different reader family from the generator:

```powershell
$env:EXPLANATION_REWARD_API_KEY = "<credential>"

explanation-reward generate `
  --provider openai-compatible `
  --base-url https://provider.example/v1 `
  --generator-model generator-model `
  --generator-family generator-family `
  --reader-model independent-reader `
  --reader-family independent-family `
  --judge-model judge-model `
  --judge-family judge-family

explanation-reward evaluate --provider openai-compatible ...
explanation-reward best-of-n --provider openai-compatible --n 8 ...
explanation-reward attacks --provider openai-compatible ...
explanation-reward report
```

All responses are cached in SQLite by a canonical request hash, so interrupted runs resume without
duplicating completed calls. Manifests record model roles, families, prompts, seeds, and artifact
hashes.

## Commands

| Command | Purpose |
|---|---|
| `validate-corpus` | Validate hashes, task balance, citations, and review state |
| `generate` | Produce prose, structured, and adversarial conditions |
| `evaluate` | Score selection and fresh tasks |
| `best-of-n` | Compare first, random, shallow-selected, task-selected, and oracle candidates |
| `attacks` | Run eight prespecified reward-hacking attacks |
| `report` | Produce JSON and Markdown analyses |
| `refresh-sources` | Audit live source availability without changing frozen excerpts |
| `audit` | Launch the offline Streamlit researcher view |
| `demo` | Run the complete pipeline with deterministic mock models |

## Claim boundaries

V1 can establish whether the environment behaves as specified and, after real model runs, whether a
task-grounded reward outperforms a shallow judge under the tested conditions. It cannot establish
that humans understand better. RL fine-tuning, adaptive dialogue policies, and human-subject studies
are explicit future work.

## Documentation

- [Methodology](docs/METHODOLOGY.md)
- [Corpus data card](docs/DATA_CARD.md)
- [Independent review protocol](docs/REVIEW_PROTOCOL.md)
- [Reward specification](docs/REWARD_SPEC.md)
- [Threat model](docs/THREAT_MODEL.md)
- [Prompt and model card](docs/PROMPT_MODEL_CARD.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Limitations](docs/LIMITATIONS.md)
- [Contributing](CONTRIBUTING.md)

## License

Code is MIT licensed. Benchmark metadata and synthetic task annotations are CC BY 4.0; see
[DATA_LICENSE.md](DATA_LICENSE.md). Government-source provenance is retained per packet.

