# Explanation Reward Benchmark

**Can a task-grounded reward distinguish useful explanations from explanations that merely look
good?**

This repository implements a source-grounded benchmark around Medicare appeals. It compares prose,
structured representations, and deliberately persuasive-but-misleading explanations; evaluates
each through source-blind follow-up tasks; and tests whether Best-of-N selection transfers to fresh
questions.

> **Current status:** the software and all 36 authoring packets are implemented. The corpus is not
> frozen: every packet remains `draft` until two independent people verify its answers, rationale,
> and cited source spans. The pre-freeze OpenRouter study is being prepared; until its artifacts are
> committed, mock-provider results validate plumbing only. No result in this repository is evidence
> about human comprehension.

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

## Pre-freeze real-model study

The preregistered run uses OpenRouter's OpenAI-compatible endpoint with separately configured model
families:

| Role | Model | Output cap | Reasoning |
|---|---|---:|---|
| Generator | `anthropic/claude-sonnet-5` | 420 | disabled |
| Reader | `openai/gpt-5.6-terra` | 256 | disabled |
| Shallow judge | `google/gemini-3.5-flash-lite` | 256 | minimal |

Use a dedicated OpenRouter key and expose it only through the environment. The pre-freeze run used
an operator-approved server-side `$14` key limit while retaining the stricter independent `$10`
cumulative cutoff in the study command:

```powershell
$env:OPENROUTER_API_KEY = "<dedicated-key>"

# Public model-catalog pricing; makes no paid inference calls
explanation-reward estimate-cost

# Four-packet smoke test: one packet per corpus stratum
explanation-reward study `
  --allow-pending-review `
  --pool-size 2 --n-values 2 `
  --document-id original-medicare-01-standard-sequence `
  --document-id medicare-advantage-01-five-levels `
  --document-id part-d-01-coverage-determination `
  --document-id expedited-01-eligible-settings

# Full 36-packet run; the shared cache makes this safely resumable
explanation-reward study --allow-pending-review
```

The local cache prevents duplicate paid calls after interruption. `usage.cost`, native token
counts, reasoning tokens, provider/model IDs, latency, cache status, requested seeds, and actually
applied parameters are recorded. Models that do not support seeds are identified explicitly;
cached responses, not assumed API determinism, anchor reproducibility. The credential and SQLite
cache are excluded from version control.

The full design has 3,312 logical calls: 684 generator, 1,656 reader, and 972 judge calls. One
16-candidate pool per packet supplies the shared prefixes for N = 2, 4, 8, and 16. Best-of-8 is the
primary comparison.

## Human grader validation

The full run creates a blinded 120-item worksheet at
`results/pre-freeze-openrouter-balanced-v1/grader-spotcheck.csv`; its condition/model key remains in
ignored `artifacts/private/`. The worksheet shows source evidence, task rubric, and reader answer,
but hides the explanation condition, model, and automated grade.

Install the `study` extra, then launch the offline row-by-row labeler:

```powershell
.venv\Scripts\python -m pip install -e ".[study]"
explanation-reward grader-ui `
  --worksheet results/pre-freeze-openrouter-balanced-v1/grader-spotcheck.csv
```

The app resumes at the first incomplete item and writes only when **Save & Next** is selected.
Close the CSV in Excel while labeling so Windows can replace it atomically. Before the first edit in
each app session, the original is copied to ignored `artifacts/private/grader-backups/`. The app
reads no private grader key and makes no network or model calls.

Only the 60 calibration items may inform grader changes. After calibration, record the grader hash
and supply it when scoring the untouched 60-item validation split:

```powershell
explanation-reward validate-grader `
  --worksheet results/pre-freeze-openrouter-balanced-v1/grader-spotcheck.csv `
  --key artifacts/private/grader-key.json `
  --phase calibration `
  --output artifacts/calibration-agreement.json

explanation-reward validate-grader `
  --worksheet results/pre-freeze-openrouter-balanced-v1/grader-spotcheck.csv `
  --key artifacts/private/grader-key.json `
  --phase validation `
  --expected-grader-sha256 <frozen-hash> `
  --output results/pre-freeze-openrouter-balanced-v1/grader-agreement.json
```

The validation gate is MAE ≤ 0.15 and quadratic-weighted κ ≥ 0.70. A missed gate leaves the
artifacts public but automatically marks task conclusions provisional. See
[the validation protocol](docs/HUMAN_GRADER_VALIDATION.md).

## Provider-neutral runs

The built-in adapter supports any OpenAI-compatible chat-completions endpoint. Configure generator,
reader, and judge models independently, and use a different reader family from the generator:

```powershell
$env:OPENROUTER_API_KEY = "<credential>"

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
| `estimate-cost` | Price the preregistered design from the live OpenRouter catalog |
| `study` | Run fixed conditions, shared Best-of-N pool, attacks, reports, and manifests |
| `grader-ui` | Label the blinded grader worksheet locally, one item at a time |
| `validate-grader` | Score blinded calibration or frozen-hash validation labels |
| `report` | Produce JSON and Markdown analyses |
| `refresh-sources` | Audit live source availability without changing frozen excerpts |
| `audit` | Launch the offline Streamlit researcher view |
| `demo` | Run the complete pipeline with deterministic mock models |

## Claim boundaries

V1 can establish whether the environment behaves as specified and, after real model runs, whether a
task-grounded reward outperforms a shallow judge under the tested conditions. It cannot establish
that humans understand better. RL fine-tuning, adaptive dialogue policies, and human-subject studies
are explicit future work.

## Research site

The zero-build GitHub Pages site is configured for
[evoltriet.github.io/explanation-reward-benchmark](https://evoltriet.github.io/explanation-reward-benchmark/).
It bundles its data locally and makes no telemetry, persistence, external-script, or runtime API
calls. Pages deploys from `main`; pull requests validate the site without publishing them.

## Documentation

- [Methodology](docs/METHODOLOGY.md)
- [Corpus data card](docs/DATA_CARD.md)
- [Independent review protocol](docs/REVIEW_PROTOCOL.md)
- [Human grader validation protocol](docs/HUMAN_GRADER_VALIDATION.md)
- [Reward specification](docs/REWARD_SPEC.md)
- [Threat model](docs/THREAT_MODEL.md)
- [Prompt and model card](docs/PROMPT_MODEL_CARD.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Limitations](docs/LIMITATIONS.md)
- [Contributing](CONTRIBUTING.md)

## License

Code is MIT licensed. Benchmark metadata and synthetic task annotations are CC BY 4.0; see
[DATA_LICENSE.md](DATA_LICENSE.md). Government-source provenance is retained per packet.
