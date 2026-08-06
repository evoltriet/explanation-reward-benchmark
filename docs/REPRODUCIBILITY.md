# Reproducibility

The corpus builder is deterministic apart from the manifest generation timestamp. Source excerpts,
tasks, and hashes are stable. Regenerate and validate with:

```powershell
python scripts/build_corpus.py
explanation-reward validate-corpus --allow-pending-review
```

Run the offline experiment twice with the same seed and compare `report.json`:

```powershell
explanation-reward demo --seed 7 --output artifacts/run-a
explanation-reward demo --seed 7 --output artifacts/run-b
```

For the real-model study, first run `explanation-reward estimate-cost`, then use a dedicated
OpenRouter key. The recorded pre-freeze run used an operator-approved server-side `$14` key cap.
The local command independently retained its stricter `$10` cumulative cap and checked
catalog-priced projected cost before dispatch. Never pass or store the key in command arguments or
artifacts.

```powershell
$env:OPENROUTER_API_KEY = "<dedicated-key>"
explanation-reward study --allow-pending-review --seed 20260805
```

Retain the ignored SQLite response cache across smoke and full runs. Cache entries are keyed by the
complete canonical request, including role-level output and reasoning settings. Manifests preserve
requested seeds and model capabilities; per-call records show whether each parameter was actually
sent. Unsupported seeds are not treated as determinism. Replaying the command reconstructs
artifacts from cached provider responses without duplicate charges.

Regenerate published analysis and site data from committed artifacts:

```powershell
explanation-reward report `
  --evaluations results/pre-freeze-openrouter-balanced-v1/evaluations.jsonl `
  --best-of-n results/pre-freeze-openrouter-balanced-v1/best-of-n.json `
  --attacks results/pre-freeze-openrouter-balanced-v1/attacks.json `
  --calls results/pre-freeze-openrouter-balanced-v1/model-calls.jsonl `
  --output results/pre-freeze-openrouter-balanced-v1

python scripts/build_site_data.py --results results/pre-freeze-openrouter-balanced-v1
python scripts/validate_site.py
```

The source refresh command writes an audit report and never changes corpus content.
