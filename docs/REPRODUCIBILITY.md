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

For provider runs, retain the response cache, run manifest, corpus version, and all JSONL artifacts.
The source refresh command writes an audit report and never changes corpus content.

