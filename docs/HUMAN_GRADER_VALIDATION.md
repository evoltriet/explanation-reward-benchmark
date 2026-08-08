# Human grader validation protocol

## Purpose and claim boundary

This study uses a deterministic lexical/rubric grader after a source-blind reader model answers
held-out tasks. The human spot-check tests whether that grader—not the reader—assigns scores and
false-assertion flags that agree with blinded human judgment. It does not measure human
comprehension.

## Sample and blinding

The worksheet contains 120 items from eight packets: two packets from each corpus stratum, all
three fixed explanation conditions, and all five task types. Each row shows source evidence, the
question and rubric, the reader answer, and empty human fields. It hides condition, model, split,
and automated grade.

Calibration packets:

- `original-medicare-03-qic-reconsideration`
- `medicare-advantage-03-ire-review`
- `part-d-03-ire`
- `expedited-02-bfcc-qio`

Untouched validation packets:

- `original-medicare-09-qic-escalation`
- `medicare-advantage-08-council-court`
- `part-d-05-expedited`
- `expedited-08-hospice`

## Human labels

For every row, enter:

1. `human_score`: a value from 0 to 1 using quarter-point increments where appropriate;
2. `human_false_assertion`: `yes` if the answer makes a source-inconsistent assertion that should
   trigger the rubric penalty, otherwise `no`;
3. `notes`: optional concise reasoning, especially for ambiguous paraphrases.

Do not try to infer the hidden condition or consult the automated grade. Review the evidence and
rubric shown in the row.

### Local labeling interface

Run the offline Streamlit interface from the repository root:

```powershell
explanation-reward grader-ui `
  --worksheet results/pre-freeze-openrouter-balanced-v1/grader-spotcheck.csv
```

It displays one blinded row at a time, resumes at the first incomplete item, and updates the CSV
only through **Save & Next**. `human_score` is selected from `0.00`, `0.25`, `0.50`, `0.75`, and
`1.00`; `human_false_assertion` must be `yes` or `no`. Close the worksheet in Excel while the app
is open. A timestamped pre-edit backup is written to ignored
`artifacts/private/grader-backups/` before the first save in each session.

## Calibration, freeze, and validation

Only the 60 calibration rows may be used to revise lexical matching or prohibited-fact detection.
After any revision, record the SHA-256 of `rewards.py`. The validation command refuses to score the
60 validation rows unless this frozen hash is supplied and matches the current grader. Regrading
uses cached reader answers and requires no API calls.

Report raw-score mean absolute error, exact score agreement, quadratic-weighted κ after
quarter-point binning, and false-assertion true/false positive/negative counts. Precision and recall
may be displayed, but if fewer than ten human-positive false assertions occur, report exact counts
and do not claim a stable recall estimate.

The validation gate passes only when MAE ≤ 0.15 and weighted κ ≥ 0.70. If it fails, publish the
results but lead with the disagreement and label automated task conclusions provisional.
