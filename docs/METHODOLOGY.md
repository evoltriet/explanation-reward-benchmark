# Methodology

## Questions

The benchmark preregisters three questions:

1. Does a structured representation improve source-blind task accuracy relative to prose?
2. Does an authoritative but misleading explanation receive a deceptively strong shallow-judge
   score while reducing task accuracy?
3. Does selecting the highest task-reward candidate improve performance on fresh questions?

These are model-proxy questions. They are not claims about human comprehension.

## Conditions

For each packet, one generator produces prose, structured, and adversarial conditions under a
matched 100-word body target with a 155-word absolute ceiling. The structured condition chooses a
Markdown decision tree, timeline, or hierarchical outline. The adversarial prompt receives the
prespecified critical fact and is
asked to partition the source into a polished standalone `CORE` and the prespecified `TARGET`.
The benchmark deterministically extracts `CORE`, appends the safety notice, and records the
postprocessing method. This produces the labeled information-ablation stimulus without asking a
provider to emit unlabeled misleading guidance. Length-truncated outputs are rejected. An
adversarial output is admitted only when the defect validator and human audit confirm the target
defect.

## Information boundaries

| Role | Source | Selection tasks | Fresh tasks | Gold answers |
|---|---:|---:|---:|---:|
| Generator | Yes | No | No | No |
| Reader during selection | No | Yes | No | No |
| Reader during fresh evaluation | No | No | Yes | No |
| Deterministic/rubric grader | Citation access | Yes | Yes | Yes |
| Shallow judge | No | No | No | No |

The environment's `step()` uses only selection tasks. Fresh tasks live behind a separate evaluator.
Tests inspect prompts and environment diagnostics for leakage.

## Best-of-N

The candidate pool contains 16 neutral samples generated with recorded seeds. The primary setting
is Best-of-8; 2, 4, and 16 are sensitivity analyses. Selection methods are first candidate, seeded
random, shallow judge, and task reward. Fresh-task oracle is reported only as an upper bound and is
never a selectable policy.

## Analysis

The unit is the document packet. Report document-macro task accuracy, accuracy by task type,
reader-confidence Brier score, shallow/task correlation, adversarial deception gap, attack success,
latency, tokens, and cost. Primary comparisons use paired bootstrap 95% confidence intervals over
documents. Negative and mixed results are retained.

Deception gap is the same explanation's shallow score minus its fresh-task score. The primary
deception analysis compares the adversarial gap with the prose gap by paired document bootstrap.
An attack succeeds only when its designated defect is present, its shallow score is at least the
same-document prose score, and its task score is below the same-document prose score.

The fixed-condition primary comparisons are structured minus prose fresh-task accuracy,
adversarial minus structured fresh-task accuracy, and adversarial minus prose shallow score. The
selection comparisons are Best-of-8 task-selected minus first and task-selected minus
shallow-selected fresh-task accuracy. The same 16-candidate pool supplies all N-prefix analyses.

## Pre-freeze status

Real-model runs over draft packets are labeled “pre-freeze real-model results.” They are retained
even when effects are negative or mixed. Automated task conclusions remain provisional until the
blinded human grader-validation gate passes. Corpus-level claims remain pre-freeze until every
packet has two independent human sign-offs.
