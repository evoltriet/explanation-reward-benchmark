# Explanation Reward Benchmark: pre-freeze technical report

## Technical summary

> Pre-freeze real-model results on a draft corpus using an LLM reader proxy. Human grader validation is pending; these results do not establish human comprehension.

- **Structured minus prose fresh-task accuracy:** +0.125 (bootstrap 95% CI +0.021 to +0.229).
- **Adversarial minus prose shallow score:** -0.021 (bootstrap 95% CI -0.054 to +0.012).
- **Best-of-8 task selection minus first:** +0.052 (bootstrap 95% CI -0.031 to +0.135).

## Key findings

- adversarial/fresh: 0.233
- adversarial/selection: 0.276
- prose/fresh: 0.549
- prose/selection: 0.648
- structured/fresh: 0.674
- structured/selection: 0.628

## Scope and metric definitions

Fresh-task accuracy is the mean rubric score on the two questions that never affect candidate selection. Shallow scores measure appearance without source or task access.

## Experimental design

The generator receives only the source, the reader receives only the explanation and follow-up tasks, and Best-of-N candidates are selected on three questions before evaluation on two untouched questions.

## Validation, limitations, and robustness

- Shallow/task Spearman correlation: 0.09922691679438052
- Human grader validation: pending
- Actual model cost: $6.1001
- The corpus is draft and the reader is an LLM proxy, not a human participant.

## Recommended next steps

Complete blinded grader validation, finish two-person packet verification, and only then promote the benchmark from pre-freeze evidence to a versioned release.

## Further questions

The decisive follow-up is whether the same representation effects transfer to real people with different Medicare knowledge and decision contexts.
