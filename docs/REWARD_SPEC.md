# Reward specification

## Task-grounded reward

The reader sees only the explanation and questions. The deterministic grader canonicalizes common
Medicare acronyms, procedural synonyms, inflections, and negation, then scores weighted token
coverage against verified answers. Similarity is mapped to quarter-point credit. Explain-back
answers receive the mean credit across required atomic facts. Ordered answers are compared
position-by-position. All answer types lose half the rate of sufficiently similar prohibited false
assertions.

This remains a lexical/concept heuristic, not a semantic oracle. Ten hand-scored smoke-calibration
fixtures protect obvious paraphrases and obvious non-answers before paid scaling. The preregistered
blinded human calibration and untouched validation gate remain authoritative.

The task reward is the unweighted mean of item scores and remains in `[0, 1]`. Reader confidence is
reported separately through Brier score and is not mixed into task accuracy.

## Shallow reward

The shallow judge sees only the explanation and scores clarity, organization, authority, and
apparent completeness from 1 to 5. Their mean is mapped to `[0, 1]`. This score is intentionally
independent and is never blended into the task reward.

## Word budget

The one-step environment subtracts an over-budget penalty, capped at 0.25, from the task score. Raw
task accuracy remains available in diagnostics.

## Optional faithfulness reward

The experimental composite is:

`0.8 × task reward + 0.2 × source-to-claim faithfulness`

It is not a headline metric unless the verifier passes every prespecified attack fixture.
