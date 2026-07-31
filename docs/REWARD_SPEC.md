# Reward specification

## Task-grounded reward

The reader sees only the explanation and questions. Choice, ordered, and short answers use
normalized deterministic comparison against accepted answers. Explain-back answers receive the
fraction of required atomic facts present, minus half the rate of prohibited false assertions.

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

