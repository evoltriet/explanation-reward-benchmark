# Independent review protocol

## Eligibility

A reviewer must be a person. Model output, automated checks, and the authoring agent do not count.
The two reviewers must use distinct reviewer identifiers and work independently before reconciling
disagreements.

## Checklist

For every packet, each reviewer confirms:

1. the canonical source is first-party Medicare, CMS, or HHS guidance;
2. the normalized excerpt does not materially change the cited source;
3. the critical fact is accurate and genuinely decision-relevant;
4. every gold answer is supported by its cited span;
5. every rationale follows from the source;
6. the synthetic alternate condition has one defensible answer;
7. the packet does not present individualized advice;
8. time-sensitive facts are dated and qualified.

The reviewer records `approved`, date, notes, and `is_human: true`. Any disagreement returns the
packet to `draft`. One approval permits `reviewed_once`; two distinct approvals permit `verified`.
Schema validation rejects a verified record with fewer than two distinct human reviewers.

## Freeze

The frozen test set includes only `verified` records. Corpus version, source hashes, prompt hashes,
and review sign-offs are captured in the release manifest. A later source change creates a new
corpus version; it never rewrites an earlier frozen release.

