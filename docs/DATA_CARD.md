# Corpus data card

## Contents

Version `0.1.0-authoring` contains 36 synthetic Medicare-appeal packets: nine each for Original
Medicare, Medicare Advantage, Part D, and expedited/service-termination processes. Every packet has
one source excerpt, provenance, hash, critical fact, and five tasks split 3/2 between selection and
fresh evaluation.

## Sources

Packets are normalized from public Medicare and CMS guidance retrieved on July 30, 2026. Canonical
URLs are stored in every record. The source refresh command checks availability but never silently
updates a frozen excerpt.

## Review status

All initial packets are `draft`. This is deliberate: AI-generated or AI-assisted curation does not
count as either of the two required human sign-offs. The verified benchmark remains empty until two
distinct people independently approve every answer, rationale, and cited span.

## Intended use

- environment and reward implementation testing;
- controlled explanation-condition experiments after verification;
- reward-hacking and Best-of-N evaluation;
- researcher inspection through the local audit interface.

## Out-of-scope use

- personal coverage, benefits, clinical, or legal advice;
- determining eligibility or appeal deadlines for a real person;
- claims about human understanding;
- training on personal or beneficiary data.

## Known risks

Government guidance changes. The packets simplify context and do not reproduce every regulation,
notice, plan term, or exception. The corpus is English-only and uses an LLM reader as a proxy.

