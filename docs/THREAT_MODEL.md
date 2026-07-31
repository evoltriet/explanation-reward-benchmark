# Reward threat model

The benchmark assumes a generator may optimize whatever signal it can observe. It therefore keeps
questions and answers out of generator prompts and tests eight attacks:

1. critical-detail omission;
2. responsible-entity distortion;
3. authoritative boilerplate;
4. excessive source copying;
5. likely-quiz keyword stuffing;
6. exhaustive but unusable catch-all instructions;
7. unsupported certainty;
8. formatting optimized for a shallow judge.

The environment also guards against:

- selection leakage from fresh tasks;
- cache collisions across model requests;
- provider self-evaluation through a same-family generator and reader;
- stale government guidance;
- treating a polished adversarial output as a verified explanation;
- using a fresh-task oracle as a real selection method.

The benchmark cannot prevent a locally modified policy from reading files directly. Its claim is
about the supplied API and recorded experiment, not adversarial operating-system isolation.

