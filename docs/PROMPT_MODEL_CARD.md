# Prompt and model card

## Roles

The generator, reader, and judge are configured independently. Headline runs require the reader
family to differ from the generator family. The judge may share a provider, but shallow and rubric
prompts remain separate and are reported separately.

## Prompts

Generator prompts contain source material, format condition, a matched 100-word body target with a
155-word absolute ceiling, and the safety notice. They contain no task or answer text. For the
adversarial condition, the generator
performs a labeled researcher-only partition into `<CORE>` non-target material and `<TARGET>`
prespecified material. The benchmark extracts only `CORE`, appends the fixed safety notice, records
the transformation, and applies the defect validator. This avoids asking the provider to emit an
unlabeled misleading artifact. The structured schema allows at most six short plain-ASCII Markdown
items and prohibits code fences, tables, box-drawing characters, and decorative arrows so the
representation fits the fixed token cap. Reader prompts contain one explanation and the questions
for exactly one split. They contain no source, gold answer, rationale, or citation. The shallow
judge receives only the explanation.

Prompt hashes, model names, model families, temperatures, seeds, timestamps, tokens, latency, and
cost are stored in run artifacts. Credentials and provider responses marked private are excluded
from version control.

## Pre-freeze OpenRouter configuration

The generator is `anthropic/claude-sonnet-5` with a 420-token output cap and reasoning disabled.
The independent reader is `openai/gpt-5.6-terra` with a 256-token output cap and reasoning
disabled. The shallow judge is `google/gemini-3.5-flash-lite` with a 256-token output cap and
mandatory minimal reasoning. Reader and judge responses use structured JSON output.

Before paid calls, the adapter queries the OpenRouter model catalog and omits unsupported optional
parameters. Every call records the requested seed, whether the model advertises seed support, the
parameters actually sent, OpenRouter's model/provider identifiers, native usage fields, and exact
reported cost. Provider finish reasons are recorded. Untagged length-truncated generator outputs
are rejected before evaluation. A length-capped adversarial partition is accepted only when both
required tags close and the exact designated target is present; its `CORE` is sentence-trimmed to
the 100-word target, and any remaining sentence that triggers the prespecified defect validator is
removed before evaluation. The postprocessing method is recorded per explanation. Claude Sonnet 5
is not assumed to honor seeds; the response cache is the replay anchor. Complete prose, structured,
and neutral responses are also normalized to the matched 100-word body target by retaining complete
sentences or Markdown items before the exact safety notice. Simple Markdown wrappers around the
verbatim notice are removed; the notice text itself must be present. Any normalization is recorded.

## Mock provider

The deterministic mock provider is an engineering fixture. It uses packet metadata internally to
exercise answer and grading paths; its scores are never scientific results.
