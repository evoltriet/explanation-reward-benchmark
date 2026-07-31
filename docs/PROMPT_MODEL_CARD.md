# Prompt and model card

## Roles

The generator, reader, and judge are configured independently. Headline runs require the reader
family to differ from the generator family. The judge may share a provider, but shallow and rubric
prompts remain separate and are reported separately.

## Prompts

Generator prompts contain source material, format condition, word budget, and safety notice. They
contain no task or answer text. Reader prompts contain one explanation and the questions for exactly
one split. They contain no source, gold answer, rationale, or citation. The shallow judge receives
only the explanation.

Prompt hashes, model names, model families, temperatures, seeds, timestamps, tokens, latency, and
cost are stored in run artifacts. Credentials and provider responses marked private are excluded
from version control.

## Mock provider

The deterministic mock provider is an engineering fixture. It uses packet metadata internally to
exercise answer and grading paths; its scores are never scientific results.

