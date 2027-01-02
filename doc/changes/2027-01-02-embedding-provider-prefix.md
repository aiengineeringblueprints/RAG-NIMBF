# Strip the provider prefix from embedding model names

Date: 2027-01-02

## Summary
`huggingface:<repo>` embedding models failed to load because the prefix was
passed to Hugging Face as part of the repo id (#166). The `ollama:` branch
forwarded it the same way.

## Changes
- `benchmark/embedding.py`: `get_embedding_model()` removes the prefix that
  matches `provider` before building the backend. `config.embedding_model`
  keeps the prefixed string, so run names and cache keys are unchanged.

## Behaviour changes and migration
`huggingface:` and `ollama:` prefixed embedding models now load. Unprefixed
names behave as before. No manifest changes needed. Accepted names are
documented under `EMBEDDING_MODELS` in `doc/env-vars.md`.

## Verification
Two regression tests in `tests/test_embedding.py` assert the model name that
reaches `HuggingFaceEmbeddings` and the Ollama class; both failed before the
fix. Loading `huggingface:minishlab/blink-8M` through the factory was checked
against the real model. Full test suite: 1551 passed.

## Follow-ups
None.
