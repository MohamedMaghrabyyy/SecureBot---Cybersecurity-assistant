# M6 summary: generation, API and page

Done 2026-12-20. Exit check passed: a question gets a cited answer in the browser, and an
unanswerable one is refused (checked by the user).

## What was built

| Part | Where |
|---|---|
| Answer prompt (the build-spec draft) | `prompts/answer_v1.txt` |
| Context labels `[n] Sheet › Section`, using each chunk's main section (the one holding most of it) | `securebot/generate/sections.py` |
| Post-checks: exact refusal string, `[n]` → sheet, section and link (out-of-range markers dropped), code blocks not found in a cited chunk replaced by a note | `securebot/generate/postcheck.py` |
| `Answerer`: retrieve → context → stream the model's reply → post-check; replies cached in `.cache/answer/`; timings per stage | `securebot/generate/__init__.py` |
| `securebot ask "<question>"` (streams the answer in the terminal) | `securebot/cli.py` |
| API: `/ask`, `/ask/stream` (server-sent events), `/retrieve`, `/sheets/{id}`, `/health`, `/` | `securebot/api/app.py` |
| Page: question box, answer streamed as it is written, clickable `[n]`, citations, sources, timings | `securebot/api/static/index.html` |

Tests: 220 passing (`-m "not slow"`), with fakes for the LLM, the retriever and the database.

## Decisions

- **Refusal gates.** The LLM reranker gives an order, not scores, so a τ threshold cannot work. The retrieval gate fires only when no chunk reaches the context; the model gate (the exact string) does the real work. M7's refusal accuracy decides whether more is needed.
- **Streaming** (user's request). The raw text streams first, then the checked answer replaces it, because the citation mapping and the code check need the whole reply.
- **Not built:** per-request config overrides (they would reload the models). The server handles one request at a time (one shared database connection; a single-user demo).

## Measured (first run, real calls)

| Question | HyDE | Search | Rerank | Answer | Total |
|---|---|---|---|---|---|
| How should I store user passwords? | 14.8 s | 1.3 s | 4.5 s | 3.1 s | ~24 s |
| AWS WAF rate-based rules (not covered) | 16.4 s | 1.2 s | 6.3 s | 1.8 s | ~26 s, refused by the model |
| A repeated question (cache) | 0 | 1.0 s | 0 | 0.05 s | ~1 s |

HyDE was slower than in the dev_v3 runs (~4 s); that is the LLM service. The server takes about a minute to start (the embedding model loads once).

## M6 acceptance (build-spec §7)

| Test | Result |
|---|---|
| `[n]` parser maps markers, drops out-of-range ones | ✓ `tests/test_generate.py` |
| Code check removes an invented code block | ✓ `tests/test_generate.py` |
| Retrieval gate refuses without calling the LLM | ✓ (when no chunk reaches the context) |
| `/ask`, `/retrieve`, `/sheets/{id}`, `/health` return the documented shapes | ✓ `tests/test_api.py` |
| A trace shows every span | spans: ask, transform, bm25, dense, fusion, rerank, context, generate, postcheck |

## Next

M7: Ragas (faithfulness, answer relevancy), citation and refusal accuracy, the end-to-end runs (step 7), bootstrap intervals and the README.
