# M5 summary: query transforms (step 6)

Done 2026-12-20. Every number below is from **dev_v3** (15 questions, 12 answerable, 48 seed sections).
The test set has not been run.

Base setup for every run: overlap chunking + hybrid search + LLM reranker + a 4,000-token context
(the M4 choice). Only `query_transform` changes.

## What was built

| Part | Where |
|---|---|
| `Transformer(cfg).transform(question) -> TransformResult(query_strings, hyde_passage)`; modes `none`, `rewrite`, `expand`, `hyde`; every reply cached in `.cache/transform/` (mode + prompt version + model + question), a bad reply raises and is not cached | `securebot/transform/__init__.py`, `securebot/types.py` |
| Prompts (the build-spec drafts, unchanged) | `prompts/rewrite_v1.txt`, `prompts/expand_v1.txt`, `prompts/hyde_v1.txt` |
| Pipeline: each query string gets its own BM25 and dense list; a HyDE passage replaces the question on the dense side only (embedded as a passage, no instruction); all lists fused with RRF (top 30); the auto-filter and the reranker always use the original question | `securebot/retrieve/pipeline.py`, `securebot/retrieve/dense.py` |
| Runs save the query strings and the HyDE passage for reading | `securebot/eval/run.py` |
| Run configs | `configs/s6-rewrite.yaml`, `configs/s6-expand.yaml`, `configs/s6-hyde.yaml` |

The acronym glossary from the design was dropped by the user before it was built.

Tests: 205 passing (`-m "not slow"`), with a fake LLM throughout.

## Results (dev_v3)

| Run | Context recall | Context precision | R@5 | R@10 | P@5 | P@10 | MRR | MAP@10 | Seeds found (of 48) | Time / question |
|---|---|---|---|---|---|---|---|---|---|---|
| none (M4 best) | 0.809 | 0.770 | 0.652 | 0.809 | 0.950 | 0.842 | 0.917 | 0.789 | 35 | 5.1 s |
| rewrite | 0.773 | 0.749 | 0.634 | 0.740 | 0.950 | 0.783 | 0.958 | 0.753 | 33 | 7.4 s |
| expand | 0.889 | **0.818** | 0.655 | 0.828 | **0.983** | **0.875** | 0.958 | 0.831 | 42 | 7.6 s |
| **hyde** | **0.924** | 0.786 | **0.755** | **0.893** | 0.967 | 0.858 | **1.000** | **0.918** | **44** | 9.1 s |

Times are from the first run, with real LLM calls (transform + rerank). Reruns read the cache.

Context recall per question:

| Question | Type | Seeds | none | rewrite | expand | hyde |
|---|---|---|---|---|---|---|
| d001 | direct | 4 | 1.00 | 1.00 | 0.75 | 1.00 |
| d002 | direct | 3 | 1.00 | 1.00 | 1.00 | 1.00 |
| d003 | direct | 4 | 0.75 | 0.75 | 0.75 | 0.75 |
| d004 | concept | 1 | 1.00 | 1.00 | 1.00 | 1.00 |
| d005 | concept | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| d006 | scenario | 5 | 1.00 | 1.00 | 1.00 | 1.00 |
| d007 | scenario | 7 | 0.29 | 0.86 | 1.00 | 1.00 |
| d008 | cross_sheet | 6 | 0.83 | 0.33 | 1.00 | 1.00 |
| d009 | cross_sheet | 6 | 0.50 | 0.17 | 0.83 | 0.67 |
| d010 | exact_term | 1 | 1.00 | 1.00 | 1.00 | 1.00 |
| d011 | lay_terminology | 6 | 0.67 | 0.50 | 0.67 | 1.00 |
| d012 | lay_terminology | 3 | 0.67 | 0.67 | 0.67 | 0.67 |

With 1–3 questions per type this split is too small to read on dev; the test set will give the per-type numbers.

## Findings

- **HyDE is best.** It wins context recall, recall@5/@10, MRR and MAP@10, and finds 44 of 48 seeds (none: 35). A fake answer passage looks like the cheat-sheet text, so dense search lands on the right sections, especially for questions in everyday words (d011) and questions spread over several sheets (d007, d008).
- **Expand is a close second.** It has the best precision (0.818 vs 0.786) and finds 42 seeds. Its recall gain over HyDE's is 3.5 points, inside the noise of 12 questions, but MRR and MAP@10, the tie-breakers, clearly favour HyDE (MAP 0.918 vs 0.831).
- **Rewrite hurts.** Replacing the question drops words that BM25 needed (d008 0.83 → 0.33, d009 0.50 → 0.17).
- **Still missed with HyDE:** 4 seeds over d003, d009 and d012.
- **Cost:** one extra LLM call per question (~4 s uncached), on top of the reranker's call.
- **Safety:** the HyDE passage is used only to search. It never enters the context or the answer (tested).

## Recommendation

**`query_transform: hyde`** (by the decision rule: recall ties with expand, and MRR and MAP@10 break the tie). Set in `config.yaml` with the user's OK (2026-12-20). Step 7 keeps a guardrail: if HyDE makes faithfulness or refusal accuracy clearly worse, drop it.

## M5 acceptance (build-spec §7)

| Test | Result |
|---|---|
| Cache hit on the second identical call, no API call (fake client) | ✓ `tests/test_transform.py` |
| ~~Glossary expands XSS~~ | Dropped with the glossary (user, 2026-12-20) |
| HyDE text never reaches the context; with HyDE, BM25 still gets the original question | ✓ `tests/test_pipeline.py` (dense gets the passage, BM25 and the reranker the question; the context is built from chunks only) |
| Each mode's added latency recorded in its run | ✓ `latency_ms` per question in `results/dev_v3/s6-*.json` |
| Stage-3 runs with a per-type breakdown | ✓ 3 runs; per-question table above (types too small on dev) |

## Next

M6: generation, the API and the UI.
