# M3 summary: embeddings, dense search and hybrid search

Done 2026-12-20. Every number below is from the **dev_v2** set (15 questions, 12 answerable).
The test set has not been run: choices are made on dev, test only reports at the end.

## What was built

| Part | Where |
|---|---|
| Local embeddings (`BAAI/bge-base-en-v1.5`, 768 dims, normalized, CPU); questions get bge's search instruction, chunks don't; `securebot index` commits every 256 chunks and resumes | `securebot/index/embed.py`, `securebot/index/db.py`, `securebot index [--no-chunks] [--no-embed]` |
| Dense search in pgvector, two methods: exact kNN and HNSW (`dense.search`); the model is warmed up before any question is timed | `securebot/retrieve/dense.py` |
| HNSW indexes, one partial index per searchable chunking (m 16, ef_construction 64) | `sql/003_hnsw_index.sql` |
| Hybrid search: BM25 + dense, reciprocal rank fusion (k = 60), top 30 kept (`fusion_top_n`) | `securebot/retrieve/fusion.py`, `securebot/retrieve/pipeline.py` |
| Filters: search, then cut, for every search (`keep_allowed`) | `securebot/retrieve/filters.py` |
| Exact-vs-HNSW comparison (top-50 overlap, rows after the filter, latency; no LLM) | `securebot/eval/ann_check.py`, `securebot eval ann-check` |
| Run configs for steps 2, 2b and 3 | `configs/s2-*-dense.yaml`, `configs/s2-*-dense-hnsw.yaml`, `configs/s3-*-hybrid.yaml` |

Embedding run: all 14,169 searchable chunks (fixed 1,774, overlap 2,169, structure 3,635,
hierarchical children 6,591; parents are never searched, so they get none), about 3 h 30 on this
laptop's CPU. 25 structure chunks and 25 children are longer than the 510 tokens bge reads (big code
blocks and tables the chunkers never split, up to 2,888 tokens): their vector reflects only their
start, BM25 and the context still see all of it.

Tests: 205 passing (`-m "not slow"`; the chunkers did not change, so the slow whole-corpus chunk
checks were not rerun). Unit tests never call an LLM.

## M3 acceptance tests (build-spec §7)

| Test | Result |
|---|---|
| Embeddings exist for every searchable chunk | ✓ 14,169 / 14,169 |
| `rrf` matches a hand-computed 3-list example | ✓ `tests/test_fusion.py` |
| A filtered search returns only allowed chunks, at most k, cut without refilling (changed from "returns k rows", see below) | ✓ `tests/test_dense.py`, `tests/test_filters.py` |
| All stage-1 runs in `results/` and LangFuse | ✓ 18 runs in `results/dev_v2/`, published as experiments on `securebot-dev-v2` |

## Results (dev_v2, stage 1, all 18 runs rescored on one pool)

The pool ends with 250 relevant sections over the 12 answerable questions (1,927 dev judge labels,
843 relevant). Pooled recall@budget falls every time a run finds new relevant sections, so these are
lower than the M2 numbers for the same BM25 runs (fixed was 0.742 in M2): compare runs, not levels.

| Chunking | BM25 | Dense (exact) | **Hybrid** |
|---|---|---|---|
| A fixed | 0.481 / 0.792 | 0.431 / 0.750 | **0.525 / 0.917** |
| B overlap | 0.454 / 0.792 | 0.418 / 0.750 | 0.450 / **0.958** |
| C structure | 0.393 / 0.625 | 0.443 / 0.708 | 0.448 / 0.792 |
| D hierarchical | 0.328 / 0.375 | 0.397 / 0.708 | 0.358 / 0.458 |

(recall@budget, which decides / seed recall, the judge-free check)

| Run | recall@budget | Seed recall | MRR@10 | MAP@10 | Context tokens (mean) | Latency (mean) |
|---|---|---|---|---|---|---|
| s0-structure-bm25-plain | 0.393 | 0.625 | 0.750 | 0.387 | 4,063 | 241 ms |
| s0-structure-bm25-security | 0.373 | 0.625 | 0.792 | 0.383 | 4,087 | 163 ms |
| s1-fixed-bm25 | 0.481 | 0.792 | 0.715 | 0.336 | 4,179 | 152 ms |
| s1-overlap-bm25 | 0.454 | 0.792 | 0.771 | 0.349 | 4,159 | 144 ms |
| s1-structure-bm25 | 0.393 | 0.625 | 0.750 | 0.387 | 4,063 | 117 ms |
| s1-hierarchical-bm25 | 0.328 | 0.375 | 0.854 | 0.442 | 4,298 | 157 ms |
| s2-fixed-dense | 0.431 | 0.750 | 0.757 | 0.392 | 4,112 | 408 ms |
| s2-overlap-dense | 0.418 | 0.750 | 0.843 | 0.397 | 4,170 | 416 ms |
| s2-structure-dense | 0.443 | 0.708 | 0.812 | 0.433 | 4,077 | 440 ms |
| s2-hierarchical-dense | 0.397 | 0.708 | **0.958** | **0.502** | 4,415 | 530 ms |
| s2-fixed-dense-hnsw | 0.431 | 0.750 | 0.757 | 0.392 | 4,140 | 329 ms |
| s2-overlap-dense-hnsw | 0.418 | 0.750 | 0.843 | 0.397 | 4,170 | 307 ms |
| s2-structure-dense-hnsw | 0.445 | 0.708 | 0.812 | 0.434 | 4,075 | 342 ms |
| s2-hierarchical-dense-hnsw | 0.397 | 0.708 | **0.958** | **0.502** | 4,415 | 327 ms |
| **s3-fixed-hybrid** | **0.525** | 0.917 | 0.847 | 0.418 | 4,180 | 295 ms |
| s3-overlap-hybrid | 0.450 | **0.958** | 0.819 | 0.425 | 4,224 | 325 ms |
| s3-structure-hybrid | 0.448 | 0.792 | 0.875 | 0.431 | 4,130 | 328 ms |
| s3-hierarchical-hybrid | 0.358 | 0.458 | 0.917 | 0.475 | 4,240 | 327 ms |

What the table says:

- **BM25 and dense find different sections.** BM25 wins on fixed and overlap, dense on structure and
  hierarchical, and dense ranks better (higher MRR and MAP@10).
- **Hybrid beats both** for the best chunking: fixed goes from 0.481 (BM25) to 0.525 recall@budget,
  and its seed recall from 0.792 to 0.917 (the key section reaches the context on about 11 of 12
  answerable questions instead of about 9.5).
- **Hierarchical stays last on recall:** its small children rank well (best MRR and MAP@10), but the
  context fills with their large parents and covers fewer sections.

### Step 2b: exact kNN vs HNSW

Search-only comparison (`results/dev_v2/s2b-ann-check*.json`, no filter):

| HNSW `ef_search` | Top-50 overlap with exact | Top-10 overlap | Rows returned |
|---|---|---|---|
| 40 (pgvector default) | 0.80 | 0.99 | only 40 of 50, every question |
| **50** | 0.95–0.98 | 0.99 | 50 |
| 100 | 0.98–0.997 | 0.99–1.00 | 50 |

One search: exact 90–320 ms, HNSW about 9 ms. The HNSW eval runs at ef_search 50 match exact within
0.004 on every metric, with identical contexts on 14 of 15 questions for A, B and D and 10 of 15 for C.

## Decisions made in M3

| Decision | Why |
|---|---|
| **Fixed chunking + hybrid search** for steps 4–7 (`chunking: fixed`) | Highest recall@budget (0.525); beats overlap on 8 of 12 answerable questions (3 worse, 1 tie) and structure on 6 (3 worse, 3 ties); MRR and MAP@10 show no clear loss |
| **HNSW is the dense default** (`dense.search: hnsw`, `ef_search` 50), at the user's choice | Same scores as exact, ~0.1–0.2 s faster per question. ef_search must stay ≥ the 50 candidates asked for. The step-2 exact runs pin `dense: {search: exact}` |
| **Filters: search, then cut** for every search (the user's decision) | Each search takes its top 50 of the whole chunking, then drops forbidden chunks and never refills. One rule for BM25, exact and HNSW; the filter's job is to cut. Replaced filter-first masks and HNSW iterative scan |
| Embedding model warmed up before questions are timed | The first question was charged about a minute of model loading (latency 4–11 s means, really about 0.4 s) |
| Keep 50 candidates per search | Cheap (no LLM reads them) and needed for RRF and the M4 reranker; could be tested later (20 vs 50 vs 100) |

## Changes from the plan

- **Step 2b added** at the user's request (exact vs HNSW); the docs said exact search, no ANN index.
- **M3 acceptance test changed** from "dense search with a filter returns k rows" to "a filtered
  search returns only allowed chunks, at most k, cut without refilling", with the search-then-cut
  decision.
- **HNSW needs ef_search ≥ 50:** the pgvector default (40) silently returned 40 results.
- `securebot eval ann-check` and a `dense` config block (`search`, `hnsw.ef_search`, `ann_check`)
  were added; build-spec §3 and design.md §5, §6 and §9.3 were updated to match.

## Error margin to report with the final numbers

Judge spot check (`results/dev_v2/judge-spot-check.md`, 30 random labels read by hand): of 15
"relevant" labels 8 agree, 4 are borderline and 3 are wrong (false positives 20%, 95% interval
about 4–48%); of 15 "not relevant" labels 14 agree, 1 is borderline, none is wrong. The judge is
lenient, so the pool is too big and pooled recall@budget is understated for every run: read it as a
comparison between runs. With 12 answerable questions, one question moves recall@budget by about
0.08, so smaller gaps are not decisive on their own.

## Next: M4 (reranker)

Step 4 adds the cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default) on the
top 30 hybrid candidates, scored on the original question, on fixed chunking. Then step 5
(auto-filter off), step 6 (query transforms) and step 7 (end to end).
