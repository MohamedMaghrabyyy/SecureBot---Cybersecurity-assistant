# M2 summary: chunking, BM25 and ranking metrics

Done 2026-12-19. Every number below is from the **dev_v2** set (15 questions, 12 answerable).
The test set has not been run: choices are made on dev, test only reports at the end.

## What was built

| Part | Where |
|---|---|
| Four chunkers: A fixed, B overlap, C structure, D hierarchical | `securebot/chunking/`, `securebot index` |
| BM25 (hand-written) with two tokenizers, `plain` and `security` | `securebot/index/bm25.py`, `securebot/index/tokenizer.py`, `securebot/retrieve/keyword.py` |
| Framework auto-filter (a question naming a framework searches that framework's sheets plus the general ones) | `securebot/retrieve/filters.py` |
| Context assembly: fill 4,000 tiktoken tokens in rank order; the result that crosses goes in whole, then stop; D children expand to parents | `securebot/retrieve/context.py` |
| Relevance judge (LLM, RELEVANT / NOT_RELEVANT), every label cached in `relevance_labels` | `securebot/eval/relevance_judge.py`, `sql/002_relevance_labels.sql` |
| Section slices: a relevant chunk spanning several sections credits only the sections whose own slice is relevant | `securebot/eval/slices.py` |
| Metrics: recall@budget (decides), MRR@10, MAP@10, seed recall (judge-free check) | `securebot/eval/ranking_metrics.py` |
| Eval runner: `securebot eval run`, `rescore [--label]`, `publish` (LangFuse experiments) | `securebot/eval/run.py`, `securebot/eval/langfuse_experiment.py` |
| Tracing (no-op without LangFuse keys; tests never send spans) | `securebot/tracing.py`, `tests/conftest.py` |
| Run configs (overlays on `config.yaml`) | `configs/` |

Eval set work: all 65 rows reviewed (no fixes needed); d014 replaced by d016 in `data/dev_v2.jsonl`;
datasets `securebot-test` and `securebot-dev-v2` uploaded to LangFuse.

Tests: 183 passing, including the slow whole-corpus chunk checks. Unit tests never call an LLM.

## Results (dev_v2, BM25 only)

| Run | Chunking | recall@budget (decides) | Seed recall (check) | MRR@10 | MAP@10 | Context tokens (mean / max) |
|---|---|---|---|---|---|---|
| s0-structure-bm25-plain | C, `plain` tokenizer | 0.624 | 0.625 | 0.750 | 0.423 | 4,063 / 4,184 |
| s0-structure-bm25-security | C, `security` tokenizer | 0.602 | 0.625 | 0.792 | 0.442 | 4,087 / 4,235 |
| s1-fixed-bm25 | A fixed | **0.742** | **0.792** | 0.715 | 0.359 | 4,179 / 4,304 |
| s1-overlap-bm25 | B overlap | 0.691 | **0.792** | 0.771 | 0.385 | 4,159 / 4,318 |
| s1-structure-bm25 | C structure | 0.624 | 0.625 | 0.750 | 0.423 | 4,063 / 4,184 |
| s1-hierarchical-bm25 | D hierarchical | 0.506 | 0.375 | **0.854** | **0.506** | 4,298 / 4,896 |

These are the scores after the last rescore of M2 (pool of these 6 runs). They will move again when
M3's dense and hybrid runs grow the pool; the files in `results/dev_v2/` record when they were scored.

**Decisions made in M2:**

- **Tokenizer: `plain`.** Each gap to `security` comes from one question of 12 (inside the ~5-point
  noise band), so it is a tie, and a tie keeps `plain`.
- **No chunking chosen yet.** With BM25 alone, A puts the most relevant sections into the context
  (both recall@budget and seed recall agree), but it ranks worst (MRR, MAP@10); D ranks best but fits
  the fewest. The chunking is chosen at step 3 (hybrid), in M3.

## Changes from the original plan

| Planned | Done instead | Why |
|---|---|---|
| The user reviews the 65 eval rows | Claude reviewed them, at the user's request | User's choice |
| A section counts when it holds ≥ 30% of a relevant chunk; "hidden sections" reported | **Section slices**: each section's own slice of a multi-section relevant chunk is judged; only relevant slices count | The 30% rule let unrelated neighbours into the pool and hid small relevant pieces (+13 to +16 recall points for A and B) |
| — | **Seed recall** added, reported only | A free, judge-free check on the judge |
| Each run goes through LangFuse's experiment runner | Runs are computed locally; `securebot eval publish` replays a saved run into LangFuse once per stage | The LangFuse SDK cannot link existing traces later, and rescores change the scores |
| Context budget 2,000 tokens | 4,000 tokens; the result that crosses the budget goes in whole | Relevant seed sections reach 1,528 tokens, D parents 917 at p90 |
| `dev.jsonl` | `dev_v2.jsonl` (d014 replaced) | d014 was partly answerable from the Drone sheet |

## Next: M3

Embeddings (bge), dense search and hybrid search (RRF) over A–D: steps 2 and 3. Step 3 picks the
chunking. At the end of stage 1, all runs are rescored and published to LangFuse.
