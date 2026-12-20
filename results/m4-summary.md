# M4 summary: new metrics, dev_v3 and the reranker

Done 2026-12-20. Every number below is from the dev sets (15 questions, 12 answerable).
The test set has not been run: choices are made on dev, and test only reports at the end.

**Final setup:** overlap chunking + hybrid search (BM25 + dense, RRF top 30) + LLM reranker + a 4,000-token context.

## 1. Metrics redefined

The M2/M3 metrics compared every run against a pooled list of "relevant" sections: every section the judge ever said yes to, across all runs. That pool kept growing with the judge's mistakes (about 20% false positives) and with the number of runs, reaching about 22 sections per question. So recall@budget measured the pool more than the search. The pool, section slices and recall@budget were removed. A graded 0/1/2 judge was tried and dropped too: grade 2 only gave a pool that was too small, grades 1 and 2 one that was too big, and the chunking winner flipped between them.

The new metrics, none of them pooled:

| Metric | Truth | What it measures |
|---|---|---|
| **Context recall** (decides) | Seed sections | Share of the question's seed sections that a context chunk covers |
| Recall@5, recall@10 | Seed sections | The same, for the top 5 / 10 ranked chunks |
| MRR@10 | Seed sections | 1 / rank of the first chunk that covers a seed |
| MAP@10 | Seed sections | Each seed counted once, at the rank of its first covering chunk |
| Context precision | Yes/no judge | Share of context chunks judged relevant |
| Precision@5, precision@10 | Yes/no judge | The same, for the top 5 / 10 |

- A chunk **covers** a seed when their overlap is at least 30% of the chunk or 30% of the seed, so a thin edge doesn't count.
- A seed that is only a heading stands for itself plus its subsections.

## 2. dev_v3

The seeds were narrow (1–2 per question), so finding another section that also answers the question counted as a miss. `data/dev_v3.jsonl` keeps the dev_v2 questions but lists every section that answers each one: **48 seeds instead of 16**. Each seed's text was read in full, then reviewed again.

The rules:
- A section counts only if its own text answers the question or a main part of it.
- Pointers ("see the X cheat sheet") and testing guides don't count.
- Framework sheets don't count for generic questions.

The test set still has its narrow seeds.

The saved runs were rescored on dev_v3 (same questions, so the same retrieval and the same labels): `results/dev_v3/`.

## 3. Chunking rechecked: overlap replaces fixed

| Run (dev_v3) | Context recall | Context precision | R@10 | MRR | MAP@10 |
|---|---|---|---|---|---|
| s1-fixed-bm25 | 0.591 | 0.544 | 0.577 | 0.390 | 0.373 |
| s1-overlap-bm25 | 0.577 | 0.547 | 0.560 | 0.463 | 0.412 |
| s1-structure-bm25 | 0.572 | 0.399 | 0.472 | 0.345 | 0.237 |
| s1-hierarchical-bm25 | 0.492 | 0.513 | 0.458 | 0.515 | 0.302 |
| s2-fixed-dense | 0.611 | 0.514 | 0.590 | 0.595 | 0.472 |
| s2-overlap-dense | 0.650 | 0.568 | 0.612 | 0.565 | 0.500 |
| s2-structure-dense | 0.697 | 0.391 | 0.539 | 0.626 | 0.357 |
| s2-hierarchical-dense | 0.629 | 0.527 | 0.539 | 0.663 | 0.420 |
| s3-fixed-hybrid | 0.661 | 0.594 | 0.619 | 0.537 | 0.481 |
| **s3-overlap-hybrid** | **0.688** | **0.604** | **0.657** | **0.616** | **0.573** |
| s3-structure-hybrid | 0.656 | 0.424 | 0.560 | 0.538 | 0.317 |
| s3-hierarchical-hybrid | 0.510 | 0.524 | 0.484 | 0.537 | 0.342 |

Overlap + hybrid wins every metric on dev_v3, and it also won on dev_v2 seeds. Fixed windows often hold only 20–29% of a seed, which the 30% rule no longer counts. Overlapping windows usually hold a real part of it.

## 4. Reranker (step 4)

All runs below use overlap + hybrid on dev_v3.

| Reranker | Context | Context recall | Context precision | R@5 | R@10 | P@5 | P@10 | MRR | MAP@10 | Time / question |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 4k | 0.688 | 0.604 | 0.543 | 0.657 | 0.750 | 0.625 | 0.616 | 0.573 | 0.3 s |
| none | 6k | 0.760 | 0.543 | ″ | ″ | ″ | ″ | ″ | ″ | 0.4 s |
| none | 8k | 0.788 | 0.523 | ″ | ″ | ″ | ″ | ″ | ″ | 0.4 s |
| MiniLM-L-6 | 4k | 0.704 | 0.623 | 0.471 | 0.615 | 0.650 | 0.617 | 0.482 | 0.455 | 10 s |
| bge-reranker-base | 4k | 0.718 | 0.604 | 0.509 | 0.650 | 0.717 | 0.625 | 0.608 | 0.626 | 55 s |
| bge-reranker-base | 6k | 0.732 | 0.568 | ″ | ″ | ″ | ″ | ″ | ″ | 58 s |
| bge-reranker-base | 8k | 0.795 | 0.524 | ″ | ″ | ″ | ″ | ″ | ″ | 60 s |
| **LLM (gpt-6-luna)** | **4k** | **0.809** | **0.770** | **0.652** | **0.809** | **0.950** | **0.842** | **0.917** | **0.789** | **~5 s** |
| LLM | 6k | 0.809 | 0.662 | ″ | ″ | ″ | ″ | ″ | ″ | ~5 s |
| LLM | 8k | 0.809 | 0.565 | ″ | ″ | ″ | ″ | ″ | ″ | ~5 s |

″ = same as the row above: the ranking is the same, only the context size changes.

**Chosen: LLM reranker at 4k.** It wins every metric.
- The two cross-encoders were trained on web-search data, and they moved seed chunks down about as often as up. The LLM knows the domain and sees all 30 chunks at once.
- A bigger context adds no recall with the LLM reranker, only weaker chunks, so precision falls.
- How it works: one call gets the question and the 30 chunks numbered, and replies with the numbers in order of usefulness. Chunks it leaves out keep their old order at the end. Replies are cached in `.cache/rerank_llm/`, so a rerun costs nothing.

Not measured: **Qwen3-Reranker-0.6B**. It is built, but this laptop's GTX 1650 is held at a 5 W power cap (471 s per question), so the user dropped it. torch went back to the CPU build.

**Where recall is still lost.** With no reranker at 4k, 29 of the 48 seeds reach the context:
- 6 of the missed seeds rank 14–30. The reranker fixes most of these.
- 13 aren't in the top 30 at all, mostly other sheets that also answer the question. Step 6 (query transforms) targets these.

## 5. Step 5 (auto-filter off): skipped

The user skipped this run as pointless: no dev question names a framework, so the filter never triggers on dev and turning it off can't change a dev number. The auto-filter stays on.

## 6. Caveats

- **Same model twice.** The LLM reranker and the relevance judge are the same model, so context precision and precision@k may favour the LLM reranker. Recall, MRR and MAP come from the seeds and don't depend on the judge, and the LLM reranker leads on those too.
- **Small set.** There are 12 answerable questions, so one question moves a metric by several points. The gaps above (for example MRR 0.917 vs 0.616) are well beyond that.
- **Latency and cost.** About 5 s and roughly 12k input tokens per question for the rerank call.

## 7. What was built

| Part | Where |
|---|---|
| Seed-based metrics, the 30% covers rule, heading-only seed regions | `securebot/eval/ranking_metrics.py`, `db.load_seed_regions` |
| Runner and rescore without the pool; `rescore --label` moves a run to the current judge | `securebot/eval/run.py`, `securebot/cli.py` |
| LangFuse scores for the new metrics | `securebot/eval/langfuse_experiment.py` |
| Rerankers: cross-encoder, LLM (default), Qwen3; `make_reranker(cfg)` picks by `rerank.kind` | `securebot/retrieve/rerank.py`, `prompts/rerank_llm_v1.txt` |
| dev_v3 | `data/dev_v3.jsonl` |
| Step-4 run configs | `configs/s4-*.yaml` |
| Removed: section slices, pooled list, recall@budget, graded judge (labels and `grade` column deleted) | `securebot/eval/slices.py` (deleted) |

Tests: 195 passing (`-m "not slow"`). Unit tests never call an LLM: the rerankers and the judge use fakes.

## M4 acceptance (build-spec §7)

| Test | Result |
|---|---|
| Reranker unit tests with fakes | ✓ `tests/test_rerank.py` |
| Rerank under 2 s on CPU | Dropped by the user: the LLM reranker takes ~5 s and wins every metric |
| Stage-2 (step 4) runs recorded | ✓ 10 runs in `results/dev_v3/` |
| Step 5 (auto-filter off) | Skipped by the user (it can't change a dev number) |

## Next

- **M5, query transforms (step 6):** rewrite, expand, HyDE, aimed at the 13 seeds that never reach the top 30.
- LangFuse: the dev_v3 runs are not published yet. That needs a `securebot-dev-v3` dataset upload, then a publish once the stage ends.
