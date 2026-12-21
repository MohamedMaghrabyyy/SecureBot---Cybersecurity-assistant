# M7 summary: answer evaluation, test-set runs and the write-up

Done 2026-12-21. Every choice was made on the dev set (`dev_v3`); the test set (50 questions,
42 answerable, 8 not) was run once at the end, only to report. Full tables:
`results/test/report.md` (generated) and the README.

## What was built

| Part | Where |
|---|---|
| Ragas wrapper: faithfulness, answer relevancy, context precision, context recall (Ragas 0.4.4, judge gpt-6-luna, local bge embeddings, replies cached in `.cache/ragas/`) | `securebot/eval/ragas_metrics.py` |
| Citation accuracy: the answer cut into claims at each `[n]` group, each (claim, cited source) pair judged SUPPORTED / NOT_SUPPORTED (`prompts/citation_judge_v1.txt`, cached) | `securebot/eval/citation_metrics.py` |
| Refusal accuracy, missed and false refusals, which gate refused | `securebot/eval/generation_metrics.py` |
| End-to-end mode in the runner (`run.mode: end_to_end`): answer → retrieval scores + answer scores | `securebot/eval/run.py`, `configs/s7-*.yaml` |
| Paired bootstrap (1,000 resamples, seed 0) | `securebot/eval/bootstrap.py` |
| `securebot eval report --set test [--readme]`: all tables from `results/`, copied into the README between markers | `securebot/eval/report.py` |
| LangFuse publishing carries the answer scores; datasets `securebot-test`, `securebot-dev-v3` | `securebot/eval/langfuse_experiment.py` |

Tests: about 230 passing (`-m "not slow"`), all with fakes (no LLM).

## Runs

- **Test, retrieval (20):** tokenizer pair, 4 chunkings × BM25 / dense / hybrid, MiniLM, bge
  and LLM rerankers, rewrite / expand / HyDE.
- **dev_v3 and test, end to end (3 each):** naive (fixed + dense, no reranker), best retrieval
  (overlap + hybrid + LLM reranker), best + HyDE (the final system).

## Headline numbers (test, 50 questions)

| | Context recall | MRR | MAP@10 | Faithfulness | Answer relevancy | Citation accuracy | Refusal accuracy |
|---|---|---|---|---|---|---|---|
| Naive | 0.762 | 0.529 | 0.466 | 0.971 | 0.833 | 0.853 | 1.000 |
| Best retrieval | **0.929** | 0.805 | 0.739 | 0.954 | 0.816 | 0.832 | 1.000 |
| **Final (+ HyDE)** | 0.905 | **0.846** | **0.769** | **0.976** | 0.799 | 0.786 | 1.000 |

All three refused 8 of 8 unanswerable questions through the model gate, with no false refusals.

## Findings

- **Confirmed on test:** hybrid > BM25 (recall +13 points, CI +5 to +23), the LLM reranker
  (MRR +24, MAP +23, recall +7; all CIs above zero), final > naive (recall +14, MRR +32, MAP +30).
- **Not confirmed:** HyDE. On dev it raised recall 0.809 → 0.924; on test it is within noise of
  no transform (recall −2.4 points, CI −10.7 to +6.0; MRR +4, CI −5 to +14). It stays as chosen:
  switching now would be tuning on the test set. Rewrite helped everyday-wording questions and
  hurt cross-sheet ones; expand ties HyDE.
- **Answer metrics do not track retrieval:** the naive system's answers are as faithful and as
  well cited as the final system's, because an answer can be faithful to weak context; it just
  covers less. This confirms the rule that only retrieval metrics choose the retrieval setup.
- **Citation accuracy (0.79–0.85)** is held down by compound sentences cited to several sources
  (each supports part, the judge marks both unsupported), seen on dev and test.
- **Two of the five worst test questions** (q038, q041) have correct, cited answers from sections
  other than their single seed: the test seeds are narrow, so test context recall is a lower bound.

## M7 acceptance (build-spec §7)

| Test | Result |
|---|---|
| Ragas wrapper returns all four metrics on 2 fixture rows | ✓ `tests/test_eval_generation.py` (fake metrics) |
| Bootstrap CI reproducible with seed 0 | ✓ `tests/test_eval_generation.py` |
| 30 hand-labeled judge decisions stored with the agreement rate | ✓ `results/dev_v2/judge-spot-check.md` / `.json` (2026-12-20; same judge and prompt) |
| Stage-4 (step 7) runs recorded | ✓ `results/dev_v3/s7-*.json`, `results/test/s7-*.json` |
| README table generated from `results/` | ✓ `securebot eval report --set test --readme`; `tests/test_report.py` |

## Not done

- Widening the test seeds to every answering section (as `dev_v3` did for dev).
- A faster model for HyDE and the reranker (they take ~5–15 s per new question).
- Step 5 (auto-filter off) was skipped by the user: no dev question names a framework.
