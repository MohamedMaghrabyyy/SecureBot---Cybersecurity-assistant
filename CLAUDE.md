# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

SecureBot is a RAG assistant that answers web-app security questions from the OWASP Cheat Sheet Series, citing a sheet and section for every claim. M0 (ingestion), M1 (eval set checks, `securebot eval validate`) and M2 (chunking, BM25, judge, metrics, eval runner; summary in `results/m2-summary.md`) are done (2026-12-19). Next is M3 (embeddings, dense, hybrid: steps 2–3, which pick the chunking). **Gate before the first eval run in M2:** review of all 65 eval rows: done 2026-12-19 by Claude at the user's request (all ok, no fixes, so `test` and `dev_v2` stay the newest). Uploaded 2026-12-19: LangFuse datasets `securebot-test` (50 items) and `securebot-dev-v2` (15 items). The gate is passed; eval runs may now be recorded. Done 2026-12-19: d014 (WPA3, partly answerable from the Drone sheet) is replaced by d016 ("How do I enable RPKI route origin validation on my BGP routers?"; RPKI, BGP and "route origin" appear in no sheet) in `data/dev_v2.jsonl`, so **dev runs use `--set dev_v2`**. The other 10 unanswerable rows were grepped: none of their key terms is covered. q007's seed is a heading-only section (its content sits in its subsections). Decided 2026-12-19: `assemble_context` (with D's parent expansion) is built in M2; the relevance judge treats the reference answer as a hint, not a template; its labels go in a new `relevance_labels` table (`sql/002_relevance_labels.sql`).

Two local planning documents drive everything (both in `docs/`, which is git-ignored and must never be committed):

- `docs/design.md` — what and why: scope, architecture, schema (§5), config (§10), metrics and ablation protocol (§9), milestones (§12).
- `docs/build-spec.md` — exactly how: rules, pinned dependencies, `types.py` dataclasses and module signatures (§3), the slug code (§4), prompt drafts (§5), eval runner (§6), acceptance tests per milestone (§7).

Where they disagree, the design wins; raise the conflict instead of resolving it silently. Read the relevant sections of both before writing a module. Update this file once real commands exist.

**The docs are drafts, not ground truth.** They were written before any code and can contain mistakes (wrong counts, contradictions, outdated library or model details). Check their claims against reality (the corpus, the test data, the installed libraries, a real API call) as you go. When reality disagrees: stop, show the evidence, recommend a fix, and once the user decides, update the docs (and this file) so they stay correct. Never bend the code to match a doc number you have shown to be wrong.

## Rules from build-spec.md

- Build one milestone at a time (M0 → M7); don't start the next until its acceptance tests (build-spec.md §7) pass. After each milestone, summarize files added, tests passing and any deviation.
- Unit tests ship in the same change as the module. Unit tests never call an LLM (use fakes).
- Every tunable value (k1, b, k, top-n, budgets, model names, thresholds) comes from `config.yaml`, never hard-coded.
- Prompts live in `prompts/<name>_v<N>.txt`; change a prompt by adding a new version file.
- Every pipeline step logs through `securebot/tracing.py` (`span(...)`, `score(...)`; no-ops when LangFuse keys are unset).
- **Never:** edit `data/test.jsonl` / `data/dev.jsonl` (report bad rows instead); add LangChain, LlamaIndex or any RAG framework; use a BM25 library outside `tests/` (`rank_bm25` is a test oracle only); change the corpus commit, section-ID format or slug rule; tune anything on the test set.
- **Ask before:** adding a dependency not listed in build-spec.md §2, changing a DB table, changing a metric definition, or skipping an acceptance test.

## Environment and commands

Working now: `docker compose up -d`, `securebot ingest` (installed into `.venv` by `uv sync` via `[project.scripts]`), `securebot eval validate [--test <stem>] [--dev <stem>]` (default: the newest `test`/`test_vN` and `dev`/`dev_vN`), `securebot eval upload --set test|dev|dev_v2...` (dataset `securebot-dev-v2` etc.), `securebot index --strategy all [--no-chunks] [--no-embed]` (chunk, then embed searchable chunks that lack an embedding; local bge on CPU, about 1 chunk/s on this laptop, so the first full run takes ~3 h; it commits every 256 chunks and resumes where it stopped), `securebot search "<question>" [--strategy structure] [--tokenizer plain|security] [--auto-filter/--no-auto-filter]` (BM25, for looking at results by hand; the framework auto-filter from `retrieve/filters.py` follows `auto_framework_filter` unless overridden), `uv run pytest` (`-m "not slow"` skips the ~5-minute whole-corpus chunk checks). `securebot eval run --set dev --config configs/<name>.yaml [--force]` (retrieval runs, steps 0–6: retrieve → `assemble_context` → relevance judge on the top 10 + context chunks (+ section slices of relevant multi-section chunks) → recall@budget, MRR, MAP@10, below-share sections → `results/<set>/<run name>.json` + an `eval_runs` row; **calls the judge LLM, so no real run before the review gate**) and `securebot eval rescore results/<set>/*.json [--label]` (re-score against the current pool, no search, no LLM; `--label` first judges labels the runs lack, e.g. section slices), and `securebot eval publish results/<set>/*.json [--force]` (replays saved runs into LangFuse experiments named `<run name> (scored <time>)`, no search, no LLM; **publish once per stage, after its last rescore**, because LangFuse SDK 5.x can't link existing traces to a dataset and rescores change the scores). Run configs are in `configs/` (six BM25 ones for steps 0–1). Labels live in `relevance_labels`; an existing database needs `sql/002_relevance_labels.sql` applied once: `docker compose exec -T db psql -U securebot -d securebot -f /docker-entrypoint-initdb.d/002_relevance_labels.sql` (from PowerShell: Git Bash rewrites the container path). `tests/conftest.py` turns tracing off in every test, so tests never send spans even though `.env` holds the LangFuse keys. The rest below is planned.

Python 3.12 managed with `uv` (`uv.lock` pinned at M0). Postgres 16 + pgvector via `docker compose up -d` (`pgvector/pgvector:pg16`; `sql/001_schema.sql` runs on first start). Secrets go in `.env` (git-ignored; `.env.example` committed): `OPENAI_API_KEY`, `DATABASE_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, optional `HF_HOME`. `securebot ingest` clones the corpus into `corpus/` (git-ignored).

```
securebot ingest                                         # clone + parse -> sheets, sections
securebot index --strategy all                           # chunk + embed (only missing embeddings)
securebot eval upload --set test                         # create LangFuse dataset once (refuses overwrite)
securebot eval run --set dev --config configs/s1-fixed-bm25.yaml   # one run -> results/dev/s1-fixed-bm25.json
uvicorn securebot.api.app:app                            # API + static HTML page
uv run pytest tests/test_bm25_vs_rank_bm25.py            # single test file
```

## Architecture (big picture)

Offline: pinned clone of `OWASP/CheatSheetSeries` (commit `ad0e0e691f66a6cfb85f6146ce51174e770ceefc`, 144 sheets) → parser builds a section tree with char offsets into the cleaned text and stable `section_id = <sheet_id>#<anchor>` → one of four chunkers (`fixed`, `overlap`, `structure`, `hierarchical`) → Postgres (`sheets`, `sections`, `chunks`, `chunk_embeddings`, `eval_runs`).

Online `/ask`: query transform (`none|rewrite|expand|hyde`) → BM25 + dense top 50 per query string → RRF (k=60) top 30 → cross-encoder rerank on the **original** question → hierarchical parent expansion (D only) → fill 4,000-token context numbered `[1]..[n]` → LLM → citation and code post-checks.

Modules communicate only through the frozen dataclasses and functions in build-spec.md §3. Every stage is a config switch, so each ablation row is one file in `configs/`.

## Invariants that are easy to break

- **Slug rule:** `ingest/slugs.py` must reproduce build-spec.md §4 byte for byte (repeats get `_1`, `_2`; headings are `#`–`####` outside CommonMark code blocks, so inline ` ```x``` ` on one line is not a fence; the H1 is a section too and owns any text before the first `##`). The test set's `seed_sections` depend on it; M0 expects exactly 3,355 sections (the docs first said 3,349, from a naive fence reader).
- **Chunkers C and D:** never split a code block; keep the sentence introducing a code block with it; tables ≤ 800 tokens stay whole, longer ones split by rows with the header repeated; children ≤ 150 tokens, parents ≤ 1,200.
- Chunk sizes are counted with the embedding model's tokenizer (bge, `chunking/tokens.py`), never tiktoken; tiktoken is only for the generation budget. Sizes live under `chunk:` in `config.yaml`. Chunk IDs are `<strategy>-NNNNNN`. A chunk with no section at ≥ 30% maps to its largest-share section. Only searchable chunks get embeddings (not `hier_parent`).
- The `prefix` column is filled for every chunk, but the contextual-prefix experiment and the per-sheet cap were dropped (2026-12-19): nothing prepends the prefix, `per_sheet_cap` stays null. The framework auto-filter is on by default.
- **Run configs:** `configs/<name>.yaml` holds only the differences from `config.yaml` plus `run: {step: 0-7, mode: retrieval|end_to_end}`, deep-merged at load; run name `s<step>-<name>`. Steps are design.md §9.3's 0–7 (build-spec's old "stages 1–4" were replaced).
- **Experiment plan** (design.md §9.3): tokenizer → BM25 ×4 chunkings → dense ×4 → hybrid ×4 (picks the chunking) → + reranker → auto-filter off → transforms → end to end. Every choice is made on **dev**; **test** only reports. Decision rule (2026-12-19, design.md §9.3): **recall@budget decides** retrieval choices; MRR and MAP@10 break ties (a recall win that clearly hurts them goes to the user); Ragas context precision/recall are reported only; generation metrics (faithfulness, answer relevancy, citation and refusal accuracy) never pick a retrieval setup: they give the step-7 numbers, tune τ and prompts, and guard the transform at step 7.
- Metrics are computed on **section-level** ranked lists (a chunk maps to every section holding ≥ 30% of its chars; dedupe by first occurrence). MAP uses pooled relevance across all runs, so earlier runs get re-scored at the end of each stage. **Recall@budget** = relevant sections inside the context filled exactly as generation fills it (`assemble_context`: D parents, `context_token_budget` 4,000, tiktoken; the result that crosses the budget goes in whole, then stop: never skip, never cut; each run reports its actual context tokens) ÷ the same pooled relevant sections; empty pool = 0. The judge labels the top 10 chunks plus every chunk in that context. **Section slices** (decided 2026-12-19): a relevant chunk spanning several sections (A/B windows, D parents) credits only the sections whose own slice is also judged relevant; a one-section chunk (C, D children) credits its section by its own label. This applies to the pool and to recall@budget (whatever the slice's share); RR/AP@10 still rank by the 30% rule. It replaced the hidden-sections report (hidden recall shifts were +13 to +16 points for A/B, and riders were inflating the pool). Runs report `below_share_sections`, and **seed recall** (seed sections overlapping the context by ≥ 1 char, no judge; reported only, a check on the judge). Saved runs lacking slice labels: `securebot eval rescore --label`.
- Embeddings are normalized; queries get the bge instruction prefix, chunks and HyDE passages don't. Exact pgvector search, no ANN index.
- The model cites numbers only; code maps `[n]` to chunk/section/URL. Drop out-of-range markers (`bad_citation`); remove code not found verbatim (whitespace-normalized) in a cited chunk (`code_violation`).
- Exact refusal string: `The OWASP Cheat Sheets don't cover this question.` Two gates: rerank score below τ (no LLM call) or the model returning that string. τ and prompts are tuned on the dev set only.
- BM25 tokenizer is a config switch (`bm25.tokenizer: security | plain`, decided 2026-12-19). Compare them on the **dev** set before the stage-1 runs, keep the winner (ties keep `plain`; done 2026-12-19 on dev_v2: a one-question tie, `plain` kept), report both on test. `security` emits the whole term plus its parts for `-`, `.` and `_`. The tokenizer affects BM25 only: not chunk boundaries and not embeddings (both use the bge model's own tokenizer).
- HyDE passages feed dense only; BM25 keeps the original question; HyDE text never reaches the user or the answer context.
- LLM calls use `gpt-6-luna` at its default temperature (it rejects `temperature=0`; decided 2026-12-18 to keep Luna rather than force 0). Repeatability comes from the cache: every call is cached (transforms by mode + prompt version + model + question; relevance labels by question ID + chunk text hash + prompt version + model, in `relevance_labels`). Don't send a `temperature` parameter.
- Datasets are frozen: changes mean new files (`test_v2.jsonl`) and new LangFuse dataset names.
- Out of scope: agents/tool calling, CVE lookups, code scanning, advice beyond the cheat sheets, auth/multi-tenancy, WSTG/ASVS.
