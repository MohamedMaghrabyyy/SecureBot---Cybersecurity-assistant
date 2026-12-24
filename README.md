# SecureBot: a cybersecurity assistant grounded in the OWASP Cheat Sheets

SecureBot answers web-application security questions from the
[OWASP Cheat Sheet Series](https://cheatsheetseries.owasp.org/) (144 sheets, pinned commit
`ad0e0e6`). Every claim cites a sheet and section, the links are built by code (the model only
writes `[n]`), and a question the sheets don't cover gets a fixed refusal.

On the 50-question test set (42 answerable, 8 not), the final system finds **90.5%** of the seed
sections, puts a relevant chunk first or near the top (**MRR 0.846**), stays **97.6% faithful** to
its sources, and refuses **8 of 8** unanswerable questions with **no** false refusals.

## Example answers (test set, final system)

**q038, everyday wording.** *"Someone could type a script into our comment box and it would run in other visitors' browsers. How do we stop that?"*

> Treat comments as untrusted data. Render them as text using your framework's default escaping, or use HTML entity encoding when placing them in an HTML body; this displays the content without executing it as code. [1][2][3]
>
> If comments are meant to contain HTML, sanitize them with a maintained HTML sanitizer instead. [1][4]
>
> [1] Cross Site Scripting Prevention › [Output Encoding](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html#output-encoding) · [2][3] › [XSS Prevention Rules Summary](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html#xss-prevention-rules-summary) · [4] › [Dangerous Contexts](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html#dangerous-contexts)

**q010, direct.** *"How do I stop attackers from forging JWTs with the "none" algorithm?"*

> Ensure your JWT parser rejects `"alg":"none"`; recent JWT libraries should disable it by default. [1] Also require JWTs to be integrity-protected with a signature or MAC, and do not allow unsecured JWTs. [2]
>
> [1] JSON Web Token › [Unsecured JWTs](https://cheatsheetseries.owasp.org/cheatsheets/JSON_Web_Token_Cheat_Sheet.html#unsecured-jwts) · [2] REST Security › [JWT](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html#jwt)

**q043, not covered.** *"What is the CVSS score of the Log4Shell vulnerability?"*

> The OWASP Cheat Sheets don't cover this question.

## How it works

```
question
  → HyDE: the LLM writes a short cheat-sheet-style passage (used only for search)
  → BM25 on the question  +  dense search (bge-base, pgvector HNSW) on the passage, top 50 each
  → reciprocal rank fusion (k = 60), top 30
  → LLM reranker: one call orders the 30 chunks for the original question
  → fill a 4,000-token context, numbered [1]..[n]
  → answer (streamed) → map [n] to sheet, section and URL; drop bad markers; remove code not in a cited chunk
```

- **Offline:** the sheets are parsed into a section tree (3,355 sections with stable IDs), cut by
  one of four chunkers (fixed, overlapping, structure-aware, hierarchical), embedded locally with
  `BAAI/bge-base-en-v1.5` and stored in Postgres + pgvector.
- **Every stage is a config switch** (`config.yaml`); each experiment is one small overlay file in
  `configs/`. No RAG framework: BM25, fusion, the rerankers and the metrics are plain Python.
- **Every LLM call is cached** (transforms, reranker, answers, judges), so reruns are free and
  repeatable even though `gpt-6-luna` has no temperature 0.
- **Tracing:** each request and eval question is one LangFuse trace (transform, bm25, dense,
  fusion, rerank, context, generate, postcheck); saved runs are published as LangFuse experiments.

## Quick start

```bash
cp .env.example .env              # OPENAI_API_KEY, DATABASE_URL, optional LangFuse keys
docker compose up -d              # Postgres 16 + pgvector
uv sync                           # Python 3.12 environment from uv.lock
uv run securebot ingest           # clone the pinned corpus, parse sheets and sections
uv run securebot index --strategy all   # chunk + embed (CPU; about 3 h the first time, resumable)
uv run securebot ask "How should I store user passwords?"     # streamed, cited answer
uv run uvicorn securebot.api.app:app                          # page + API at http://localhost:8000
```

API: `POST /ask`, `POST /ask/stream` (server-sent events), `POST /retrieve` (ranked chunks with
every stage's score), `GET /sheets/{id}`, `GET /health`.

Evaluation: `securebot eval run --set test --config configs/<name>.yaml`, then
`securebot eval report --set test --readme` regenerates the tables below from `results/test/`.

## Results (test set)

Every choice was made on the dev set (`dev_v3`, 15 questions). The test set (50 questions) was
run once, at the end, only to report.

### What each metric measures

| Metric | What it measures | Stage | Made by | Scored against |
|---|---|---|---|---|
| Context recall | share of the question's seed sections found in the 4,000-token context | retrieval | custom | seed sections (ground truth, no LLM) |
| R@5 / R@10 | the same, for the top 5 / 10 ranked chunks | retrieval | custom | seed sections |
| MRR | 1 / rank of the first chunk that hits a seed section | retrieval | custom | seed sections |
| MAP@10 | how high all the seed sections rank, not just the first | retrieval | custom | seed sections |
| Context precision | share of context chunks that are relevant | retrieval | custom | LLM judge (yes/no per chunk) |
| P@5 / P@10 | the same, for the top 5 / 10 ranked chunks | retrieval | custom | LLM judge |
| Faithfulness | share of the answer's claims supported by the context | answer | Ragas | LLM judge |
| Answer relevancy | how directly the answer addresses the question | answer | Ragas | LLM + embeddings |
| Citation accuracy | share of cited sources that really support their claim | answer | custom | LLM judge |
| Refusal accuracy | refuses exactly the questions the sheets don't cover | answer | custom | `answerable` flag (ground truth) |

*Seed sections* are the sheet sections that answer a question, listed in the dataset. A chunk
hits a seed when they overlap by at least 30% of the chunk or of the seed. **Context recall
decides** every retrieval choice (MRR and MAP@10 break ties); answer metrics never pick the
retrieval setup.

<!-- results:start -->
Test set: 50 questions (42 answerable). Generated by `securebot eval report --set test` from `results/test/`.

### Retrieval

| Configuration | Context recall | Context precision | R@5 | R@10 | P@5 | P@10 | MRR | MAP@10 |
|---|---|---|---|---|---|---|---|---|
| Structure + BM25 (`plain` tokenizer) | 0.702 | 0.435 | 0.464 | 0.571 | 0.605 | 0.545 | 0.360 | 0.298 |
| Structure + BM25 (`security` tokenizer) | 0.726 | 0.431 | 0.488 | 0.571 | 0.605 | 0.536 | 0.340 | 0.285 |
| Fixed + BM25 | 0.667 | 0.559 | 0.571 | 0.619 | 0.705 | 0.607 | 0.431 | 0.381 |
| Overlap + BM25 | 0.726 | 0.596 | 0.595 | 0.679 | 0.729 | 0.636 | 0.451 | 0.401 |
| Hierarchical + BM25 | 0.631 | 0.548 | 0.440 | 0.548 | 0.571 | 0.502 | 0.310 | 0.250 |
| Fixed + dense | 0.762 | 0.571 | 0.595 | 0.690 | 0.752 | 0.610 | 0.529 | 0.466 |
| Overlap + dense | 0.821 | 0.609 | 0.702 | 0.810 | 0.776 | 0.643 | 0.692 | 0.633 |
| Structure + dense | 0.774 | 0.460 | 0.607 | 0.679 | 0.714 | 0.605 | 0.502 | 0.448 |
| Hierarchical + dense | 0.726 | 0.595 | 0.631 | 0.679 | 0.705 | 0.595 | 0.494 | 0.443 |
| Fixed + hybrid | 0.857 | 0.604 | 0.631 | 0.762 | 0.752 | 0.657 | 0.515 | 0.460 |
| Overlap + hybrid | 0.857 | 0.647 | 0.690 | 0.786 | 0.781 | 0.698 | 0.562 | 0.509 |
| Structure + hybrid | 0.798 | 0.484 | 0.571 | 0.714 | 0.662 | 0.598 | 0.438 | 0.364 |
| Hierarchical + hybrid | 0.655 | 0.596 | 0.548 | 0.571 | 0.652 | 0.576 | 0.402 | 0.325 |
| Overlap + hybrid + MiniLM cross-encoder | 0.774 | 0.649 | 0.595 | 0.714 | 0.757 | 0.681 | 0.479 | 0.426 |
| Overlap + hybrid + bge cross-encoder | 0.798 | 0.690 | 0.631 | 0.774 | 0.810 | 0.719 | 0.598 | 0.548 |
| Overlap + hybrid + LLM reranker | 0.929 | 0.838 | 0.869 | 0.929 | 0.995 | 0.890 | 0.805 | 0.739 |
| … + rewrite | 0.917 | 0.846 | 0.917 | 0.917 | 0.995 | 0.907 | 0.860 | 0.778 |
| … + expand | 0.929 | 0.867 | 0.881 | 0.929 | 1.000 | 0.926 | 0.832 | 0.761 |
| **… + HyDE (final system)** | 0.905 | 0.882 | 0.845 | 0.905 | 1.000 | 0.933 | 0.846 | 0.769 |

### Answer quality

| Configuration | Context recall | Faithfulness | Answer relevancy | Citation accuracy | Refusal accuracy |
|---|---|---|---|---|---|
| Naive: fixed + dense, no reranker | 0.762 | 0.971 | 0.833 | 0.853 | 1.000 |
| Overlap + hybrid + LLM reranker | 0.929 | 0.954 | 0.816 | 0.832 | 1.000 |
| **… + HyDE (final system)** | 0.905 | 0.976 | 0.799 | 0.786 | 1.000 |
<!-- results:end -->

### What the experiments showed

- **The BM25 tokenizer barely matters:** both `plain` and `security` (which also keeps terms
  like `x-frame-options` whole) were tested with BM25 on all four chunkers on dev. `security`
  made negligible gains, so we continued with the simpler `plain`.
- **Hybrid beats BM25 alone:** context recall 0.857 vs 0.726. Dense alone puts its first hit
  higher (MRR 0.69 vs 0.56); the reranker fixes that.
- **The LLM reranker is the biggest gain:** MRR 0.56 → 0.81, context recall 0.86 → 0.93. Two
  cross-encoders (MiniLM, bge-reranker-base) brought no gains.
- **Chunking matters less once the reranker is on:** fixed and overlap tie on test; the
  hierarchical chunker is worst.
- **HyDE won on dev but not on test:** dev context recall 0.809 → 0.924, test 0.929 → 0.905, which
  is noise at 42 questions. It stays, because switching now would mean tuning on the test set.
- **Answer metrics don't reward better retrieval:** the naive system scores as well on
  faithfulness and citation accuracy while finding far fewer seed sections (0.762 vs 0.905). An
  answer can be faithful to weak context; it just leaves things out. There is no completeness
  metric yet.
- **Refusal works from the prompt alone:** 8 of 8 uncovered questions refused, none of the 42
  others.

### RRF k: 1 vs 60 (dev set)

Fusion keeps the top 30 of BM25's and dense's top 50s, scoring each chunk `1 / (k + rank)` per list.

| k | Context recall | Context precision | MRR | MAP@10 |
|---|---|---|---|---|
| **60** (used) | 0.924 | 0.786 | 1.000 | 0.918 |
| 1 | 0.938 | 0.807 | 1.000 | 0.911 |

Practically no difference: the two top-30 lists share 28.2 of 30 chunks on average, so k only
swaps the 1–3 borderline chunks, and the reranker sets the final order. k stays at the standard 60.

### Known weaknesses

- **The model grades itself.** The judges, Ragas, the reranker and the generator are all
  gpt-6-luna, so the LLM-judged numbers may be flattering. A hand check found the relevance judge
  lenient (3 of 15 "relevant" labels wrong). Recall, MRR and MAP use no LLM.
- **Test seeds are narrow:** 1–2 per question, while `dev_v3` lists every answering section
  (~4). A test answer that uses another correct section counts as a miss, so test recall is a
  lower bound. Example: q041 scores recall 0 but answers correctly from *Authentication
  Responses* instead of the listed *Authentication and Error Messages*.
- **Small sets:** 42 answerable test questions and 12 dev ones; differences under ~5 points are noise.
- **Citation accuracy is strict:** a sentence citing two sources that each support half of it
  is often marked wrong for both.
- **Slow on a new question:** about 24 s (HyDE ~15 s, rerank ~5 s, answer ~3 s); about 1 s when
  cached.

## Project layout

```
securebot/
  ingest/     parser, slug rule (byte-for-byte with the site's anchors), manifest
  chunking/   fixed, overlap, structure, hierarchical (never split a code block)
  index/      BM25, bge embeddings, Postgres access
  retrieve/   bm25 + dense + RRF pipeline, rerankers, filters, context assembly
  transform/  rewrite, expand, HyDE (cached)
  generate/   prompt, citation mapping, code check, refusal, streaming
  api/        FastAPI app + static page
  eval/       seed metrics, relevance judge, Ragas wrapper, citation judge, runner, report
configs/      one overlay per experiment (s0 … s7)
data/         frozen eval sets (test.jsonl, dev_v3.jsonl, …)
results/      every run as JSON, per-milestone summaries, report.md
```

Tests: `uv run pytest -m "not slow"` (about 230 tests; unit tests never call an LLM).
Milestone write-ups: `results/m2-summary.md` … `results/m7-summary.md`.
