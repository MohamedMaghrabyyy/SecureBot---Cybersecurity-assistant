"""Results tables from saved runs (design.md §9.4): `securebot eval report --set test`.

Reads results/<set>/*.json (no search, no LLM) and writes markdown: the retrieval table, the
end-to-end table, paired bootstrap intervals for the decisions (1,000 resamples, seed 0),
context recall by question type, and the questions with the lowest scores. `--readme` also
copies the tables into README.md between the `<!-- results:start -->` and
`<!-- results:end -->` markers, so the README table always comes from results/.
"""

import json
from pathlib import Path

from securebot.eval.bootstrap import bootstrap_ci, paired_bootstrap

RETRIEVAL = [  # (run name, label), in table order; missing runs are skipped
    ("s0-structure-bm25-plain", "Structure + BM25, `plain` tokenizer"),
    ("s0-structure-bm25-security", "Structure + BM25, `security` tokenizer"),
    ("s1-fixed-bm25", "Fixed + BM25"), ("s1-overlap-bm25", "Overlap + BM25"),
    ("s1-structure-bm25", "Structure + BM25"), ("s1-hierarchical-bm25", "Hierarchical + BM25"),
    ("s2-fixed-dense-hnsw", "Fixed + dense"), ("s2-overlap-dense-hnsw", "Overlap + dense"),
    ("s2-structure-dense-hnsw", "Structure + dense"),
    ("s2-hierarchical-dense-hnsw", "Hierarchical + dense"),
    ("s3-fixed-hybrid", "Fixed + hybrid"), ("s3-overlap-hybrid", "Overlap + hybrid"),
    ("s3-structure-hybrid", "Structure + hybrid"), ("s3-hierarchical-hybrid", "Hierarchical + hybrid"),
    ("s4-overlap-hybrid-rerank", "Overlap + hybrid + MiniLM cross-encoder"),
    ("s4-overlap-hybrid-rerank-bge", "Overlap + hybrid + bge cross-encoder"),
    ("s4-overlap-hybrid-llm-4k", "Overlap + hybrid + LLM reranker"),
    ("s6-rewrite", "… + rewrite"), ("s6-expand", "… + expand"), ("s6-hyde", "… + HyDE"),
]
END_TO_END = [("s7-naive", "Naive: fixed + dense, no reranker"),
              ("s7-best-retrieval", "Best retrieval (overlap + hybrid + LLM reranker)"),
              ("s7-best-hyde", "Best retrieval + HyDE (the final system)")]
COMPARISONS = [  # (before, after, what the step decided)
    ("s1-overlap-bm25", "s3-overlap-hybrid", "hybrid vs BM25 (overlap)"),
    ("s2-overlap-dense-hnsw", "s3-overlap-hybrid", "hybrid vs dense (overlap)"),
    ("s3-fixed-hybrid", "s3-overlap-hybrid", "overlap vs fixed (hybrid)"),
    ("s3-overlap-hybrid", "s4-overlap-hybrid-llm-4k", "+ LLM reranker"),
    ("s4-overlap-hybrid-llm-4k", "s6-hyde", "+ HyDE"),
    ("s6-expand", "s6-hyde", "HyDE vs expand"),
    ("s7-naive", "s7-best-hyde", "final vs naive (end to end)"),
]
RET_COLS = [("context_recall", "Context recall"), ("context_precision", "Context precision"),
            ("recall@5", "R@5"), ("recall@10", "R@10"), ("precision@5", "P@5"),
            ("precision@10", "P@10"), ("mrr", "MRR"), ("map@10", "MAP@10")]
PER_Q = {"context_recall": "context_recall", "mrr": "rr", "map@10": "ap@10"}


def load_runs(results_dir: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(Path(results_dir).glob("*.json"))
            if p.stem.startswith("s")}


def _f(v, digits=3) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def _answerable(run: dict) -> list[dict]:
    return [r for r in run["per_question"] if r["answerable"] and "scores" in r]


def retrieval_table(runs: dict) -> str:
    head = "| Configuration | " + " | ".join(c for _, c in RET_COLS) + " | Tokens | Time / q |"
    lines = [head, "|" + "---|" * (len(RET_COLS) + 3)]
    for name, label in RETRIEVAL + END_TO_END:
        if name not in runs:
            continue
        m = runs[name]["metrics"]
        lines.append(f"| {label} | " + " | ".join(_f(m.get(k)) for k, _ in RET_COLS)
                     + f" | {m['context_tokens_mean']:,.0f} | {m['latency_ms_mean'] / 1000:.1f} s |")
    return "\n".join(lines)


def end_to_end_table(runs: dict) -> str:
    cols = [("faithfulness", "Faithfulness"), ("answer_relevancy", "Answer relevancy"),
            ("citation_accuracy", "Citation accuracy"), ("refusal_accuracy", "Refusal accuracy"),
            ("ragas_context_precision", "Ragas ctx precision"),
            ("ragas_context_recall", "Ragas ctx recall")]
    lines = ["| Configuration | " + " | ".join(c for _, c in cols)
             + " | Missed refusals | False refusals | Refused by | Time / q |",
             "|" + "---|" * (len(cols) + 5)]
    for name, label in END_TO_END:
        if name not in runs or "generation" not in runs[name]["metrics"]:
            continue
        g, m = runs[name]["metrics"]["generation"], runs[name]["metrics"]
        gates = ", ".join(f"{k} {v}" for k, v in sorted(g["refusals_by_gate"].items())) or "–"
        lines.append(f"| {label} | " + " | ".join(_f(g.get(k)) for k, _ in cols)
                     + f" | {g['missed_refusals']} | {g['false_refusals']} | {gates}"
                     f" | {m['latency_ms_mean'] / 1000:.1f} s |")
    return "\n".join(lines)


def _per_question(run: dict, metric: str) -> dict[str, float]:
    return {r["id"]: r["scores"][PER_Q[metric]] for r in _answerable(run)}


def comparisons_table(runs: dict) -> str:
    lines = ["| Step | Metric | Before | After | Difference (95% CI) |", "|---|---|---|---|---|"]
    for before, after, label in COMPARISONS:
        if before not in runs or after not in runs:
            continue
        for metric in ("context_recall", "mrr", "map@10"):
            a, b = _per_question(runs[before], metric), _per_question(runs[after], metric)
            ids = sorted(set(a) & set(b))
            d, lo, hi = paired_bootstrap([a[i] for i in ids], [b[i] for i in ids])
            lines.append(f"| {label} | {dict(RET_COLS)[metric]} | {_f(sum(a[i] for i in ids) / len(ids))}"
                         f" | {_f(sum(b[i] for i in ids) / len(ids))} | {d:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
    return "\n".join(lines)


def generation_ci_table(runs: dict) -> str:
    lines = ["| Configuration | Metric | Mean (95% CI) | n |", "|---|---|---|---|"]
    for name, label in END_TO_END:
        if name not in runs or "generation" not in runs[name]["metrics"]:
            continue
        for metric in ("faithfulness", "answer_relevancy", "citation_accuracy", "refusal_correct"):
            vals = [r["generation"].get(metric) for r in runs[name]["per_question"]]
            vals = [v for v in vals if v is not None]
            if vals:
                m, lo, hi = bootstrap_ci(vals)
                shown = "refusal accuracy" if metric == "refusal_correct" else metric.replace("_", " ")
                lines.append(f"| {label} | {shown} | {m:.3f} ({lo:.3f} to {hi:.3f}) | {len(vals)} |")
    return "\n".join(lines)


def by_type_table(runs: dict) -> str:
    names = [n for n in ("s4-overlap-hybrid-llm-4k", "s6-rewrite", "s6-expand", "s6-hyde")
             if n in runs]
    if not names:
        return ""
    types = sorted({t for n in names for t in runs[n]["metrics"]["by_type"]})
    lines = ["| Question type | n | " + " | ".join(dict(RETRIEVAL).get(n, n) for n in names) + " |",
             "|" + "---|" * (len(names) + 2)]
    for t in types:
        bt = [runs[n]["metrics"]["by_type"].get(t, {}) for n in names]
        lines.append(f"| {t} | {bt[0].get('n', '')} | "
                     + " | ".join(_f(b.get("context_recall")) for b in bt) + " |")
    return "\n".join(lines) + "\n\n(context recall per question type)"


def worst_table(runs: dict, name: str = "s7-best-hyde", n: int = 5) -> str:
    if name not in runs:
        return ""
    recs = [r for r in runs[name]["per_question"] if r["answerable"] and "scores" in r]
    def key(r):
        g = r.get("generation", {})
        return (r["scores"]["context_recall"], g.get("faithfulness") or 0)
    lines = ["| Question | Type | Context recall | MRR | Faithfulness | Refused |",
             "|---|---|---|---|---|---|"]
    for r in sorted(recs, key=key)[:n]:
        g = r.get("generation", {})
        lines.append(f"| {r['id']} | {r['type']} | {_f(r['scores']['context_recall'])} | "
                     f"{_f(r['scores']['rr'])} | {_f(g.get('faithfulness'))} | {r.get('refused', '')} |")
    return "\n".join(lines)


def build_report(set_name: str, results_dir: Path = Path("results")) -> str:
    runs = load_runs(Path(results_dir) / set_name)
    any_run = next(iter(runs.values()), None)
    n_q = any_run["metrics"]["n_questions"] if any_run else 0
    n_a = any_run["metrics"]["n_answerable"] if any_run else 0
    parts = [f"Set `{set_name}`: {n_q} questions, {n_a} answerable. Generated by "
             f"`securebot eval report --set {set_name}` from `results/{set_name}/`.",
             "### Retrieval\n\nContext recall, R@k, MRR and MAP@10 come from the seed sections "
             "(no judge); context precision and P@k from the yes/no relevance judge. "
             "Time / q is measured with whatever LLM caches earlier runs left (runs that "
             "share a transform or rerank call read it from the cache), so compare it only "
             "roughly; first-call timings are in results/m6-summary.md.\n\n"
             + retrieval_table(runs)]
    e2e = end_to_end_table(runs)
    if e2e.count("\n") > 1:
        parts.append("### End to end\n\nFaithfulness, answer relevancy and the Ragas context "
                     "metrics come from Ragas 0.4.4; citation accuracy from our citation judge; "
                     "refusal accuracy from the `answerable` flag (all questions).\n\n" + e2e)
    parts.append("### Paired bootstrap, 95% intervals (1,000 resamples, seed 0)\n\n"
                 + comparisons_table(runs))
    g = generation_ci_table(runs)
    if g.count("\n") > 1:
        parts.append("### Answer-quality means with 95% intervals\n\n" + g)
    bt = by_type_table(runs)
    if bt:
        parts.append("### By question type\n\n" + bt)
    w = worst_table(runs)
    if w:
        parts.append("### Lowest-scoring answerable questions (final system)\n\n" + w)
    return "\n\n".join(parts) + "\n"


def write_readme(report: str, readme: Path = Path("README.md")) -> None:
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start not in text or end not in text:
        raise ValueError(f"{readme} has no {start} ... {end} markers")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    readme.write_text(f"{before}{start}\n{report}{end}{after}", encoding="utf-8")
