"""Answer-quality scores for end-to-end runs (step 7, design.md §9.2).

Per question: refusal_correct (refused == not answerable, all rows); for answered rows Ragas
faithfulness and answer relevancy and citation accuracy; for answerable rows Ragas context
precision and recall (reported only). `summarize` gives the run-level numbers, including
missed refusals (unanswerable but answered), false refusals (answerable but refused) and
which gate refused.
"""

from collections import Counter

from securebot.eval.ranking_metrics import mean

GEN_METRICS = ("faithfulness", "answer_relevancy", "citation_accuracy",
               "ragas_context_precision", "ragas_context_recall")


class GenerationScorer:
    def __init__(self, ragas, citations):
        """`ragas`: RagasScorer (or a fake with .score(rows)); `citations`: CitationJudge."""
        self.ragas, self.citations = ragas, citations

    def score(self, records: list[dict], rows: dict[str, dict],
              contexts: dict[str, list[str]]) -> None:
        """Adds rec["generation"] to every record (rows: id -> dataset row)."""
        ragas_rows = []
        for rec in records:
            row = rows[rec["id"]]
            ragas_rows.append({"question": row["question"],
                               "answer": None if rec["refused"] else rec["answer"],
                               "contexts": contexts[rec["id"]],
                               "reference": row.get("reference_answer") if row["answerable"] else None})
        ragas_scores = self.ragas.score(ragas_rows)
        for rec, rs in zip(records, ragas_scores):
            gen = {"refusal_correct": float(rec["refused"] == (not rec["answerable"])), **rs}
            if not rec["refused"]:
                gen |= self.citations.score(rec["answer"], contexts[rec["id"]])
            rec["generation"] = gen


def summarize(records: list[dict]) -> dict:
    if not any("generation" in r for r in records):
        return {}
    answered = [r for r in records if not r["refused"]]
    out = {"refusal_accuracy": mean([r["generation"]["refusal_correct"] for r in records]),
           "missed_refusals": sum(1 for r in records if not r["answerable"] and not r["refused"]),
           "false_refusals": sum(1 for r in records if r["answerable"] and r["refused"]),
           "refusals_by_gate": dict(Counter(r["refusal_gate"] for r in records if r["refused"])),
           "n_answered": len(answered)}
    for m in GEN_METRICS:
        vals = [r["generation"].get(m) for r in records]
        vals = [v for v in vals if v is not None]
        out[m] = mean(vals) if vals else None
        out[f"{m}_n"] = len(vals)
    return out
