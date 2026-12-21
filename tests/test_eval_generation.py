"""M7 scoring pieces with fakes: Ragas wrapper, citation accuracy, bootstrap, end-to-end runs."""

from types import SimpleNamespace

import pytest

from securebot.eval import run as R
from securebot.eval.bootstrap import bootstrap_ci, paired_bootstrap
from securebot.eval.citation_metrics import CitationJudge, claims
from securebot.eval.generation_metrics import GenerationScorer, summarize
from securebot.eval.ragas_metrics import RagasScorer, strip_markers
from securebot.eval.relevance_judge import RelevanceJudge
from securebot.types import Answer, Candidate

from test_run import C1, C2, REGIONS, ROWS, DictStore, FakeClient as RelClient, FixedRetriever


class FakeMetric:
    def __init__(self, value):
        self.value, self.calls = value, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(value=self.value)


def fake_metrics():
    return {"faithfulness": FakeMetric(0.9), "answer_relevancy": FakeMetric(0.8),
            "ragas_context_precision": FakeMetric(0.7), "ragas_context_recall": FakeMetric(0.6)}


def test_ragas_wrapper_returns_all_four_metrics_on_two_fixture_rows():
    m = fake_metrics()
    rows = [{"question": "q1", "answer": "Use Argon2id [1].", "contexts": ["argon2id"],
             "reference": "Argon2id."},
            {"question": "q2", "answer": "Salt it [2][1].", "contexts": ["a", "b"],
             "reference": "Salt."}]
    out = RagasScorer(m).score(rows)
    assert out == [{"faithfulness": 0.9, "answer_relevancy": 0.8,
                    "ragas_context_precision": 0.7, "ragas_context_recall": 0.6}] * 2
    assert m["faithfulness"].calls[0]["response"] == "Use Argon2id."   # markers removed


def test_ragas_skips_answer_metrics_for_a_refusal_and_context_metrics_without_reference():
    out = RagasScorer(fake_metrics()).score(
        [{"question": "q", "answer": None, "contexts": ["x"], "reference": "r"},
         {"question": "q", "answer": "a", "contexts": ["x"], "reference": None}])
    assert set(out[0]) == {"ragas_context_precision", "ragas_context_recall"}
    assert set(out[1]) == {"faithfulness", "answer_relevancy"}


def test_strip_markers():
    assert strip_markers("A [1][2]. B [3].") == "A. B."


def test_claims_split_at_marker_groups():
    text = "- Use Argon2id. [1][5]\n- Salt each password [3].\nTrailing text."
    assert claims(text) == [("Use Argon2id.", [1, 5]), ("Salt each password", [3])]


class CiteClient:
    """SUPPORTED when the source contains the claim's first word (lower-cased)."""
    def __init__(self):
        self.calls = 0
        self.responses = self

    def create(self, *, model, input):
        self.calls += 1
        claim = input.split("Claim from the answer:\n", 1)[1].split("\n", 1)[0]
        source = input.split("for it (an excerpt from the OWASP Cheat Sheet Series):\n", 1)[1]
        word = claim.split()[0].lower()
        return SimpleNamespace(output_text="SUPPORTED" if word in source.lower() else "NOT_SUPPORTED")


JCFG = {"models": {"judge": "j"}, "prompts": {"citation_judge": "citation_judge_v1"},
        "eval": {"judge_workers": 2}}


def test_citation_accuracy_counts_supported_pairs_and_caches(tmp_path):
    client = CiteClient()
    j = CitationJudge(JCFG, client, cache_dir=tmp_path)
    s = j.score("Argon2id is best [1][2]. Salt it [9].", ["argon2id text", "bcrypt text"])
    assert s["citation_accuracy"] == 0.5 and s["citation_pairs"] == 2   # [9] is out of range
    j.score("Argon2id is best [1][2]. Salt it [9].", ["argon2id text", "bcrypt text"])
    assert client.calls == 2


def test_bootstrap_is_reproducible_with_seed_0():
    vals = [0.0, 1.0, 0.5, 1.0, 0.25]
    assert bootstrap_ci(vals) == bootstrap_ci(vals)
    m, lo, hi = bootstrap_ci(vals)
    assert m == pytest.approx(0.55) and lo <= m <= hi
    d, lo, hi = paired_bootstrap([0, 0, 0], [1, 1, 1])
    assert (d, lo, hi) == (1.0, 1.0, 1.0)


class FakeAnswerer:
    def __init__(self, refuse_ids=()):
        self.refuse_ids = set(refuse_ids)
        self.last_candidates = []

    def answer(self, question, filters=None):
        self.last_candidates = [Candidate(C1, {}), Candidate(C2, {})]
        refused = question in self.refuse_ids
        return Answer(text="REFUSED" if refused else "Argon2id is fine [1].", refused=refused,
                      refusal_gate="model" if refused else None, citations=[],
                      context=[Candidate(C1, {})], query_strings=[question],
                      timings_ms={"generate": 1}, trace_id=None)


def test_end_to_end_run_adds_generation_scores(tmp_path):
    store = DictStore()
    cfg = {"run": {"name": "s7-toy", "step": 7, "mode": "end_to_end"},
           "context_token_budget": 4000, "eval": {"judge_workers": 2},
           "corpus": {"commit": "abc"}, "auto_framework_filter": False,
           "models": {"judge": "j"}, "prompts": {"relevance_judge": "relevance_judge_v1"}}
    judge = RelevanceJudge(RelClient(), store, cfg)
    gen = GenerationScorer(RagasScorer(fake_metrics()),
                           CitationJudge(JCFG, CiteClient(), cache_dir=tmp_path / "c"))
    result = R.run_experiment("dev", cfg, ROWS, FixedRetriever([C1]), judge, store,
                              R.ChunkIndex.from_chunks([C1, C2]), REGIONS,
                              results_dir=tmp_path, answerer=FakeAnswerer(), generation=gen)
    q1, q2 = result["per_question"]
    assert q1["ranked_chunk_ids"] == ["c1", "c2"] and q1["context_chunk_ids"] == ["c1"]
    assert q1["generation"]["refusal_correct"] == 1.0 and q1["generation"]["faithfulness"] == 0.9
    assert q1["generation"]["citation_accuracy"] == 1.0                 # "argon2id" in C1
    assert q2["generation"]["refusal_correct"] == 0.0                   # unanswerable, answered
    g = result["metrics"]["generation"]
    assert (g["refusal_accuracy"], g["missed_refusals"], g["false_refusals"]) == (0.5, 1, 0)
    assert g["faithfulness"] == pytest.approx(0.9) and g["n_answered"] == 2


def test_summarize_counts_gates_and_false_refusals():
    recs = [{"answerable": True, "refused": True, "refusal_gate": "model",
             "generation": {"refusal_correct": 0.0}},
            {"answerable": False, "refused": True, "refusal_gate": "retrieval",
             "generation": {"refusal_correct": 1.0}}]
    g = summarize(recs)
    assert g["false_refusals"] == 1 and g["refusals_by_gate"] == {"model": 1, "retrieval": 1}
    assert g["faithfulness"] is None and g["n_answered"] == 0


def test_end_to_end_needs_an_answerer(tmp_path):
    cfg = {"run": {"name": "x", "step": 7, "mode": "end_to_end"}, "eval": {"judge_workers": 1}}
    with pytest.raises(ValueError):
        R.run_experiment("dev", cfg, ROWS, None, None, None, None, REGIONS, results_dir=tmp_path)
