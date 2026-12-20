"""Reranker with a fake cross-encoder: no model download, no LLM."""

from securebot.retrieve.rerank import Reranker
from securebot.types import Candidate, Chunk


def ch(cid, text):
    return Chunk(chunk_id=cid, strategy="fixed", sheet_id="S", section_ids=["S#a"], start_char=0,
                 end_char=len(text), token_count=1, has_code=False, prefix="", text=text)


class FakeModel:
    """Score = number of question words in the text; a tokenizer that counts words."""
    max_length = 6

    def __init__(self):
        self.calls = []

    def predict(self, pairs, show_progress_bar=False):
        self.calls.append(list(pairs))
        return [float(len(set(q.split()) & set(t.split()))) for q, t in pairs]

    def tokenizer(self, q, t, truncation=False):
        return {"input_ids": q.split() + t.split()}


CFG = {"rerank": {"model": "fake", "top_n": 3}}
CANDS = [Candidate(ch("a", "nothing here"), {"rrf_rank": 1}),
         Candidate(ch("b", "csrf token"), {"rrf_rank": 2}),
         Candidate(ch("c", "csrf"), {"rrf_rank": 3}),
         Candidate(ch("d", "csrf token cookie"), {"rrf_rank": 4})]


def test_reorders_only_the_top_n_and_keeps_the_rest():
    model = FakeModel()
    out = Reranker(CFG, model).rerank("csrf token", CANDS)
    assert [c.chunk.chunk_id for c in out] == ["b", "c", "a", "d"]   # d is beyond top_n 3
    assert [c.scores["rerank_rank"] for c in out[:3]] == [1, 2, 3]
    assert out[0].scores == {"rrf_rank": 2, "rerank": 2.0, "rerank_rank": 1}
    assert out[3].scores == {"rrf_rank": 4}
    assert len(model.calls[0]) == 3 and model.calls[0][0][0] == "csrf token"


def test_ties_keep_the_retriever_order_and_inputs_are_not_changed():
    out = Reranker({"rerank": {"model": "fake", "top_n": 10}}, FakeModel()).rerank("zzz", CANDS)
    assert [c.chunk.chunk_id for c in out] == ["a", "b", "c", "d"]   # all score 0
    assert "rerank" not in CANDS[0].scores


def test_empty_and_warm_up_and_truncation():
    model = FakeModel()
    r = Reranker(CFG, model)
    assert r.rerank("q", []) == []
    r.warm_up()
    assert len(model.calls) == 1
    # limit 6 tokens: "a b" + 5 words = 7 > 6; "a b" + 2 words = 4
    assert r.truncated("a b", ["one two three four five", "one two"]) == 1
