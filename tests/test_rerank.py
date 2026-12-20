"""Reranker with a fake cross-encoder: no model download, no LLM."""

from securebot.retrieve.rerank import Reranker
from securebot.types import Candidate, Chunk


def ch(cid, text):
    return Chunk(chunk_id=cid, strategy="fixed", sheet_id="S", section_ids=["S#a"], start_char=0,
                 end_char=len(text), token_count=1, has_code=False, prefix="", text=text)


class FakeModel:
    """Score = number of question words in the text; a tokenizer that counts words."""
    max_seq_length = 6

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


# ---- LLM reranker (fake client, no API call) -------------------------------------------

from types import SimpleNamespace

from securebot.retrieve.rerank import LLMReranker, make_reranker, parse_order

LLM_CFG = {"rerank": {"top_n": 3, "kind": "llm"}, "models": {"reranker_llm": "m"},
           "prompts": {"rerank_llm": "rerank_llm_v1"}}


class FakeClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.responses = self

    def create(self, *, model, input):
        self.calls.append(input)
        return SimpleNamespace(output_text=self.reply)


def test_parse_order_drops_junk_and_appends_missing():
    assert parse_order("3, 1, 2", 3) == [2, 0, 1]
    assert parse_order("2, 2, 9, 0", 3) == [1, 0, 2]     # repeat, out of range dropped
    assert parse_order("no numbers", 2) == [0, 1]


def test_llm_rerank_orders_head_caches_and_keeps_tail(tmp_path):
    client = FakeClient("3, 1")
    r = LLMReranker(LLM_CFG, client, cache_dir=tmp_path)
    out = r.rerank("csrf token", CANDS)
    assert [c.chunk.chunk_id for c in out] == ["c", "a", "b", "d"]
    assert out[0].scores["rerank_rank"] == 1 and out[0].scores["rerank"] == 1.0
    assert out[3].scores == {"rrf_rank": 4}
    assert "csrf token" in client.calls[0] and "[3] csrf" in client.calls[0]
    r.rerank("csrf token", CANDS)
    assert len(client.calls) == 1                       # second time from the cache


def test_make_reranker_picks_the_kind():
    assert isinstance(make_reranker(LLM_CFG), LLMReranker)


def test_qwen3_reranker_orders_by_p_yes_and_keeps_tail(monkeypatch):
    from securebot.retrieve.rerank import Qwen3Reranker
    r = Qwen3Reranker({"rerank": {"model": "fake", "top_n": 3, "kind": "qwen3"}},
                      model=object(), tokenizer=object())
    monkeypatch.setattr(r, "_scores", lambda q, texts: [0.1, 0.9, 0.5][:len(texts)])
    out = r.rerank("csrf token", CANDS)
    assert [c.chunk.chunk_id for c in out] == ["b", "c", "a", "d"]
    assert out[0].scores["rerank"] == 0.9 and out[3].scores == {"rrf_rank": 4}
    assert isinstance(make_reranker({"rerank": {"model": "m", "top_n": 3, "kind": "qwen3"}}), Qwen3Reranker)
