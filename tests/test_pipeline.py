"""Retrieval pipeline: BM25 (M2), dense and hybrid (M3, with a fake dense searcher)."""

import pytest

from securebot.retrieve.pipeline import Retriever
from securebot.types import Chunk


def chunk(cid, sheet, text):
    return Chunk(chunk_id=cid, strategy="structure", sheet_id=sheet, section_ids=[f"{sheet}#a"],
                 start_char=0, end_char=1, token_count=1, has_code=False, prefix="", text=text,
                 parent_chunk_id=None)


CHUNKS = [chunk("g", "Cross-Site_Request_Forgery_Prevention_Cheat_Sheet", "csrf token defense"),
          chunk("dj", "Django_Security_Cheat_Sheet", "django csrf token middleware"),
          chunk("lv", "Laravel_Cheat_Sheet", "laravel csrf token blade")]


def cfg(**over):
    c = {"retriever": "bm25", "rerank": {"enabled": False}, "query_transform": "none",
         "candidates_per_list": 50, "auto_framework_filter": True,
         "bm25": {"k1": 1.2, "b": 0.75, "tokenizer": "plain"}, "rrf_k": 60, "fusion_top_n": 30}
    c.update(over)
    return c


def test_ranks_and_scores_are_recorded():
    cands = Retriever(cfg(), CHUNKS).retrieve("csrf token")
    assert [c.scores["bm25_rank"] for c in cands] == list(range(1, len(cands) + 1))
    assert all(c.scores["bm25"] > 0 for c in cands)


def test_candidates_per_list_limits_the_list():
    assert len(Retriever(cfg(candidates_per_list=2), CHUNKS).retrieve("csrf token")) == 2


def test_auto_filter_applies_inside_retrieve():
    ids = {c.chunk.chunk_id for c in Retriever(cfg(), CHUNKS).retrieve("csrf token in Django")}
    assert ids == {"g", "dj"}
    ids = {c.chunk.chunk_id for c in
           Retriever(cfg(auto_framework_filter=False), CHUNKS).retrieve("csrf token in Django")}
    assert "lv" in ids


@pytest.mark.parametrize("over,msg", [
    ({"query_transform": "hyde"}, "M5"),
])
def test_unbuilt_stages_raise_instead_of_running_something_else(over, msg):
    with pytest.raises(NotImplementedError, match=msg):
        Retriever(cfg(**over), CHUNKS)


class FakeDense:
    """Ranks chunks by how many question words they share; records the filters it got."""
    def __init__(self, chunks):
        self.chunks, self.filters = chunks, []

    def search(self, question, k, filters=None):
        from securebot.retrieve.filters import keep_allowed
        self.filters.append(filters)
        words = set(question.lower().split())
        scored = [(c, len(words & set(c.text.split())) / 10) for c in self.chunks]
        return keep_allowed(sorted(scored, key=lambda x: -x[1])[:k], filters)  # search, then cut


def test_dense_ranks_are_recorded_and_the_auto_filter_is_passed():
    dense = FakeDense(CHUNKS)
    cands = Retriever(cfg(retriever="dense"), CHUNKS, dense=dense).retrieve("csrf token in Django")
    assert [c.scores["dense_rank"] for c in cands] == list(range(1, len(cands) + 1))
    assert "bm25" not in cands[0].scores and "dense" in cands[0].scores
    assert {c.chunk.chunk_id for c in cands} == {"g", "dj"}       # Laravel filtered out
    assert "Django_Security_Cheat_Sheet" in dense.filters[0]["allowed_framework_sheets"]


@pytest.mark.parametrize("retriever", ["dense", "hybrid"])
def test_dense_and_hybrid_without_a_searcher_are_refused(retriever):
    with pytest.raises(ValueError, match="dense searcher"):
        Retriever(cfg(retriever=retriever), CHUNKS)


class ReversedDense(FakeDense):
    """Ranks the chunks in the opposite order to BM25, so fusion has something to do."""
    def search(self, question, k, filters=None):
        return list(reversed(super().search(question, k, filters)))


def test_hybrid_fuses_both_lists_with_rrf():
    dense = ReversedDense(CHUNKS)
    r = Retriever(cfg(retriever="hybrid", auto_framework_filter=False), CHUNKS, dense=dense)
    cands = r.retrieve("csrf token")
    bm25 = [c.chunk.chunk_id for c in Retriever(cfg(auto_framework_filter=False), CHUNKS)
            .retrieve("csrf token")]
    assert {c.chunk.chunk_id for c in cands} == set(bm25)
    for c in cands:                               # each candidate keeps both ranks
        s = c.scores
        assert s["rrf"] == pytest.approx(1 / (60 + s["bm25_rank"]) + 1 / (60 + s["dense_rank"]))
    assert [c.scores["rrf_rank"] for c in cands] == [1, 2, 3]
    assert all(a.scores["rrf"] >= b.scores["rrf"] for a, b in zip(cands, cands[1:]))


def test_hybrid_keeps_fusion_top_n_and_passes_filters_to_both():
    dense = FakeDense(CHUNKS)
    cands = Retriever(cfg(retriever="hybrid", fusion_top_n=1), CHUNKS, dense=dense) \
        .retrieve("csrf token in Django")
    assert len(cands) == 1 and cands[0].chunk.chunk_id in {"g", "dj"}
    assert "allowed_framework_sheets" in dense.filters[0]


class FakeReranker:
    """Scores a chunk by its position in `preferred` (first = best); records its calls."""
    model_name, top_n = "fake-cross-encoder", 2

    def __init__(self, preferred):
        self.preferred, self.questions = preferred, []

    def rerank(self, question, candidates):
        from securebot.retrieve.rerank import Reranker
        self.questions.append(question)
        r = Reranker({"rerank": {"model": self.model_name, "top_n": self.top_n}}, model=self)
        return r.rerank(question, candidates)

    def predict(self, pairs, show_progress_bar=False):
        return [len(self.preferred) - self.preferred.index(t) if t in self.preferred else 0.0
                for _, t in pairs]


def test_reranker_reorders_the_candidates_with_the_original_question():
    plain = Retriever(cfg(auto_framework_filter=False), CHUNKS).retrieve("csrf token")
    first, second = plain[0].chunk, plain[1].chunk
    fake = FakeReranker([second.text, first.text])          # prefers the second one
    r = Retriever(cfg(auto_framework_filter=False, rerank={"enabled": True, "top_n": 2}),
                  CHUNKS, reranker=fake)
    cands = r.retrieve("csrf token")
    assert fake.questions == ["csrf token"]
    assert [c.chunk.chunk_id for c in cands[:2]] == [second.chunk_id, first.chunk_id]
    assert cands[0].scores["rerank_rank"] == 1 and "bm25_rank" in cands[0].scores
    assert [c.chunk.chunk_id for c in cands[2:]] == [c.chunk.chunk_id for c in plain[2:]]
    assert all("rerank" not in c.scores for c in cands[2:])   # beyond top_n: untouched
