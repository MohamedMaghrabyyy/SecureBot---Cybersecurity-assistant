"""Eval runner with fakes: a fixed retriever, the real RelevanceJudge over a fake OpenAI
client (no API calls) and an in-memory label store. Metrics are checked by hand."""

import json
from types import SimpleNamespace

import pytest

from securebot.eval import run as R
from securebot.eval.relevance_judge import RelevanceJudge, chunk_hash
from securebot.retrieve.context import chunk_tokens
from securebot.types import Candidate, Chunk

# Sheet S: sections a [0,100), b [100,200), c [200,300), d [300,400)
SPANS = {"S": [("S#a", 0, 100), ("S#b", 100, 200), ("S#c", 200, 300), ("S#d", 300, 400)]}


def chunk(cid, text, section, start, end):
    return Chunk(chunk_id=cid, strategy="structure", sheet_id="S", section_ids=[section],
                 start_char=start, end_char=end, token_count=1, has_code=False, prefix="",
                 text=text, parent_chunk_id=None)


C1 = chunk("c1", "REL argon2id" + " a" * 20, "S#a", 0, 100)      # relevant
C2 = chunk("c2", "password length" + " a" * 20, "S#b", 150, 210)  # not relevant; 10 chars of S#c
C3 = chunk("c3", "REL salting" + " a" * 20, "S#c", 200, 300)      # relevant, ranked 3rd
C4 = chunk("c4", "REL pepper" + " a" * 20, "S#d", 300, 400)       # found only by "another run"


class FakeClient:
    """Replies RELEVANT when the passage starts with REL."""
    def __init__(self):
        self.calls = []
        self.responses = self

    def create(self, *, model, input):
        self.calls.append(input)
        passage = input.split("Passage:\n", 1)[1]
        return SimpleNamespace(output_text="RELEVANT" if passage.startswith("REL") else "NOT_RELEVANT")


class DictStore:
    def __init__(self):
        self.d = {}

    def get(self, *key):
        return self.d.get(key)

    def put(self, *args):
        self.d.setdefault(args[:4], args[4])

    def relevant_hashes(self, qid, pv, model):
        return {h for (q, h, p, m), rel in self.d.items() if (q, p, m) == (qid, pv, model) and rel}

    def labels(self, qid, pv, model):
        return {h: rel for (q, h, p, m), rel in self.d.items() if (q, p, m) == (qid, pv, model)}


class FixedRetriever:
    parents: dict = {}

    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question, filters=None):
        return [Candidate(c, {"bm25_rank": i}) for i, c in enumerate(self.chunks, 1)]


ROWS = [
    {"id": "d001", "type": "direct", "answerable": True, "question": "How to store passwords?",
     "reference_answer": "Argon2id with a salt.", "seed_sections": ["S#a"], "seed_paths": ["x"]},
    {"id": "d013", "type": "unanswerable", "answerable": False, "question": "Snort rules?",
     "reference_answer": None, "seed_sections": [], "seed_paths": []},
]


def cfg(budget):
    return {"run": {"name": "s1-toy", "step": 1, "mode": "retrieval"},
            "context_token_budget": budget, "eval": {"judge_workers": 4},
            "corpus": {"commit": "abc"}, "auto_framework_filter": False,
            "models": {"judge": "judge-model"}, "prompts": {"relevance_judge": "relevance_judge_v1"}}


@pytest.fixture
def setup(tmp_path):
    client, store = FakeClient(), DictStore()
    judge = RelevanceJudge(client, store, cfg(0))
    index = R.ChunkIndex.from_chunks([C1, C2, C3, C4])
    # budget: C1 fits, C2 crosses it (goes in whole), C3 is left out
    budget = chunk_tokens(C1) + 1
    def run(**kw):
        return R.run_experiment("dev", cfg(budget), ROWS, FixedRetriever([C1, C2, C3]), judge,
                                store, index, SPANS, results_dir=tmp_path, **kw)
    return SimpleNamespace(client=client, store=store, judge=judge, index=index, run=run,
                           path=tmp_path / "dev" / "s1-toy.json")


def test_scores_match_hand_computed_values(setup):
    result = setup.run()
    q = result["per_question"][0]
    assert q["context_chunk_ids"] == ["c1", "c2"]
    s = q["scores"]
    # pool = {S#a, S#c} (c1, c3 judged relevant); context holds S#a, S#b
    assert s["recall@budget"] == pytest.approx(1 / 2)
    assert s["rr"] == pytest.approx(1.0)                       # ranked: a, b, c
    assert s["ap@10"] == pytest.approx((1 / 1 + 2 / 3) / 2)
    # c2 touches 10 chars of S#c but is not relevant, so it credits nothing
    assert s["credited_sections"] == ["S#a"] and s["below_share_sections"] == []
    assert s["seed_recall"] == 1.0                             # seed S#a is in the context
    assert result["metrics"]["seed_recall"] == 1.0
    m = result["metrics"]
    assert (m["recall@budget"], m["mrr"], m["n_answerable"], m["n_questions"]) == (0.5, 1.0, 1, 2)
    assert m["by_type"]["direct"]["n"] == 1 and "unanswerable" not in m["by_type"]


def test_judges_top_ranked_and_context_chunks_once_each_and_skips_unanswerable(setup):
    setup.run()
    assert len(setup.client.calls) == 3                        # c1, c2, c3 for d001; none for d013
    assert all("How to store passwords?" in c for c in setup.client.calls)


def test_second_run_uses_the_cache(setup):
    setup.run()
    setup.run(force=True)
    assert len(setup.client.calls) == 3


def test_results_file_is_written_and_not_overwritten(setup):
    result = setup.run()
    saved = json.loads(setup.path.read_text(encoding="utf-8"))
    assert saved["metrics"] == result["metrics"]
    assert saved["config"]["run"]["name"] == "s1-toy" and saved["judge"]["model"] == "judge-model"
    with pytest.raises(R.ResultExistsError):
        setup.run()


def test_rescore_uses_the_grown_pool_without_new_calls(setup):
    setup.run()
    # another run found S#d relevant for d001: the pool grows to {a, c, d}
    setup.store.put("d001", chunk_hash(C4.text), "relevance_judge_v1", "judge-model", True)
    calls = len(setup.client.calls)
    result = R.rescore(setup.path, setup.judge, setup.store, setup.index, SPANS)
    assert result["per_question"][0]["scores"]["recall@budget"] == pytest.approx(1 / 3)
    assert len(setup.client.calls) == calls
    assert "rescored_at" in json.loads(setup.path.read_text(encoding="utf-8"))


def test_rescore_refuses_a_changed_chunk(setup):
    setup.run()
    changed = R.ChunkIndex.from_chunks([chunk("c1", "new text", "S#a", 0, 100), C2, C3, C4])
    with pytest.raises(RuntimeError, match="changed"):
        R.rescore(setup.path, setup.judge, setup.store, changed, SPANS)


def test_rescore_refuses_another_judge(setup):
    setup.run()
    setup.judge.model = "other-model"
    with pytest.raises(ValueError, match="judged with"):
        R.rescore(setup.path, setup.judge, setup.store, setup.index, SPANS)


def test_end_to_end_mode_is_not_built_yet(setup):
    c = cfg(100)
    c["run"]["mode"] = "end_to_end"
    with pytest.raises(NotImplementedError, match="M6"):
        R.run_experiment("dev", c, ROWS, FixedRetriever([C1]), setup.judge, setup.store,
                         setup.index, SPANS)


def test_save_eval_run_writes_one_row():
    import psycopg

    from securebot.index import db
    try:
        conn = db.connect()
    except (psycopg.OperationalError, RuntimeError):
        pytest.skip("Postgres not reachable (docker compose up -d)")
    result = {"git_sha": "x", "dataset": "__test__", "config": {"run": {"name": "s1-toy"}},
              "metrics": {"mrr": 1.0}, "per_question": []}
    try:
        R.save_eval_run(conn, result)
        row = conn.execute("SELECT config->'run'->>'name', metrics->>'mrr' FROM eval_runs"
                           " WHERE dataset = '__test__'").fetchone()
        assert row == ("s1-toy", "1.0")
    finally:
        conn.execute("DELETE FROM eval_runs WHERE dataset = '__test__'")
        conn.commit()
        conn.close()


# A fixed window over a sheet whose text matches the offsets: W spans S#a [0,100) by 70
# chars and S#b [100,200) by 30. Only S#a's slice is relevant (it starts with REL), so S#b is
# a rider: judged, not pooled, not credited.
TEXT_A = "REL argon2id hashing " + "a" * 79          # 100 chars
TEXT_B = "unrelated neighbour " + "b" * 80          # 100 chars
W = Chunk(chunk_id="w1", strategy="fixed", sheet_id="S", section_ids=["S#a"], start_char=30,
          end_char=130, token_count=1, has_code=False, prefix="",
          text=(TEXT_A + TEXT_B)[30:130], parent_chunk_id=None)
W = Chunk(**{**W.__dict__, "text": "REL " + W.text[4:]})  # the window itself reads relevant
SLICE_A = W.text[:70]


def test_window_slices_keep_riders_out_of_the_pool(tmp_path):
    client, store = FakeClient(), DictStore()
    judge = RelevanceJudge(client, store, cfg(0))
    index = R.ChunkIndex.from_chunks([W])
    result = R.run_experiment("dev", cfg(10_000), ROWS[:1], FixedRetriever([W]), judge, store,
                              index, SPANS, results_dir=tmp_path)
    assert len(client.calls) == 3                 # the window, then its two slices
    s = result["per_question"][0]["scores"]
    assert SLICE_A.startswith("REL")
    assert s["pool_size"] == 1 and s["credited_sections"] == ["S#a"]
    assert s["recall@budget"] == 1.0


def test_label_run_backfills_slices_before_a_rescore(tmp_path):
    client, store = FakeClient(), DictStore()
    judge = RelevanceJudge(client, store, cfg(0))
    index = R.ChunkIndex.from_chunks([W])
    R.run_experiment("dev", cfg(10_000), ROWS[:1], FixedRetriever([W]), judge, store, index,
                     SPANS, results_dir=tmp_path)
    path = tmp_path / "dev" / "s1-toy.json"
    for key in [k for k in store.d if k[1] != R.chunk_hash(W.text)]:
        del store.d[key]                          # as if the run predates slice labels
    from securebot.eval.slices import MissingLabelError
    with pytest.raises(MissingLabelError):
        R.rescore(path, judge, store, index, SPANS)
    R.label_run(path, judge, ROWS, index, SPANS, workers=2)
    assert R.rescore(path, judge, store, index, SPANS)["per_question"][0]["scores"]["pool_size"] == 1


def test_rescore_fills_seed_sections_for_older_runs(setup):
    setup.run()
    saved = json.loads(setup.path.read_text(encoding="utf-8"))
    for r in saved["per_question"]:
        del r["seed_sections"]                    # as saved before seed recall existed
    setup.path.write_text(json.dumps(saved), encoding="utf-8")
    rows = [{**ROWS[0], "seed_sections": ["S#d"]}, ROWS[1]]   # S#d is not in the context
    result = R.rescore(setup.path, setup.judge, setup.store, setup.index, SPANS, rows=rows)
    assert result["per_question"][0]["scores"]["seed_recall"] == 0.0
