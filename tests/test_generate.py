"""Answer generation (M6) with a fake retriever and a fake LLM: never a real call."""

from types import SimpleNamespace

from securebot.generate import Answerer, format_context
from securebot.generate.postcheck import (CODE_NOTE, REFUSAL, check_code, is_refusal,
                                          map_citations)
from securebot.generate.sections import SectionInfo, main_section
from securebot.types import Candidate, Chunk, TransformResult

URL = "https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html"
SECTIONS = {
    "PS#argon2id": SectionInfo("PS#argon2id", "Password Storage Cheat Sheet", "Argon2id",
                               "Password Storage Cheat Sheet › Argon2id", URL + "#argon2id",
                               0, 100),
    "PS#bcrypt": SectionInfo("PS#bcrypt", "Password Storage Cheat Sheet", "bcrypt",
                             "Password Storage Cheat Sheet › bcrypt", URL + "#bcrypt",
                             100, 300),
}


def chunk(cid, sids, start, end, text):
    return Chunk(chunk_id=cid, strategy="overlap", sheet_id="PS", section_ids=sids,
                 start_char=start, end_char=end, token_count=10, has_code="```" in text,
                 prefix="", text=text, parent_chunk_id=None)


C1 = chunk("overlap-000001", ["PS#argon2id"], 0, 90, "Use Argon2id with m=19 MiB.")
C2 = chunk("overlap-000002", ["PS#argon2id", "PS#bcrypt"], 60, 260,
           "bcrypt has a 72-byte limit.\n```python\nbcrypt.hashpw(pw,  bcrypt.gensalt())\n```")
CONTEXT = [Candidate(C1, {}), Candidate(C2, {})]


def test_main_section_is_the_one_holding_most_of_the_chunk():
    assert main_section(C2, SECTIONS).section_id == "PS#bcrypt"   # 160 of 200 chars


def test_context_labels():
    text = format_context(CONTEXT, SECTIONS)
    assert text.startswith("[1] Password Storage Cheat Sheet › Argon2id\nUse Argon2id")
    assert "\n\n[2] Password Storage Cheat Sheet › bcrypt\n" in text


def test_citations_map_to_sections_and_bad_markers_are_dropped():
    text, cits, bad = map_citations("Use Argon2id [1][3]. Limit is 72 bytes [2][1].",
                                    CONTEXT, SECTIONS)
    assert text == "Use Argon2id [1]. Limit is 72 bytes [2][1]."
    assert bad == [3]
    assert [(c.n, c.section_id, c.url) for c in cits] == [
        (1, "PS#argon2id", URL + "#argon2id"), (2, "PS#bcrypt", URL + "#bcrypt")]


def test_code_check_keeps_copied_code_and_removes_invented_code():
    ok = "Hash it:\n```python\nbcrypt.hashpw(pw, bcrypt.gensalt())\n```"
    assert check_code(ok, [C2.text]) == (ok, 0)        # whitespace differences are fine
    made_up = "Do:\n```python\nmd5(pw)\n```\nDone."
    assert check_code(made_up, [C2.text]) == (f"Do:\n{CODE_NOTE}\nDone.", 1)


def test_refusal_string_exact_with_either_apostrophe():
    assert is_refusal(REFUSAL + "\n")
    assert is_refusal(REFUSAL.replace("'", "\u2019"))
    assert not is_refusal(REFUSAL + " But here is a tip.")


class FakeRetriever:
    def __init__(self, cands):
        self.cands, self.parents = cands, {}
        self.last_transform = TransformResult(["q"], "a passage")
        self.last_timings = {"transform": 1, "retrieve": 2, "rerank": 3}

    def retrieve(self, question, filters=None):
        return self.cands


class Delta:
    type = "response.output_text.delta"

    def __init__(self, text):
        self.delta = text


class FakeClient:
    def __init__(self, pieces):
        self.pieces, self.calls = pieces, []
        self.responses = self

    def create(self, *, model, instructions, input, stream):
        self.calls.append(input)
        return iter([SimpleNamespace(type="response.created")] + [Delta(p) for p in self.pieces])


CFG = {"models": {"generator": "gpt-test"}, "prompts": {"answer": "answer_v1"},
       "context_token_budget": 4000, "chunking": "overlap"}


def make(pieces, tmp_path, cands=CONTEXT):
    client = FakeClient(pieces)
    return Answerer(CFG, FakeRetriever(cands), SECTIONS, client, cache_dir=tmp_path), client


def test_stream_sends_sources_then_deltas_then_the_checked_answer(tmp_path):
    a, client = make(["Use Argon2id ", "[1]. Bad [9]."], tmp_path)
    events = list(a.stream("How to store passwords?"))
    assert [e["type"] for e in events] == ["sources", "delta", "delta", "done"]
    assert events[0]["query_strings"] == ["q"]           # the HyDE passage is not shown
    assert [s["n"] for s in events[0]["sources"]] == [1, 2]
    ans = events[-1]["answer"]
    assert ans.text == "Use Argon2id [1]. Bad ." and not ans.refused
    assert [c.n for c in ans.citations] == [1]
    assert {"transform", "retrieve", "rerank", "generate"} <= set(ans.timings_ms)
    assert "Question: How to store passwords?" in client.calls[0]
    assert "[1] Password Storage Cheat Sheet › Argon2id" in client.calls[0]


def test_second_identical_question_reads_the_cache(tmp_path):
    a, client = make(["Use Argon2id [1]."], tmp_path)
    first = a.answer("q1")
    second = a.answer("q1")
    assert len(client.calls) == 1 and first.text == second.text


def test_model_gate_refusal(tmp_path):
    a, _ = make([REFUSAL], tmp_path)
    ans = a.answer("How do I configure AWS WAF?")
    assert ans.refused and ans.refusal_gate == "model" and ans.citations == []


def test_retrieval_gate_when_no_chunk_reaches_the_context(tmp_path):
    a, client = make(["unused"], tmp_path, cands=[])
    ans = a.answer("q")
    assert ans.refused and ans.refusal_gate == "retrieval" and client.calls == []
