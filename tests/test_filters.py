"""Metadata filters and the framework auto-filter. No database: sheet IDs come from the
real framework_sheets.yaml, chunks are toys."""

import pytest
import yaml

from securebot.ingest.parser import framework_sheets
from securebot.retrieve import filters as F
from securebot.retrieve.keyword import KeywordRetriever
from securebot.types import Chunk

ON = {"auto_framework_filter": True}
OFF = {"auto_framework_filter": False}
DJANGO = {"Django_Security_Cheat_Sheet", "Django_REST_Framework_Cheat_Sheet"}


@pytest.mark.parametrize("question,expected", [
    ("How do I enable CSRF protection in Django?", DJANGO),
    ("django rest framework throttling", DJANGO),
    ("Secure cookies in ASP.NET Core", {"DotNet_Security_Cheat_Sheet"}),
    ("XSS in Next.js apps", {"Nextjs_Security_Cheat_Sheet", "React_Security_Cheat_Sheet"}),
    ("Hardening flags for GCC and Clang", {"C-Based_Toolchain_Hardening_Cheat_Sheet"}),
    ("Is eval dangerous in JavaScript?", {"JavaScript_and_TypeScript_Security_Cheat_Sheet"}),
    ("How should I store passwords?", set()),
])
def test_detects_framework_names(question, expected):
    assert F.detect_frameworks(question) == expected


@pytest.mark.parametrize("question", [
    "Is eval dangerous in JavaScript?",       # 'java' inside 'javascript'
    "Reactive streams and backpressure",      # 'react' inside 'reactive'
    "Guardrails for LLM output",              # 'rails' inside 'guardrails'
    "How do I harden a Kubernetes node?",     # bare 'node' is not an alias
])
def test_names_inside_other_words_do_not_match(question):
    assert "Java_Security_Cheat_Sheet" not in F.detect_frameworks(question)
    assert "React_Security_Cheat_Sheet" not in F.detect_frameworks(question)
    assert "Ruby_on_Rails_Cheat_Sheet" not in F.detect_frameworks(question)
    assert "Nodejs_Security_Cheat_Sheet" not in F.detect_frameworks(question)


def test_every_alias_points_at_real_framework_sheets():
    aliases = yaml.safe_load(open(F.ALIAS_FILE, encoding="utf-8"))["aliases"]
    named = {s for sheets in aliases.values() for s in sheets}
    assert named <= framework_sheets()
    assert named == framework_sheets()  # every framework sheet can be unlocked by some name


def test_resolve_adds_the_auto_filter_only_when_on_and_a_framework_is_named():
    q = "CSRF in Django"
    assert F.resolve_filters(q, None, ON) == {"allowed_framework_sheets": sorted(DJANGO)}
    assert F.resolve_filters(q, None, OFF) is None
    assert F.resolve_filters("store passwords", None, ON) is None


def test_caller_choices_win_over_the_auto_filter():
    assert F.resolve_filters("CSRF in Django", {"sheet_ids": ["X"]}, ON) == {"sheet_ids": ["X"]}
    assert F.resolve_filters("CSRF in Django", {"exclude_framework": True}, ON) == \
        {"exclude_framework": True}
    assert F.resolve_filters("CSRF in Django", {"has_code": True}, ON) == \
        {"has_code": True, "allowed_framework_sheets": sorted(DJANGO)}


def chunk(cid, sheet, has_code=False, text="csrf token"):
    return Chunk(chunk_id=cid, strategy="structure", sheet_id=sheet, section_ids=[f"{sheet}#a"],
                 start_char=0, end_char=1, token_count=1, has_code=has_code, prefix="",
                 text=text, parent_chunk_id=None)


CHUNKS = [chunk("g", "Cross-Site_Request_Forgery_Prevention_Cheat_Sheet"),
          chunk("dj", "Django_Security_Cheat_Sheet", has_code=True),
          chunk("lv", "Laravel_Cheat_Sheet"),
          chunk("other", "Session_Management_Cheat_Sheet", has_code=True)]


def test_mask_keeps_general_sheets_and_only_the_named_framework():
    m = F.chunk_mask(CHUNKS, {"allowed_framework_sheets": sorted(DJANGO)})
    assert m.tolist() == [True, True, False, True]


def test_mask_for_the_explicit_filters():
    assert F.chunk_mask(CHUNKS, None) is None
    assert F.chunk_mask(CHUNKS, {"exclude_framework": True}).tolist() == [True, False, False, True]
    assert F.chunk_mask(CHUNKS, {"has_code": True}).tolist() == [False, True, False, True]
    assert F.chunk_mask(CHUNKS, {"sheet_ids": ["Laravel_Cheat_Sheet"]}).tolist() == \
        [False, False, True, False]


def test_bm25_search_cuts_forbidden_chunks_after_ranking():
    cfg = {"bm25": {"k1": 1.2, "b": 0.75, "tokenizer": "plain"}, **ON}
    r = KeywordRetriever(CHUNKS, cfg)
    q = "csrf token in Django"
    unfiltered = [c.chunk_id for c, _ in r.search(q, 10)]
    filtered = [c.chunk_id for c, _ in r.search(q, 10, F.resolve_filters(q, None, cfg))]
    assert "lv" in unfiltered
    assert sorted(filtered) == ["dj", "g", "other"]


def test_keep_allowed_cuts_in_order_and_never_refills():
    from securebot.retrieve.filters import keep_allowed
    from securebot.types import Chunk
    def ch(cid, sheet):
        return Chunk(chunk_id=cid, strategy="structure", sheet_id=sheet, section_ids=[f"{sheet}#a"],
                     text="t", prefix="", start_char=0, end_char=1, token_count=1, has_code=False,
                     parent_chunk_id=None)
    hits = [(ch("a", "S1"), 0.9), (ch("b", "S2"), 0.8), (ch("c", "S1"), 0.7)]
    assert keep_allowed(hits, None) == hits
    assert [c.chunk_id for c, _ in keep_allowed(hits, {"sheet_ids": ["S1"]})] == ["a", "c"]
    assert keep_allowed(hits, {"sheet_ids": ["S3"]}) == []
