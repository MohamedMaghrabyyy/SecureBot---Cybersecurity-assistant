"""Chunker tests: a hand-made sheet with a word-count ruler, then the M2 invariants on the
real corpus with the real bge ruler (marked slow)."""

import re
from pathlib import Path

import pytest

from securebot.chunking.base import chunk_sheets, get_chunker, map_sections
from securebot.chunking.fixed import token_windows
from securebot.config import load_config
from securebot.ingest.parser import parse_sheet

ROOT = Path(__file__).parents[1]
CORPUS = ROOT / "corpus" / "cheatsheets"


class WordCounter:
    """Test ruler: one token per whitespace-separated word."""

    def spans(self, text):
        return [m.span() for m in re.finditer(r"\S+", text)]

    def count(self, text):
        return len(self.spans(text))


PARAMS = {
    "fixed": {"size": 8}, "overlap": {"size": 8, "overlap": 3},
    "structure": {"max_tokens": 20}, "hierarchical": {"child_max": 10, "parent_max": 40},
    "table_max": 30, "min_section_share": 0.3,
}
CFG = {"chunk": PARAMS, "models": {"embedding": "unused"}}

LONG_CODE = " ".join(f"tok{i}" for i in range(25))
ROWS = "\n".join(f"| r{i} | x |" for i in range(10))
PROSE = " ".join(f"Sentence {k} has exactly seven words here." for k in range(6))
FIXTURE = f"""# Demo Sheet

Lead in text here.

## Parent Only

### Code Part

Use this config:

```python
a = 1
b = 2
```

```text
{LONG_CODE}
```

### Table Part

| h1 | h2 |
|----|----|
{ROWS}

### Prose Part

{PROSE}
"""


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    p = tmp_path_factory.mktemp("sheets") / "Demo_Cheat_Sheet.md"
    p.write_text(FIXTURE, encoding="utf-8", newline="\n")
    return parse_sheet(p, "test")


def run(name, sheet):
    return chunk_sheets(get_chunker(name, CFG, WordCounter()), [sheet])


def section_of(sheet, chunk):
    return next(s for s in sheet.sections if s.start_char <= chunk.start_char < s.end_char)


# ---------- shared pieces ----------

def test_token_windows():
    spans = [(i * 2, i * 2 + 1) for i in range(10)]  # ten one-char tokens
    assert token_windows(spans, 4, 4) == [(0, 7), (8, 15), (16, 19)]
    assert token_windows(spans, 4, 2) == [(0, 7), (4, 11), (8, 15), (12, 19)]


def test_map_sections_uses_share_and_falls_back_to_largest(sheet):
    code = next(s for s in sheet.sections if s.heading == "Code Part")
    table = next(s for s in sheet.sections if s.heading == "Table Part")
    # mostly Code Part with a sliver of Table Part
    assert map_sections(sheet, code.start_char, table.start_char + 5, 0.3) == [code.section_id]
    # nothing reaches 90%: the largest share wins
    assert map_sections(sheet, code.start_char, table.end_char, 0.9) in ([code.section_id],
                                                                        [table.section_id])


# ---------- A and B ----------

def test_fixed_windows_tile_the_text(sheet):
    chunks = run("fixed", sheet)
    assert all(c.token_count <= 8 for c in chunks)
    assert chunks[-1].end_char == len(sheet.text.rstrip())
    words = WordCounter().count(sheet.text)
    assert sum(c.token_count for c in chunks) == words  # no overlap, nothing lost
    assert [c.chunk_id for c in chunks][:2] == ["fixed-000001", "fixed-000002"]


def test_overlap_windows_share_tokens(sheet):
    chunks = run("overlap", sheet)
    assert all(c.token_count <= 8 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_char < a.end_char  # consecutive windows overlap


def test_fixed_is_blind_to_code(sheet):
    # the 25-token code block cannot fit in an 8-token window: the baseline splits it
    chunks = run("fixed", sheet)
    code = next(b for b in sheet.blocks if b.type == "code" and "tok0" in b.text)
    assert not any(c.start_char <= code.start_char and code.end_char <= c.end_char for c in chunks)


# ---------- C ----------

def test_structure_never_crosses_a_section(sheet):
    for c in run("structure", sheet):
        s = section_of(sheet, c)
        assert c.end_char <= s.end_char and c.section_ids == [s.section_id]


def test_structure_keeps_code_whole_with_its_intro(sheet):
    chunks = run("structure", sheet)
    for b in (b for b in sheet.blocks if b.type == "code"):
        assert sum(c.start_char <= b.start_char and b.end_char <= c.end_char for c in chunks) == 1
    intro = next(c for c in chunks if "a = 1" in c.text)
    assert "Use this config:" in intro.text
    big = next(c for c in chunks if "tok0" in c.text)
    assert big.token_count > 20 and big.has_code  # oversized code is its own chunk


def test_structure_splits_long_table_by_rows_with_header(sheet):
    tables = [c for c in run("structure", sheet) if "| r" in c.text]
    assert len(tables) > 1
    seen = []
    for c in tables:
        assert "| h1 | h2 |\n|----|----|" in c.text and c.token_count <= 20
        seen += re.findall(r"\| (r\d+) \|", c.text)
    assert seen == [f"r{i}" for i in range(10)]  # every row exactly once, in order


def test_structure_splits_only_long_prose_and_skips_heading_only_sections(sheet):
    chunks = run("structure", sheet)
    prose = [c for c in chunks if "Sentence" in c.text]
    assert len(prose) > 1 and all(c.token_count <= 20 for c in prose)
    assert not any(c.text.strip() == "## Parent Only" for c in chunks)
    assert chunks[0].text.startswith("# Demo Sheet")  # a heading travels with its first block


# ---------- D ----------

def test_hierarchical_children_and_parents(sheet):
    chunks = run("hierarchical", sheet)
    children = [c for c in chunks if c.strategy == "hier_child"]
    parents = {c.chunk_id: c for c in chunks if c.strategy == "hier_parent"}
    assert children and parents
    assert len({(p.start_char, p.end_char) for p in parents.values()}) == len(parents)
    for c in children:
        if c.token_count > 10:
            assert c.has_code or "| h1 |" in c.text  # only code or a table may be oversized
        p = parents[c.parent_chunk_id]
        assert p.start_char <= c.start_char and c.end_char <= p.end_char
    for p in parents.values():
        kids = [c for c in children if c.parent_chunk_id == p.chunk_id]
        assert p.token_count <= 40 or len(kids) == 1


def test_get_chunker_rejects_unknown_names():
    with pytest.raises(ValueError):
        get_chunker("semantic", CFG, WordCounter())


# ---------- real corpus (M2 acceptance, build-spec.md §7) ----------

@pytest.fixture(scope="module")
def corpus_chunks():
    if not CORPUS.exists():
        pytest.skip("run `securebot ingest` first")
    from securebot.chunking.tokens import HFTokenCounter

    cfg = load_config(ROOT / "config.yaml")
    counter = HFTokenCounter(cfg["models"]["embedding"])
    sheets = [parse_sheet(p, cfg["corpus"]["commit"]) for p in sorted(CORPUS.glob("*.md"))]
    out = {name: chunk_sheets(get_chunker(name, cfg, counter), sheets)
           for name in ("fixed", "overlap", "structure", "hierarchical")}
    return cfg["chunk"], sheets, out


def _inside(block, chunks):
    return sum(c.start_char <= block.start_char and block.end_char <= c.end_char for c in chunks)


@pytest.mark.slow
def test_corpus_every_chunk_maps_to_a_section_and_ids_are_unique(corpus_chunks):
    _, _, out = corpus_chunks
    all_ids = [c.chunk_id for chunks in out.values() for c in chunks]
    assert len(all_ids) == len(set(all_ids))
    assert all(c.section_ids for chunks in out.values() for c in chunks)


@pytest.mark.slow
def test_corpus_window_sizes(corpus_chunks):
    params, _, out = corpus_chunks
    # a fresh count of a window's text can differ by a token or two at its edges
    assert all(c.token_count <= params["fixed"]["size"] + 3 for c in out["fixed"])
    assert all(c.token_count <= params["overlap"]["size"] + 3 for c in out["overlap"])


@pytest.mark.slow
def test_corpus_structure_and_children_never_split_code_and_keep_tables(corpus_chunks):
    params, sheets, out = corpus_chunks
    for name, kind, limit in (("structure", "structure", params["structure"]["max_tokens"]),
                              ("hierarchical", "hier_child", params["hierarchical"]["child_max"])):
        by_sheet = {}
        for c in out[name]:
            if c.strategy == kind:
                by_sheet.setdefault(c.sheet_id, []).append(c)
        for s in sheets:
            chunks = by_sheet.get(s.sheet_id, [])
            for b in s.blocks:
                if b.type == "code":
                    assert _inside(b, chunks) == 1, f"{kind}: code split in {b.section_id}"
            for c in chunks:
                if c.token_count > limit:
                    assert c.has_code or "\n|" in "\n" + c.text, f"{kind}: oversized prose {c.chunk_id}"


@pytest.mark.slow
def test_corpus_tables_up_to_table_max_stay_whole(corpus_chunks):
    params, sheets, out = corpus_chunks
    from securebot.chunking.tokens import HFTokenCounter

    counter = HFTokenCounter("BAAI/bge-base-en-v1.5")
    for s in sheets:
        for b in s.blocks:
            if b.type == "table" and counter.count(b.text) <= params["table_max"]:
                for name, kind in (("structure", "structure"), ("hierarchical", "hier_child")):
                    chunks = [c for c in out[name] if c.strategy == kind and c.sheet_id == s.sheet_id]
                    assert _inside(b, chunks) == 1, f"{kind}: table split in {b.section_id}"


@pytest.mark.slow
def test_corpus_parents(corpus_chunks):
    params, _, out = corpus_chunks
    chunks = out["hierarchical"]
    parents = {c.chunk_id: c for c in chunks if c.strategy == "hier_parent"}
    kids: dict[str, int] = {}
    for c in chunks:
        if c.strategy == "hier_child":
            assert c.parent_chunk_id in parents
            kids[c.parent_chunk_id] = kids.get(c.parent_chunk_id, 0) + 1
    for pid, p in parents.items():
        assert p.token_count <= params["hierarchical"]["parent_max"] or kids[pid] == 1
