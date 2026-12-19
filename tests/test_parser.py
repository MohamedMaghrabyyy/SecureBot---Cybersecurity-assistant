"""Parser tests: a hand-made fixture, then the M0 exit checks on the real corpus."""

import difflib
import json
import re
from pathlib import Path

import pytest

from securebot.ingest.parser import HEADING_RE, clean_markdown, parse_sheet

ROOT = Path(__file__).parents[1]
CORPUS = ROOT / "corpus" / "cheatsheets"
COMMIT = "ad0e0e691f66a6cfb85f6146ce51174e770ceefc"

FIXTURE = (
    "# Demo Cheat Sheet\r\n"
    "\r\n"
    "[![badge](https://img.shields.io/x.svg)](https://example.com)\r\n"
    "Lead-in text before any subsection.\r\n"
    "\r\n"
    "<!-- a comment\r\nover two lines -->\r\n"
    "## Pros\r\n"
    "\r\n"
    "Use `<img src=x>` and ![diagram](a.png) here.\r\n"
    "\r\n"
    "```https://example.com/inline?x=1```\r\n"
    "\r\n"
    "### Details\r\n"
    "\r\n"
    "##### Body heading\r\n"
    "\r\n"
    "Introduces the code:\r\n"
    "\r\n"
    "```python\r\n"
    "# not a heading\r\n"
    "x = '<!-- kept -->'  \r\n"
    "```\r\n"
    "\r\n"
    "## Pros\r\n"
    "\r\n"
    "| a | b |\r\n"
    "|---|---|\r\n"
    "| 1 | 2 |\r\n"
    "\r\n"
    "- one\r\n"
    "  - nested\r\n"
    "- two\r\n"
    "\r\n"
    "> quoted\r\n"
)


@pytest.fixture
def demo(tmp_path):
    p = tmp_path / "Demo_Cheat_Sheet.md"
    p.write_bytes(FIXTURE.encode("utf-8"))
    return parse_sheet(p, COMMIT)


def test_cleaning(demo):
    t = demo.text
    assert "\r" not in t
    assert "badge" not in t and "diagram" not in t and "a comment" not in t
    assert "`<img src=x>`" in t                  # inline code is never cleaned
    assert "x = '<!-- kept -->'  \n" in t        # code stays byte-exact


def test_sections(demo):
    assert demo.title == "Demo Cheat Sheet"
    assert demo.url == "https://cheatsheetseries.owasp.org/cheatsheets/Demo_Cheat_Sheet.html"
    assert not demo.is_framework
    got = [(s.section_id, s.level, s.path) for s in demo.sections]
    assert got == [
        ("Demo_Cheat_Sheet#demo-cheat-sheet", 1, "Demo Cheat Sheet"),
        ("Demo_Cheat_Sheet#pros", 2, "Demo Cheat Sheet › Pros"),
        ("Demo_Cheat_Sheet#details", 3, "Demo Cheat Sheet › Pros › Details"),
        ("Demo_Cheat_Sheet#pros_1", 2, "Demo Cheat Sheet › Pros"),
    ]
    # sections tile the text with no gaps; each starts at its heading line
    assert demo.sections[0].start_char == 0
    assert demo.sections[-1].end_char == len(demo.text)
    for a, b in zip(demo.sections, demo.sections[1:]):
        assert a.end_char == b.start_char
        assert demo.text[b.start_char:].startswith("#")


def test_inline_triple_backticks_do_not_hide_headings(demo):
    # the ```...``` line in 'Pros' must not swallow the '### Details' heading after it
    assert any(s.heading == "Details" for s in demo.sections)


def test_blocks(demo):
    got = [(b.type, b.section_id.split("#")[1], b.lang) for b in demo.blocks]
    assert got == [
        ("paragraph", "demo-cheat-sheet", None),   # lead-in text belongs to the title section
        ("paragraph", "pros", None),
        ("paragraph", "pros", None),               # the inline-code line
        ("paragraph", "details", None),            # '##### Body heading' is body text
        ("paragraph", "details", None),
        ("code", "details", "python"),
        ("table", "pros_1", None),
        ("list", "pros_1", None),                  # nested list stays one block
        ("blockquote", "pros_1", None),
    ]
    for b in demo.blocks:
        assert demo.text[b.start_char:b.end_char] == b.text
    code = next(b for b in demo.blocks if b.type == "code")
    assert code.text.startswith("```python\n# not a heading") and code.text.endswith("```")


def test_missing_title_is_an_error(tmp_path):
    p = tmp_path / "Bad.md"
    p.write_text("## No title\n\ntext\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_sheet(p, COMMIT)


def test_clean_markdown_collapses_blank_runs():
    assert clean_markdown("a\n\n![x](y)\n\n\nb\n") == "a\n\nb\n"


# ---------- real corpus (M0 acceptance, build-spec.md §7) ----------

needs_corpus = pytest.mark.skipif(not CORPUS.exists(), reason="run `securebot ingest` first")


@pytest.fixture(scope="module")
def corpus():
    paths = sorted(CORPUS.glob("*.md"))
    return {p.stem: (p, parse_sheet(p, COMMIT)) for p in paths}


def _non_ws(s: str) -> int:
    return len(re.sub(r"\s", "", s))


def _is_rule(line: str) -> bool:
    return bool(re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line))


@needs_corpus
def test_counts(corpus):
    sheets = [s for _, s in corpus.values()]
    assert len(sheets) == 144
    # 3,355, not the 3,349 first written in build-spec.md: see the note there (§7)
    assert sum(len(s.sections) for s in sheets) == 3355
    for s in sheets:
        assert [x.level for x in s.sections].count(1) == 1
        assert all(1 <= x.level <= 4 for x in s.sections)
        assert len({x.section_id for x in s.sections}) == len(s.sections)


@needs_corpus
def test_every_seed_section_exists(corpus):
    ids = {x.section_id for _, s in corpus.values() for x in s.sections}
    for name in ("test.jsonl", "dev.jsonl"):
        for line in open(ROOT / "data" / name, encoding="utf-8"):
            row = json.loads(line)
            for sid in row["seed_sections"]:
                assert sid in ids, f"{row['id']}: {sid}"


@needs_corpus
def test_every_code_fence_is_closed(corpus):
    for _, s in corpus.values():
        for b in s.blocks:
            m = re.match(r"\s*(`{3,}|~{3,})", b.text)
            if b.type == "code" and m:
                last = b.text.split("\n")[-1].strip()
                assert "\n" in b.text and last[:3] == m.group(1)[:3] and set(last) == {m.group(1)[0]}, (
                    f"{b.section_id}: unclosed fence"
                )


# Sections whose only content was an image, which cleaning removes.
IMAGE_ONLY_SECTIONS = {
    "Bean_Validation_Cheat_Sheet#typical-validation",
    "Bean_Validation_Cheat_Sheet#bean-validation",
}


@needs_corpus
def test_no_empty_sections_except_parents(corpus):
    for _, s in corpus.values():
        with_blocks = {b.section_id for b in s.blocks}
        for i, x in enumerate(s.sections):
            nxt = s.sections[i + 1] if i + 1 < len(s.sections) else None
            is_parent = nxt is not None and nxt.level > x.level
            if x.section_id not in with_blocks and not is_parent:
                assert x.section_id in IMAGE_ONLY_SECTIONS, f"empty section {x.section_id}"


@needs_corpus
def test_cleaning_removes_only_images_and_comments(corpus):
    strip = re.compile(r"<!--.*?-->|!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>|\[\s*\]\([^)]*\)", re.S | re.I)
    for p, s in corpus.values():
        raw = p.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
        diff = list(difflib.unified_diff(raw, s.text.split("\n"), n=0, lineterm=""))[2:]  # skip ---/+++
        removed = "\n".join(d[1:] for d in diff if d.startswith("-"))
        added = "\n".join(d[1:] for d in diff if d.startswith("+"))
        # what disappeared, minus images/badges/comments, is exactly what remains of those lines
        assert re.sub(r"\s", "", strip.sub("", removed)) == re.sub(r"\s", "", added), s.sheet_id


@needs_corpus
def test_blocks_cover_all_content_and_stay_in_their_section(corpus):
    for _, s in corpus.values():
        covered = bytearray(len(s.text))
        sections = {x.section_id: x for x in s.sections}
        for b in s.blocks:
            sec = sections[b.section_id]
            assert sec.start_char <= b.start_char < b.end_char <= sec.end_char
            assert s.text[b.start_char:b.end_char] == b.text
            covered[b.start_char:b.end_char] = b"\x01" * (b.end_char - b.start_char)
        pos = 0
        for line in s.text.split("\n"):
            start, pos = pos, pos + len(line) + 1
            body = line.rstrip()
            if not body or _is_rule(line) or (HEADING_RE.match(line) and start in
                                               {x.start_char for x in s.sections} | {0}):
                continue
            assert all(covered[start:start + len(body)]), f"{s.sheet_id}: uncovered {body[:60]!r}"


@needs_corpus
def test_ten_longest_sheets(corpus):
    longest = sorted(corpus.values(), key=lambda ps: ps[0].stat().st_size, reverse=True)[:10]
    for p, s in longest:
        assert s.blocks, s.sheet_id
        raw = p.read_text(encoding="utf-8")
        # nested list items never become blocks of their own
        nested = re.findall(r"^ {2,}[-*] \S.*$", raw, re.M)
        tops = {b.text for b in s.blocks}
        for item in nested[:20]:
            assert item.strip() not in tops
        # every Markdown table header row lands in a table block
        for header in re.findall(r"^\|.*\|\s*\n\|[\s:|-]+\|\s*$", raw.replace("\r\n", "\n"), re.M):
            row = header.split("\n")[0].strip()
            assert any(b.type == "table" and row in b.text for b in s.blocks), (s.sheet_id, row[:40])
