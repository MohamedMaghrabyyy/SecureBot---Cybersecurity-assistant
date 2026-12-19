"""Cheat-sheet Markdown -> ParsedSheet: cleaned text, section tree and blocks (design.md §3).

markdown-it-py does the tokenizing; everything after that is hand-written.
Offsets (start_char, end_char) always index into ParsedSheet.text, the cleaned text.
"""

import re
from functools import lru_cache
from pathlib import Path

import yaml
from markdown_it import MarkdownIt

from securebot.ingest.slugs import slugify, unique_anchor
from securebot.types import Block, ParsedSheet, Section

SITE = "https://cheatsheetseries.owasp.org/cheatsheets"
FRAMEWORK_LIST = Path(__file__).with_name("framework_sheets.yaml")
PATH_SEP = " › "

# build-spec.md §4: headings are '#'..'####' lines outside code blocks.
HEADING_RE = re.compile(r"^(#{1,4})\s+(.*?)\s*#*$")

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_LINKED_IMAGE_RE = re.compile(r"\[\s*!\[[^\]]*\]\([^)]*\)\s*\]\([^)]*\)")  # badges
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.I)
_INLINE_CODE_RE = re.compile(r"(`+)(.+?)\1", re.S)

_BLOCK_TYPES = {
    "paragraph_open": "paragraph",
    "html_block": "paragraph",  # e.g. <details>; kept as text
    "bullet_list_open": "list",
    "ordered_list_open": "list",
    "table_open": "table",
    "blockquote_open": "blockquote",
    "fence": "code",
    "code_block": "code",
}

_md = MarkdownIt("commonmark").enable("table")


def page_url(sheet_id: str) -> str:
    return f"{SITE}/{sheet_id}.html"


def citation_url(sheet_id: str, anchor: str) -> str:
    return f"{page_url(sheet_id)}#{anchor}"


@lru_cache(maxsize=1)
def framework_sheets() -> frozenset[str]:
    with open(FRAMEWORK_LIST, encoding="utf-8") as f:
        return frozenset(yaml.safe_load(f)["framework_sheets"])


def _code_lines(text: str) -> set[int]:
    """0-based line numbers inside fenced or indented code blocks (CommonMark rules).

    Inline code that opens and closes on one line (```like this```) is not a code block.
    """
    lines = set()
    for tok in _md.parse(text):
        if tok.type in ("fence", "code_block") and tok.map:
            lines.update(range(tok.map[0], tok.map[1]))
    return lines


def _clean_prose(segment: str) -> str:
    """Strip comments, images and badges from non-code text; inline code is left alone."""
    kept: list[str] = []

    def hide(m: re.Match) -> str:
        kept.append(m.group(0))
        return f"\x00{len(kept) - 1}\x00"

    s = _COMMENT_RE.sub("", segment)  # comments first: they may contain backticks
    s = _INLINE_CODE_RE.sub(hide, s)
    s = _LINKED_IMAGE_RE.sub("", s)
    s = _IMAGE_RE.sub("", s)
    s = _IMG_TAG_RE.sub("", s)
    s = re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], s)
    s = "\n".join("" if not line.strip() else line for line in s.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", s)


def clean_markdown(raw: str) -> str:
    """Normalize newlines and clean everything outside code blocks; code stays byte-exact."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    code = _code_lines(text)
    out: list[str] = []
    prose: list[str] = []
    for i, line in enumerate(lines):
        if i in code:
            if prose:
                out.append(_clean_prose("\n".join(prose)))
                prose = []
            out.append(line)
        else:
            prose.append(line)
    if prose:
        out.append(_clean_prose("\n".join(prose)))
    return "\n".join(out).strip("\n") + "\n"


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for m in re.finditer("\n", text):
        starts.append(m.end())
    return starts


def _sections(text: str, sheet_id: str, starts: list[int]) -> list[Section]:
    code = _code_lines(text)
    found = []  # (line_no, level, heading)
    for i, line in enumerate(text.split("\n")):
        if i not in code and (m := HEADING_RE.match(line)):
            found.append((i, len(m.group(1)), m.group(2)))
    seen: dict[str, int] = {}
    chain: dict[int, str] = {}  # level -> heading, for the path
    sections = []
    for k, (line_no, level, heading) in enumerate(found):
        anchor = unique_anchor(slugify(heading), seen)
        chain = {lv: h for lv, h in chain.items() if lv < level}
        chain[level] = heading
        start = 0 if k == 0 else starts[line_no]  # first section also owns any lead-in text
        end = starts[found[k + 1][0]] if k + 1 < len(found) else len(text)
        sections.append(Section(
            section_id=f"{sheet_id}#{anchor}",
            sheet_id=sheet_id,
            level=level,
            heading=heading,
            path=PATH_SEP.join(chain[lv] for lv in sorted(chain)),
            anchor=anchor,
            start_char=start,
            end_char=end,
        ))
    return sections


def section_at(sections: list[Section], pos: int) -> Section:
    """The section whose span holds character `pos`."""
    for s in sections:
        if s.start_char <= pos < s.end_char:
            return s
    if sections and pos == sections[-1].end_char:  # an end offset at the very end of the text
        return sections[-1]
    raise ValueError(f"offset {pos} is outside every section")


_section_at = section_at


def parent_ids(sections: list[Section]) -> list[str | None]:
    """For each section (in document order), the nearest earlier section with a lower level."""
    stack: list[Section] = []
    parents = []
    for s in sections:
        while stack and stack[-1].level >= s.level:
            stack.pop()
        parents.append(stack[-1].section_id if stack else None)
        stack.append(s)
    return parents


def _blocks(text: str, sections: list[Section], starts: list[int]) -> list[Block]:
    section_starts = {starts[0]} | {s.start_char for s in sections}
    blocks = []
    for tok in _md.parse(text):
        btype = _BLOCK_TYPES.get(tok.type)
        if tok.type == "heading_open" and tok.map:
            # '#####'+ (and setext) headings are body text, not sections (build-spec §4)
            line = text[starts[tok.map[0]]:].split("\n", 1)[0]
            if not (starts[tok.map[0]] in section_starts and HEADING_RE.match(line)):
                btype = "paragraph"
        if tok.level != 0 or btype is None or not tok.map:
            continue
        start = starts[tok.map[0]]
        end = starts[tok.map[1]] if tok.map[1] < len(starts) else len(text)
        body = text[start:end].rstrip()
        lang = None
        if tok.type == "fence":
            lang = tok.info.split()[0] if tok.info.strip() else None
        blocks.append(Block(
            type=btype,
            text=body,
            section_id=_section_at(sections, start).section_id,
            start_char=start,
            end_char=start + len(body),
            lang=lang,
        ))
    return blocks


def parse_sheet(path: Path, commit: str) -> ParsedSheet:
    """Parse one cheat sheet. `commit` is the corpus commit the file was read at."""
    path = Path(path)
    sheet_id = path.stem
    text = clean_markdown(path.read_text(encoding="utf-8"))
    starts = _line_starts(text)
    sections = _sections(text, sheet_id, starts)
    if not sections or sections[0].level != 1:
        raise ValueError(f"{path.name} (commit {commit}): must start with a '# ' title")
    return ParsedSheet(
        sheet_id=sheet_id,
        title=sections[0].heading,
        url=page_url(sheet_id),
        is_framework=sheet_id in framework_sheets(),
        text=text,
        sections=sections,
        blocks=_blocks(text, sections, starts),
    )
