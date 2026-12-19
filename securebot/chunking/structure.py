"""Strategy C: structure-aware chunks (design.md §4).

Rules: split at section boundaries; pack whole blocks up to max_tokens; never split a code
block (an oversized one becomes its own chunk); keep the sentence introducing a code block
with it; keep a table up to table_max whole, split longer tables by rows with the header
repeated; split only over-long prose (paragraphs, lists, quotes) by lines, then sentences.
Strategy D reuses all of this for its children.
"""

import re
from dataclasses import dataclass

from securebot.chunking.base import Chunker
from securebot.chunking.tokens import TokenCounter
from securebot.types import Chunk, ParsedSheet, Section

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Unit:
    """A piece that is never cut further: a heading, a block, or part of a long block."""
    start: int
    end: int
    kind: str                 # 'heading' | 'code' | 'table' | 'prose'
    text: str | None = None   # set only for table pieces with the header repeated

    def body(self, sheet_text: str) -> str:
        return self.text if self.text is not None else sheet_text[self.start:self.end]


def _pack(pieces: list[tuple[int, int]], text: str, max_tokens: int,
          counter: TokenCounter) -> list[tuple[int, int]]:
    """Greedily join consecutive (start, end) pieces while the joined span fits."""
    out: list[tuple[int, int]] = []
    for s, e in pieces:
        if out and counter.count(text[out[-1][0]:e]) <= max_tokens:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def split_prose(text: str, start: int, end: int, max_tokens: int,
                counter: TokenCounter) -> list[tuple[int, int]]:
    """Split text[start:end] into spans that fit: by lines, then sentences, then tokens."""
    if counter.count(text[start:end]) <= max_tokens:
        return [(start, end)]
    pieces: list[tuple[int, int]] = []
    pos = start
    for line in text[start:end].split("\n"):
        s, e = pos, pos + len(line)
        pos = e + 1
        if not line.strip():
            continue
        if counter.count(line) <= max_tokens:
            pieces.append((s, e))
            continue
        cuts = [s] + [s + m.end() for m in _SENTENCE_END.finditer(line)] + [e]
        for a, b in zip(cuts, cuts[1:]):
            if counter.count(text[a:b]) <= max_tokens:
                pieces.append((a, b))
            else:  # one huge sentence: hard token windows
                spans = counter.spans(text[a:b])
                for i in range(0, len(spans), max_tokens):
                    part = spans[i:i + max_tokens]
                    pieces.append((a + part[0][0], a + part[-1][1]))
    return _pack(pieces, text, max_tokens, counter)


def _table_units(text: str, start: int, end: int, max_tokens: int,
                 counter: TokenCounter) -> list[Unit]:
    """Split a long Markdown table by rows; every piece repeats the header and separator."""
    lines = text[start:end].split("\n")
    header = "\n".join(lines[:2])
    units: list[Unit] = []
    pos = start + len(lines[0]) + 1 + len(lines[1]) + 1
    rows: list[tuple[int, int]] = []
    for line in lines[2:]:
        rows.append((pos, pos + len(line)))
        pos += len(line) + 1
    group: list[tuple[int, int]] = []

    def flush():
        if group:
            body = header + "\n" + text[group[0][0]:group[-1][1]]
            units.append(Unit(group[0][0], group[-1][1], "table", body))

    for row in rows:
        candidate = header + "\n" + text[(group or [row])[0][0]:row[1]]
        if group and counter.count(candidate) > max_tokens:
            flush()
            group = []
        group.append(row)
    flush()
    return units


def section_units(sheet: ParsedSheet, section: Section, max_tokens: int, table_max: int,
                  counter: TokenCounter) -> list[Unit]:
    """The units of one section, in order. A heading-only section has none."""
    text = sheet.text
    line_end = text.find("\n", section.start_char)
    heading = Unit(section.start_char, line_end if line_end != -1 else section.end_char, "heading")
    blocks = [b for b in sheet.blocks if b.section_id == section.section_id]
    units: list[Unit] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if b.type == "code":
            units.append(Unit(b.start_char, b.end_char, "code"))
        elif b.type == "table":
            if counter.count(b.text) <= table_max:
                units.append(Unit(b.start_char, b.end_char, "table"))
            else:
                units.extend(_table_units(text, b.start_char, b.end_char, max_tokens, counter))
        elif b.type == "paragraph" and nxt is not None and nxt.type == "code" \
                and b.text.rstrip().endswith(":"):
            # the sentence introducing a code block stays with it
            intro_start = b.start_char
            if counter.count(text[intro_start:nxt.end_char]) > max_tokens:
                cuts = [b.start_char + m.end() for m in _SENTENCE_END.finditer(b.text)]
                if cuts:
                    intro_start = cuts[-1]  # only the last sentence travels with the code
                    for s, e in split_prose(text, b.start_char, intro_start, max_tokens, counter):
                        units.append(Unit(s, e, "prose"))
            units.append(Unit(intro_start, nxt.end_char, "code"))
            i += 1  # the code block is consumed
        else:
            for s, e in split_prose(text, b.start_char, b.end_char, max_tokens, counter):
                units.append(Unit(s, e, "prose"))
        i += 1
    if not units:
        return []  # heading-only parent section: its heading lives on in children's prefixes
    first = units[0]  # the heading travels with the first unit after it
    if first.kind == "prose" and counter.count(text[heading.start:first.end]) > max_tokens:
        # re-split so the heading joins as many leading lines as fit
        spans = split_prose(text, heading.start, first.end, max_tokens, counter)
        return [Unit(s, e, "prose") for s, e in spans] + units[1:]
    merged_text = None if first.text is None else text[heading.start:heading.end] + "\n\n" + first.text
    units[0] = Unit(heading.start, first.end, first.kind, merged_text)
    return units


def pack_units(units: list[Unit], sheet_text: str, max_tokens: int,
               counter: TokenCounter) -> list[Unit]:
    """Join consecutive units into chunks up to max_tokens. Code, tables and table pieces are
    never cut; one that is too big on its own becomes its own chunk."""
    out: list[Unit] = []
    for u in units:
        prev = out[-1] if out else None
        if (prev is not None and prev.text is None and u.text is None
                and counter.count(sheet_text[prev.start:u.end]) <= max_tokens):
            out[-1] = Unit(prev.start, u.end, "group")
        else:
            out.append(u)
    return out


class StructureChunker(Chunker):
    name = "structure"

    def pieces(self, sheet: ParsedSheet, max_tokens: int) -> list[Unit]:
        table_max = self.params["table_max"]
        out: list[Unit] = []
        for section in sheet.sections:  # never pack across a section boundary
            units = section_units(sheet, section, max_tokens, table_max, self.counter)
            out.extend(pack_units(units, sheet.text, max_tokens, self.counter))
        return out

    def chunk(self, sheet: ParsedSheet) -> list[Chunk]:
        max_tokens = self.params["structure"]["max_tokens"]
        return [self.make(sheet, self.name, u.start, u.end, u.text)
                for u in self.pieces(sheet, max_tokens)]
