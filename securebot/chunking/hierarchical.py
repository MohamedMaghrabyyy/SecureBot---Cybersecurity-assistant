"""Strategy D: hierarchical chunks (design.md §4).

Children are structure-aware packs of <= child_max tokens; search matches children. Each
child's parent is its enclosing '###' (else '##') section with its subsections, which is what
the model reads. A parent over parent_max is replaced by the child plus its neighbouring
children, added one at a time on alternating sides, until the next one would not fit.
"""

from bisect import bisect_left

from securebot.chunking.structure import StructureChunker, Unit
from securebot.ingest.parser import parent_ids, section_at
from securebot.types import Chunk, ParsedSheet, Section


def anchor_span(sheet: ParsedSheet, section: Section) -> tuple[int, int]:
    """Span of the parent section for a child in `section`: the nearest of self/ancestors at
    level 3 or 2, including its subsections. The title section (level 1) covers only its own
    lead-in text."""
    by_id = {s.section_id: s for s in sheet.sections}
    parents = dict(zip((s.section_id for s in sheet.sections), parent_ids(sheet.sections)))
    node = section
    while node.level > 3:
        up = parents[node.section_id]
        if up is None:
            break
        node = by_id[up]
    if node.level == 1:
        return node.start_char, node.end_char
    later = [s for s in sheet.sections
             if s.start_char > node.start_char and s.level <= node.level]
    return node.start_char, (later[0].start_char if later else len(sheet.text))


class HierarchicalChunker(StructureChunker):
    name = "hierarchical"

    def chunk(self, sheet: ParsedSheet) -> list[Chunk]:
        p = self.params["hierarchical"]
        children = self.pieces(sheet, p["child_max"])
        text = sheet.text
        # token start offsets of the whole sheet: counting a span is then a binary search
        self._starts = [s for s, _ in self.counter.spans(text)]
        parent_of: list[tuple[int, int]] = []
        fits: dict[tuple[int, int], bool] = {}
        for i, child in enumerate(children):
            start, end = anchor_span(sheet, section_at(sheet.sections, child.start))
            if (start, end) not in fits:
                fits[(start, end)] = self.counter.count(text[start:end]) <= p["parent_max"]
            if not fits[(start, end)]:
                start, end = self._window(children, i, start, end, text, p["parent_max"])
            parent_of.append((start, end))

        parents: dict[tuple[int, int], Chunk] = {}
        for span in parent_of:  # one parent chunk per distinct span
            if span not in parents:
                parents[span] = self.make(sheet, "hier_parent", *span)
        out = [self.make(sheet, "hier_child", c.start, c.end, c.text,
                         parent=parents[span].chunk_id)
               for c, span in zip(children, parent_of)]
        return out + list(parents.values())

    def _tokens(self, s: int, e: int) -> int:
        return bisect_left(self._starts, e) - bisect_left(self._starts, s)

    def _window(self, children: list[Unit], i: int, start: int, end: int, text: str,
                cap: int) -> tuple[int, int]:
        """The child plus neighbours inside [start, end), grown alternately left and right."""
        inside = [k for k, c in enumerate(children) if start <= c.start and c.end <= end]
        lo = hi = inside.index(i)
        grew = True
        while grew:
            grew = False
            if hi + 1 < len(inside) and self._tokens(
                    children[inside[lo]].start, children[inside[hi + 1]].end) <= cap:
                hi, grew = hi + 1, True
            if lo > 0 and self._tokens(
                    children[inside[lo - 1]].start, children[inside[hi]].end) <= cap:
                lo, grew = lo - 1, True
        # the fast count can differ from a fresh count by a token at the edges: confirm
        while hi > lo and self.counter.count(
                text[children[inside[lo]].start:children[inside[hi]].end]) > cap:
            if hi - inside.index(i) >= inside.index(i) - lo:
                hi -= 1
            else:
                lo += 1
        return children[inside[lo]].start, children[inside[hi]].end
