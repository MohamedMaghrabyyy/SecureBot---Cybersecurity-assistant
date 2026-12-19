"""Chunker interface and the pieces every strategy shares (design.md §4)."""

from collections import defaultdict
from typing import Any

from securebot.chunking.tokens import HFTokenCounter, TokenCounter
from securebot.ingest.parser import section_at
from securebot.types import Chunk, ParsedSheet

STRATEGIES = ("fixed", "overlap", "structure", "hierarchical")
# DB `strategy` values each chunker writes
DB_STRATEGIES = {"fixed": ["fixed"], "overlap": ["overlap"], "structure": ["structure"],
                 "hierarchical": ["hier_child", "hier_parent"]}


def map_sections(sheet: ParsedSheet, start: int, end: int, min_share: float) -> list[str]:
    """Sections holding >= min_share of the chunk's characters, in document order.
    If none reaches it (a chunk spread thin over many short sections), the largest one."""
    length = max(end - start, 1)
    shares = []
    for s in sheet.sections:
        overlap = min(end, s.end_char) - max(start, s.start_char)
        if overlap > 0:
            shares.append((s.section_id, overlap / length))
    chosen = [sid for sid, share in shares if share >= min_share]
    return chosen or [max(shares, key=lambda x: x[1])[0]]


class Chunker:
    """Subclasses implement chunk(sheet). One instance numbers chunk IDs for one run, so
    chunking the sheets in the same order always gives the same IDs."""

    name = "base"

    def __init__(self, params: dict[str, Any], counter: TokenCounter):
        self.params = params
        self.counter = counter
        self.min_share = params["min_section_share"]
        self._n: dict[str, int] = defaultdict(int)

    def chunk(self, sheet: ParsedSheet) -> list[Chunk]:
        raise NotImplementedError

    def new_id(self, strategy: str) -> str:
        self._n[strategy] += 1
        return f"{strategy}-{self._n[strategy]:06d}"

    def has_code(self, sheet: ParsedSheet, start: int, end: int) -> bool:
        return any(b.type == "code" and b.start_char < end and start < b.end_char
                   for b in sheet.blocks)

    def make(self, sheet: ParsedSheet, strategy: str, start: int, end: int,
             text: str | None = None, parent: str | None = None,
             chunk_id: str | None = None) -> Chunk:
        """Build a Chunk for sheet.text[start:end]; `text` overrides it (split table pieces)."""
        body = sheet.text[start:end] if text is None else text
        return Chunk(
            chunk_id=chunk_id or self.new_id(strategy),
            strategy=strategy,
            sheet_id=sheet.sheet_id,
            section_ids=map_sections(sheet, start, end, self.min_share),
            start_char=start,
            end_char=end,
            token_count=self.counter.count(body),
            has_code=self.has_code(sheet, start, end),
            prefix=section_at(sheet.sections, start).path,
            text=body,
            parent_chunk_id=parent,
        )


def get_chunker(name: str, cfg: dict[str, Any], counter: TokenCounter | None = None) -> Chunker:
    from securebot.chunking.fixed import FixedChunker, OverlapChunker
    from securebot.chunking.hierarchical import HierarchicalChunker
    from securebot.chunking.structure import StructureChunker

    classes = {"fixed": FixedChunker, "overlap": OverlapChunker,
               "structure": StructureChunker, "hierarchical": HierarchicalChunker}
    if name not in classes:
        raise ValueError(f"unknown chunking strategy {name!r}; expected one of {STRATEGIES}")
    counter = counter or HFTokenCounter(cfg["models"]["embedding"])
    return classes[name](cfg["chunk"], counter)


def chunk_sheets(chunker: Chunker, sheets: list[ParsedSheet]) -> list[Chunk]:
    return [c for sheet in sheets for c in chunker.chunk(sheet)]
