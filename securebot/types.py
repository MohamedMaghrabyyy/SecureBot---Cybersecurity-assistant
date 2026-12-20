"""Shared data types (build-spec.md §3). Modules talk to each other only through these."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    section_id: str          # '<sheet_id>#<anchor>'
    sheet_id: str            # file stem, e.g. 'Password_Storage_Cheat_Sheet'
    level: int               # 1..4
    heading: str
    path: str                # 'Password Storage Cheat Sheet › ... › Argon2id'
    anchor: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class Block:
    type: str                # 'paragraph' | 'list' | 'table' | 'code' | 'blockquote'
    text: str
    section_id: str
    start_char: int
    end_char: int
    lang: str | None = None


@dataclass(frozen=True)
class ParsedSheet:
    sheet_id: str
    title: str
    url: str
    is_framework: bool       # True if sheet_id is listed in ingest/framework_sheets.yaml
    text: str                # cleaned full text; offsets index into this
    sections: list[Section]
    blocks: list[Block]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str            # 'C-' + 6 digits, unique per strategy run
    strategy: str            # 'fixed' | 'overlap' | 'structure' | 'hier_child' | 'hier_parent'
    sheet_id: str
    section_ids: list[str]   # sections holding >= 30% of the chunk's characters
    start_char: int
    end_char: int
    token_count: int
    has_code: bool
    prefix: str              # 'Sheet title › Section path'
    text: str
    parent_chunk_id: str | None = None


@dataclass(frozen=True)
class TransformResult:
    query_strings: list[str]       # searched by BM25 (and by dense unless a HyDE passage is set)
    hyde_passage: str | None       # dense embeds this instead (no instruction); never shown


@dataclass
class Candidate:
    chunk: Chunk
    scores: dict[str, float]  # 'bm25_rank', 'dense_rank', 'rrf', 'rerank'


@dataclass
class Citation:
    n: int
    chunk_id: str
    section_id: str
    sheet_title: str
    section_heading: str
    url: str                 # page url + '#' + anchor


@dataclass
class Answer:
    text: str
    refused: bool
    refusal_gate: str | None  # 'retrieval' | 'model' | None
    citations: list[Citation]
    context: list[Candidate]
    query_strings: list[str]
    timings_ms: dict[str, int]
    trace_id: str | None
