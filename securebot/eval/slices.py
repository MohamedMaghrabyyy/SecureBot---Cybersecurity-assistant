"""Section slices: which sections a relevant chunk really gives evidence for (design.md §9.2).

The judge labels whole chunks, but a fixed window (A, B) or a hierarchical parent (D) can
span several sections. Crediting every section of a relevant chunk would let unrelated
neighbours ("riders") into the pool, and the 30% share rule would hide relevant sections
that hold only a small part of a chunk. So when a relevant chunk spans several sections,
each section's own slice of the chunk is judged too, and a section counts only if its
slice is relevant. A chunk inside one section (every C chunk and D child) needs no slices:
its own label decides for its section.

Labels are keyed by text hash, so a slice is labelled exactly like a chunk.
"""

from collections.abc import Mapping

from securebot.eval.ranking_metrics import SectionSpans
from securebot.eval.relevance_judge import chunk_hash
from securebot.types import Chunk


class MissingLabelError(RuntimeError):
    """A chunk or slice that the scoring needs has no label yet (judge it first)."""


def section_slices(chunk: Chunk, spans: SectionSpans) -> list[tuple[str, str]]:
    """(section_id, text) for every section the chunk overlaps by a non-blank slice, in text
    order. A chunk with one such section returns its whole text for that section."""
    parts = []
    for sid, start, end in spans.get(chunk.sheet_id, []):
        lo, hi = max(chunk.start_char, start), min(chunk.end_char, end)
        if hi > lo:
            parts.append((sid, lo, hi))
    if len(parts) > 1:
        if len(chunk.text) != chunk.end_char - chunk.start_char:
            raise ValueError(f"{chunk.chunk_id}: text is not its span, cannot slice it")
        sliced = [(sid, chunk.text[lo - chunk.start_char:hi - chunk.start_char])
                  for sid, lo, hi in parts]
        parts = [(sid, t) for sid, t in sliced if t.strip()]
        if len(parts) > 1:
            return parts
    if not parts:  # no span overlap (should not happen): fall back to the stored sections
        return [(sid, chunk.text) for sid in chunk.section_ids[:1]]
    return [(parts[0][0], chunk.text)]


def slices_to_judge(chunk: Chunk, spans: SectionSpans) -> list[str]:
    """Slice texts that need their own label once the chunk is judged relevant."""
    s = section_slices(chunk, spans)
    return [t for _, t in s] if len(s) > 1 else []


def credited_sections(chunk: Chunk, spans: SectionSpans, labels: Mapping[str, bool]) -> set[str]:
    """Sections this chunk gives relevant evidence for: none if the chunk is not relevant;
    its one section if it lies in one; else the sections whose slice is relevant."""
    def label(text: str) -> bool:
        v = labels.get(chunk_hash(text))
        if v is None:
            raise MissingLabelError(f"{chunk.chunk_id}: unlabelled chunk or slice")
        return v

    if not label(chunk.text):
        return set()
    s = section_slices(chunk, spans)
    if len(s) == 1:
        return {s[0][0]}
    return {sid for sid, text in s if label(text)}
