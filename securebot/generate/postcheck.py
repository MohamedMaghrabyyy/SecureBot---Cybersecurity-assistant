"""Post-checks on a generated answer (design.md §8): refusal, citation mapping, code check.

- Refusal: the exact string (curly or straight apostrophe), nothing else.
- Citations: `[n]` markers map to the n-th context chunk; markers outside 1..n are removed
  (`bad_citation`). The model never writes a link: code builds it from the chunk's section.
- Code check: every fenced block must appear, whitespace-normalized, in a chunk the answer
  cites; otherwise it is replaced by a note (`code_violation`).
"""

import re

from securebot.generate.sections import SectionInfo, main_section
from securebot.types import Candidate, Citation

REFUSAL = "The OWASP Cheat Sheets don't cover this question."
CODE_NOTE = "(code omitted: not found in the sources)"
MARKER = re.compile(r"\[(\d+)\]")
FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)


def is_refusal(text: str) -> bool:
    return text.strip().replace("\u2019", "'") == REFUSAL


def _norm(text: str) -> str:
    return " ".join(text.split())


def map_citations(text: str, context: list[Candidate], sections: dict[str, SectionInfo]
                  ) -> tuple[str, list[Citation], list[int]]:
    """(text without bad markers, citations in order of first use, bad marker numbers)."""
    bad: list[int] = []
    used: list[int] = []

    def keep(m: re.Match) -> str:
        n = int(m.group(1))
        if not 1 <= n <= len(context):
            bad.append(n)
            return ""
        if n not in used:
            used.append(n)
        return m.group(0)

    cleaned = MARKER.sub(keep, text)
    citations = []
    for n in used:
        chunk = context[n - 1].chunk
        s = main_section(chunk, sections)
        citations.append(Citation(n=n, chunk_id=chunk.chunk_id, section_id=s.section_id,
                                  sheet_title=s.sheet_title, section_heading=s.heading,
                                  url=s.url))
    return cleaned, citations, bad


def check_code(text: str, cited_texts: list[str]) -> tuple[str, int]:
    """(text with unsupported code blocks replaced by CODE_NOTE, number replaced)."""
    sources = [_norm(t) for t in cited_texts]
    violations = 0

    def check(m: re.Match) -> str:
        nonlocal violations
        body = _norm(m.group(1))
        if body and any(body in s for s in sources):
            return m.group(0)
        violations += 1
        return CODE_NOTE

    return FENCE.sub(check, text), violations
