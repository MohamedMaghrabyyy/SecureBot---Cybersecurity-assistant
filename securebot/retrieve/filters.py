"""Metadata filters and the framework auto-filter (design.md §6, "Metadata filters").

A filter is a plain dict, as `/ask` and `/retrieve` will accept it:

    {"sheet_ids": [...], "exclude_framework": true, "has_code": true}

The auto-filter (`auto_framework_filter: true` in config.yaml, on by default) spots a
framework name in the question ("... in Django") and limits that query to the matching
framework sheets plus every general sheet. It adds the internal key
`allowed_framework_sheets`; a question that names no framework is not filtered. It stays
out of the way when the caller already chose `sheet_ids` or `exclude_framework`.

Filters apply before ranking: a mask on BM25 scores here, a WHERE clause on dense search
later (M3), so both lists rank the same candidates.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from securebot.ingest.parser import framework_sheets
from securebot.types import Chunk

ALIAS_FILE = Path(__file__).with_name("framework_aliases.yaml")


@lru_cache(maxsize=1)
def _alias_patterns() -> list[tuple[re.Pattern, frozenset[str]]]:
    with open(ALIAS_FILE, encoding="utf-8") as f:
        aliases = yaml.safe_load(f)["aliases"]
    known = framework_sheets()
    out = []
    for name, sheets in aliases.items():
        unknown = set(sheets) - known
        if unknown:
            raise ValueError(f"{ALIAS_FILE.name}: {name!r} names non-framework sheets {unknown}")
        # whole word: no letter, digit or _ on either side; spaces in the name match any space
        body = r"\s+".join(re.escape(w) for w in name.split())
        out.append((re.compile(rf"(?<![\w]){body}(?![\w])", re.IGNORECASE), frozenset(sheets)))
    return out


def detect_frameworks(question: str) -> frozenset[str]:
    """Framework sheets named in the question (empty when it names none)."""
    found: set[str] = set()
    for pattern, sheets in _alias_patterns():
        if pattern.search(question):
            found |= sheets
    return frozenset(found)


def resolve_filters(question: str, filters: dict | None, cfg: dict) -> dict | None:
    """The caller's filters plus the auto-filter when it applies; None means no filter."""
    out = dict(filters or {})
    if cfg.get("auto_framework_filter") and not out.get("sheet_ids") \
            and not out.get("exclude_framework"):
        found = detect_frameworks(question)
        if found:
            out["allowed_framework_sheets"] = sorted(found)
    return out or None


def keep_allowed(hits: list, filters: dict | None) -> list:
    """Search, then cut (decided 2026-12-20): drop the (chunk, score) hits the filters forbid,
    keeping order. Nothing is refilled, so a filtered search can return fewer than k."""
    mask = chunk_mask([c for c, _ in hits], filters)
    return hits if mask is None else [h for h, keep in zip(hits, mask) if keep]


def chunk_mask(chunks: list[Chunk], filters: dict | None) -> np.ndarray | None:
    """True for every chunk the filters let through (None = all of them)."""
    if not filters:
        return None
    frameworks = framework_sheets()
    sheet_ids = set(filters["sheet_ids"]) if filters.get("sheet_ids") else None
    allowed_fw = filters.get("allowed_framework_sheets")
    allowed_fw = set(allowed_fw) if allowed_fw is not None else None
    keep = np.ones(len(chunks), dtype=bool)
    for i, c in enumerate(chunks):
        if sheet_ids is not None and c.sheet_id not in sheet_ids:
            keep[i] = False
        elif filters.get("exclude_framework") and c.sheet_id in frameworks:
            keep[i] = False
        elif allowed_fw is not None and c.sheet_id in frameworks and c.sheet_id not in allowed_fw:
            keep[i] = False
        elif filters.get("has_code") and not c.has_code:
            keep[i] = False
    return keep
