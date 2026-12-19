"""Heading -> anchor rule (build-spec.md §4).

The test set's seed_sections were produced with exactly this code: do not change it.
"""

import re
import unicodedata


def slugify(heading: str) -> str:
    # drop inline code ticks and emphasis stars; keep link text, drop link targets
    t = re.sub(r'`|\*|\[([^\]]*)\]\([^)]*\)', lambda m: m.group(1) or '', heading)
    t = unicodedata.normalize('NFKD', t).lower()
    t = re.sub(r'[^\w\s-]', '', t).strip()          # keeps letters, digits, _ and -
    return re.sub(r'[-\s]+', '-', t)


def unique_anchor(slug: str, seen: dict[str, int]) -> str:
    n = seen.get(slug, 0)
    seen[slug] = n + 1
    return slug if n == 0 else f'{slug}_{n}'      # repeated headings in one sheet
