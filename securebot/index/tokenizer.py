"""Word tokenizers for keyword search (BM25). Chunks and questions go through the same one.

Chosen by `bm25.tokenizer` in config.yaml (design.md §6):
- plain:    lowercase, split on anything that is not a letter or digit.
- security: like plain, but terms joined by '-', '_' or '.' are also kept whole
            ('x-frame-options', '__host-', 'bcrypt.hashpw'), next to their parts.
Both drop a short English stopword list and never stem.
"""

import re

STOPWORDS = frozenset("""
a an and are as at be by can do does for from how i if in into is it its my of on or our
should so that the their them then there these this those to was we were what when where
which who why will with would you your
""".split())

_PLAIN = re.compile(r"[^\W_]+")          # runs of letters/digits
_SECURITY = re.compile(r"[\w.\-]+")      # letters/digits plus '_', '.', '-'
_JOINERS = re.compile(r"[-_.]+")


def _keep(word: str) -> bool:
    return word not in STOPWORDS


def tokenize_plain(text: str) -> list[str]:
    return [w for w in _PLAIN.findall(text.lower()) if _keep(w)]


def tokenize_security(text: str) -> list[str]:
    out: list[str] = []
    for raw in _SECURITY.findall(text.lower()):
        word = raw.strip(".")                      # sentence dots are not part of a term
        if not any(ch.isalnum() for ch in word):
            continue                               # a lone '-' or '...'
        parts = [p for p in _JOINERS.split(word) if p]
        if len(parts) > 1 or word != parts[0]:     # joined or decorated ('__host-'): keep whole
            if _keep(word):
                out.append(word)
            out.extend(p for p in parts if _keep(p))
        elif _keep(word):
            out.append(word)
    return out


TOKENIZERS = {"plain": tokenize_plain, "security": tokenize_security}


def get_tokenizer(name: str):
    if name not in TOKENIZERS:
        raise ValueError(f"unknown bm25.tokenizer {name!r}; expected one of {sorted(TOKENIZERS)}")
    return TOKENIZERS[name]


def tokenize(text: str, name: str = "plain") -> list[str]:
    """build-spec §3 entry point: tokenize(text) with the configured tokenizer."""
    return get_tokenizer(name)(text)
