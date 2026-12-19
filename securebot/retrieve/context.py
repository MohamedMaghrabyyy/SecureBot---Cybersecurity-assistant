"""Context assembly: what the generator reads (design.md §6 steps 7–8).

The eval uses this same function, so recall@budget scores exactly the context the model
would get.

1. Hierarchical expansion (D only): each child is replaced by its parent; a parent appears
   once, at the rank of its best (first) child, carrying that child's scores.
2. Budget fill: take results in rank order while the running total is below
   `context_token_budget`. The result that crosses the line goes in whole, then filling
   stops: never skip (a lower-ranked result would jump ahead of a higher-ranked one) and
   never cut (that could split a code block and break the code check). So the context can
   exceed the budget by at most one result; `count_tokens` reports the real size.

Tokens are counted with tiktoken (o200k_base), the generation budget's tokenizer; chunk
sizes use the bge tokenizer instead (chunking/tokens.py).
"""

from functools import lru_cache

import tiktoken

from securebot import tracing
from securebot.types import Candidate, Chunk

GENERATION_ENCODING = "o200k_base"


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(GENERATION_ENCODING)


def chunk_tokens(chunk: Chunk) -> int:
    return len(_encoding().encode(chunk.text, disallowed_special=()))


def count_tokens(candidates: list[Candidate]) -> int:
    return sum(chunk_tokens(c.chunk) for c in candidates)


def expand_to_parents(candidates: list[Candidate], parents: dict[str, Chunk]) -> list[Candidate]:
    """Replace hierarchical children by their parents, deduped, in order of best child.
    Results that are not hierarchical children pass through unchanged."""
    out: list[Candidate] = []
    seen: set[str] = set()
    for cand in candidates:
        pid = cand.chunk.parent_chunk_id
        if cand.chunk.strategy != "hier_child" or pid is None:
            out.append(cand)
            continue
        if pid in seen:
            continue
        if pid not in parents:
            raise KeyError(f"parent {pid} of {cand.chunk.chunk_id} not loaded")
        seen.add(pid)
        out.append(Candidate(chunk=parents[pid], scores=dict(cand.scores)))
    return out


def fill_budget(candidates: list[Candidate], budget: int) -> list[Candidate]:
    """Take results in order while the total is below `budget`; the one that crosses the
    line is kept whole, then stop."""
    out: list[Candidate] = []
    total = 0
    for cand in candidates:
        if total >= budget:
            break
        out.append(cand)
        total += chunk_tokens(cand.chunk)
    return out


def assemble_context(candidates: list[Candidate], cfg: dict,
                     parents: dict[str, Chunk] | None = None) -> list[Candidate]:
    """Ranked results -> the context sent to the model, numbered [1]..[n] in this order.
    `parents` maps parent chunk ID -> chunk; needed only when the results are hier_child."""
    budget = cfg["context_token_budget"]
    with tracing.span("context", budget=budget, n_candidates=len(candidates)) as s:
        ranked = expand_to_parents(candidates, parents or {})
        ctx = fill_budget(ranked, budget)
        s.update(output=[c.chunk.chunk_id for c in ctx], n_chunks=len(ctx),
                 tokens=count_tokens(ctx))
        return ctx
