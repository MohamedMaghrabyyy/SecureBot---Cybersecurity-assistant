"""Citation accuracy (design.md §9.2): does each cited source support its claim?

The answer is cut into claims at each group of markers: the text since the previous group,
up to `[1][3]`, is one claim, cited by sources 1 and 3 (the model puts markers after the
sentence). Each (claim, cited source) pair goes to a yes/no judge (`citation_judge_v1`,
`models.judge`); citation accuracy = supported pairs / all pairs. Replies are cached in
`.cache/citation_judge/` (prompt version + model + claim + source text).
"""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
CACHE_DIR = Path(__file__).parents[2] / ".cache" / "citation_judge"
GROUP = re.compile(r"((?:\s*\[\d+\])+)")


class CitationReplyError(ValueError):
    pass


def claims(answer: str) -> list[tuple[str, list[int]]]:
    """[(claim text, cited numbers)], in order; text after the last marker is not a claim."""
    out = []
    parts = GROUP.split(answer)
    for text, markers in zip(parts[0::2], parts[1::2]):
        claim = re.sub(r"^[\s\-*•\d.)]+", "", text.strip()).strip()
        nums = list(dict.fromkeys(int(n) for n in re.findall(r"\d+", markers)))
        if claim:
            out.append((claim, nums))
    return out


def parse_reply(reply: str) -> bool:
    word = reply.strip().strip(".").upper()
    if word in ("SUPPORTED", "NOT_SUPPORTED"):
        return word == "SUPPORTED"
    raise CitationReplyError(f"unexpected citation judge reply: {reply[:100]!r}")


class CitationJudge:
    def __init__(self, cfg: dict, client: Any = None, cache_dir: Path = CACHE_DIR):
        self.model = cfg["models"]["judge"]
        self.prompt_version = cfg["prompts"]["citation_judge"]
        self.template = (PROMPTS_DIR / f"{self.prompt_version}.txt").read_text(encoding="utf-8")
        self.workers = cfg["eval"]["judge_workers"]
        self.cache_dir = Path(cache_dir)
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def supported(self, claim: str, source: str) -> bool:
        key = hashlib.sha256(json.dumps([self.prompt_version, self.model, claim,
                                         hashlib.sha256(source.encode()).hexdigest()]
                                        ).encode()).hexdigest()
        path = self.cache_dir / f"{key}.txt"
        if path.exists():
            return parse_reply(path.read_text(encoding="utf-8"))
        reply = self.client.responses.create(
            model=self.model, input=self.template.format(claim=claim, source=source)).output_text
        verdict = parse_reply(reply)  # a bad reply raises and is not cached
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(reply, encoding="utf-8")
        return verdict

    def score(self, answer: str, context_texts: list[str]) -> dict:
        """{"citation_accuracy": share of supported pairs (None without citations),
        "citation_pairs": n, "claims": [...]} for one answer."""
        pairs = [(c, n) for c, nums in claims(answer) for n in nums if 1 <= n <= len(context_texts)]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            verdicts = list(pool.map(lambda p: self.supported(p[0], context_texts[p[1] - 1]), pairs))
        return {"citation_accuracy": (sum(verdicts) / len(verdicts)) if verdicts else None,
                "citation_pairs": len(pairs),
                "citation_verdicts": [{"claim": c, "n": n, "supported": v}
                                      for (c, n), v in zip(pairs, verdicts)]}
