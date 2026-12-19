"""Strategies A and B: token windows over the whole cleaned text, blind to structure.
They may split code, tables and sentences on purpose: they are the baselines."""

from securebot.chunking.base import Chunker
from securebot.types import Chunk, ParsedSheet


def token_windows(spans: list[tuple[int, int]], size: int, stride: int) -> list[tuple[int, int]]:
    """Character ranges of windows of `size` tokens, starting every `stride` tokens.
    The last window ends at the last token; no window is a subset of the one before."""
    n = len(spans)
    windows = []
    i = 0
    while i < n:
        j = min(i + size, n)
        windows.append((spans[i][0], spans[j - 1][1]))
        if j == n:
            break
        i += stride
    return windows


class FixedChunker(Chunker):
    name = "fixed"

    def _sizes(self) -> tuple[int, int]:
        size = self.params["fixed"]["size"]
        return size, size  # no overlap: stride = size

    def chunk(self, sheet: ParsedSheet) -> list[Chunk]:
        size, stride = self._sizes()
        spans = self.counter.spans(sheet.text)
        return [self.make(sheet, self.name, s, e) for s, e in token_windows(spans, size, stride)]


class OverlapChunker(FixedChunker):
    name = "overlap"

    def _sizes(self) -> tuple[int, int]:
        p = self.params["overlap"]
        return p["size"], p["size"] - p["overlap"]  # 400 / 80 -> stride 320
