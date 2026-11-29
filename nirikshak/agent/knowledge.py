"""Knowledge base (markdown SOPs) + BM25 retrieval + token counting. No extra dependencies."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).parent / "kb"
_WORD = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("_", "-"))


@dataclass
class Chunk:
    doc: str
    title: str
    text: str

    def render(self) -> str:
        return f"[{self.doc} / {self.title}] {self.text}"


class KnowledgeBase:
    """Section-level BM25 over `## ` sections of every .md file in a folder."""

    def __init__(self, folder: str | Path = KB_DIR, k1: float = 1.4, b: float = 0.75):
        self.chunks: list[Chunk] = []
        for p in sorted(Path(folder).glob("*.md")):
            for sec in re.split(r"^## ", p.read_text(), flags=re.M)[1:]:
                title, _, body = sec.partition("\n")
                self.chunks.append(Chunk(p.stem, title.strip(), " ".join(body.split())))
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(c.title + " " + c.title + " " + c.text)) for c in self.chunks]
        self.avg = sum(sum(d.values()) for d in self.docs) / max(1, len(self.docs))
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 2) -> list[Chunk]:
        q = tokens(query)
        scored = []
        for c, d in zip(self.chunks, self.docs, strict=False):
            L = sum(d.values())
            s = sum(self.idf.get(t, 0.0) * d[t] * (self.k1 + 1) / (d[t] + self.k1 * (1 - self.b + self.b * L / self.avg))
                    for t in q if t in d)
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:k]]

    def section(self, title: str) -> Chunk | None:
        t = title.lower().replace("_", "-")
        return next((c for c in self.chunks if c.title.lower() == t), None)


class TokenCounter:
    """Exact Llama 3 token counts when `tiktoken` and the tokenizer.model file are available, else a
    conservative estimate (over-counts, so the context never overflows the exported max_seq_len)."""

    PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
           r"\s*[\r\n]+|\s+(?!\S)|\s+")

    def __init__(self, tokenizer_model: str | None = None):
        self.enc = None
        if tokenizer_model and Path(tokenizer_model).exists():
            try:
                import base64

                import tiktoken
                ranks = {base64.b64decode(t): int(r) for t, r in
                         (ln.split() for ln in Path(tokenizer_model).read_text().splitlines() if ln)}
                self.enc = tiktoken.Encoding("llama3", pat_str=self.PAT, mergeable_ranks=ranks,
                                             special_tokens={})
            except Exception:  # missing tiktoken or not a tiktoken file: fall back to estimate
                self.enc = None

    @property
    def exact(self) -> bool:
        return self.enc is not None

    def __call__(self, text: str) -> int:
        if self.enc is not None:
            return len(self.enc.encode(text, disallowed_special=()))
        # Llama 3 averages ~4 chars/token on English; JSON and numbers tokenise denser.
        return int(len(text) / 3.2) + 4
