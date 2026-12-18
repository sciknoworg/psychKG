"""Retrieval (RAG): chunk each paper, index the chunks locally, and pass only
the most relevant chunks to the LLM, each labelled with its ``chunk_id``.

1. Chunk  - every section (and every table/figure) is split into chunks of
            about ``chunk_chars`` characters on sentence boundaries, with
            ``chunk_overlap`` characters repeated between neighbours so a
            sentence pair is never lost at a boundary. A chunk never spans two
            sections, so each chunk has one section heading.
2. Index  - a BM25 index per paper (term frequencies per chunk) is written to
            ``<index_dir>/<paper_id>.json`` and reused by later runs. It is
            rebuilt automatically when the paper text or chunk settings change.
3. Search - each configured query retrieves its ``top_k`` chunks. The rankings
            are merged with reciprocal rank fusion (a chunk found by several
            queries ranks higher); chunks whose section heading matches
            ``section_pattern`` (e.g. Method, Measures) get a small bonus; the
            abstract is always kept; and chunks are added until
            ``max_chunks`` / ``max_context_chars`` is reached.
4. Prompt - the chosen chunks are put back in document order, each under a
            ``[c012 | Measures]`` header.
5. Trace  - after validation, every accepted record gets ``chunk_ids``: for
            each of its context quotes, the chunk it was copied from.

Retrieval is per paper (one paper is one extraction unit), lexical, and
needs no extra dependencies or GPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from rapidfuzz import fuzz

from .prompt_builder import render_paper_text

INDEX_VERSION = "bm25-1"

RAG_PREAMBLE = (
    "The article text below is a selection of passages retrieved from the full article, "
    "in their original order. Each passage starts with a header line "
    "[chunk_id | section]. The header is not part of the article: never copy it into an answer, "
    "and copy every quote from inside a single passage."
)


# --------------------------------------------------------------- chunking ---
@dataclass
class Chunk:
    chunk_id: str        # "c000", "c001", ... in document order
    section: str         # section heading (or "Abstract", "Table 2", ...)
    kind: str            # "abstract" | "text" | "table" | "figure"
    text: str
    tf: dict[str, int] = field(default_factory=dict, repr=False)

    def header(self) -> str:
        return f"[{self.chunk_id} | {self.section}]"


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'“‘])")


def split_sentences(text: str) -> list[str]:
    return [s for s in (p.strip() for p in _SENTENCE_END.split(text)) if s]


def _hard_split(sentence: str, size: int) -> list[str]:
    """Split one over-long 'sentence' (e.g. table text) at whitespace."""
    parts, rest = [], sentence
    while len(rest) > size:
        cut = rest.rfind(" ", 0, size)
        if cut < size // 2:
            cut = size
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        parts.append(rest)
    return parts


def window_text(text: str, size: int, overlap: int) -> list[str]:
    """Group sentences into windows of <= ``size`` chars; consecutive windows
    share their last/first sentences up to ``overlap`` chars."""
    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_hard_split(s, size) if len(s) > size else [s])

    windows: list[str] = []
    current: list[str] = []
    length = 0
    for s in sentences:
        if current and length + len(s) + 1 > size:
            windows.append(" ".join(current))
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):           # trailing sentences as overlap
                if carried + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            current, length = carry, carried
        current.append(s)
        length += len(s) + 1
    if current:
        tail = " ".join(current)
        if not windows or not windows[-1].endswith(tail):  # not only overlap left
            windows.append(tail)
    return windows


def chunk_paper(paper: dict, chunk_chars: int, chunk_overlap: int,
                include_tables: bool = True, include_back_matter: bool = True) -> list[Chunk]:
    """Split one paper.json into chunks; same content as render_paper_text."""
    pieces: list[tuple[str, str, str]] = []            # (section, kind, text)
    if paper.get("abstract"):
        pieces.append(("Abstract", "abstract", paper["abstract"]))
    for sec in paper.get("sections", []):
        if sec.get("part") == "back" and not include_back_matter:
            continue
        heading = sec.get("heading") or ("Appendix" if sec.get("part") == "back" else "Section")
        pieces.append((heading, "text", sec.get("text") or ""))
    if include_tables:
        for fig in paper.get("figures", []):
            kind = fig.get("type", "figure")
            label = " ".join(x for x in (fig.get("heading"), fig.get("label")) if x) or kind.title()
            body = "\n".join(x for x in (fig.get("caption"), fig.get("content")) if x)
            pieces.append((label, kind, body))

    chunks: list[Chunk] = []
    for section, kind, text in pieces:
        for window in window_text(text, chunk_chars, chunk_overlap):
            chunks.append(Chunk(f"c{len(chunks):03d}", section, kind, window))
    return chunks


# ------------------------------------------------------------------- BM25 ---
_STOPWORDS = frozenset("""
a an and are as at be been being but by can could did do does for from had has have
he her his how i if in into is it its may might more most not of on or our she should
so such than that the their them then there these they this those to was we were what
when which while who will with would you your also both each other all any some only
""".split())
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "es", "ed", "ly", "s")


def stem(word: str) -> str:
    """Tiny suffix stripper so 'measures', 'measured', 'measure' match."""
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"\w+", text.lower())
    return [stem(t) for t in tokens
            if t not in _STOPWORDS and (len(t) > 1 or not t.isascii())]


class BM25:
    """Okapi BM25 over a fixed list of documents given as term-frequency dicts."""

    def __init__(self, docs_tf: list[dict[str, int]], k1: float = 1.5, b: float = 0.75):
        self.tf = docs_tf
        self.k1, self.b = k1, b
        self.doc_len = [sum(d.values()) for d in docs_tf]
        self.avgdl = (sum(self.doc_len) / len(docs_tf)) if docs_tf else 0.0
        df: Counter = Counter()
        for d in docs_tf:
            df.update(d.keys())
        n = len(docs_tf)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.doc_len):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else self.k1
            for t in set(query_tokens):
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query_tokens)), key=lambda x: -x[1])
        return [(i, s) for i, s in ranked[:k] if s > 0]


# ------------------------------------------------------------ paper index ---
@dataclass
class PaperIndex:
    paper_id: str
    signature: str
    chunks: list[Chunk]
    _bm25: Optional[BM25] = field(default=None, repr=False)

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([c.tf for c in self.chunks])
        return self._bm25

    def save(self, path: Path) -> None:
        data = {"index_version": INDEX_VERSION, "paper_id": self.paper_id,
                "signature": self.signature, "chunks": [asdict(c) for c in self.chunks]}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Optional["PaperIndex"]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if data.get("index_version") != INDEX_VERSION:
            return None
        return cls(data["paper_id"], data["signature"], [Chunk(**c) for c in data["chunks"]])


@dataclass
class RetrievedContext:
    chunks: list[Chunk]             # chosen chunks, in document order
    text: str                       # text for the prompt ($paper_text)
    n_chunks_total: int
    meta: dict = field(default_factory=dict)


class Retriever:
    """Builds/loads per-paper indexes and selects chunks for the prompt."""

    def __init__(self, rcfg, index_dir: Path, include_tables: bool = True,
                 include_back_matter: bool = True):
        self.cfg = rcfg
        self.index_dir = index_dir
        self.include_tables = include_tables
        self.include_back_matter = include_back_matter
        self.query_tokens = [tokenize(q) for q in rcfg.queries]
        self.section_re = re.compile(rcfg.section_pattern, re.IGNORECASE) \
            if rcfg.section_pattern else None

    # ---- index ------------------------------------------------------------
    def _signature(self, paper: dict) -> str:
        text = render_paper_text(paper, self.include_tables, self.include_back_matter)
        params = (INDEX_VERSION, self.cfg.chunk_chars, self.cfg.chunk_overlap,
                  self.include_tables, self.include_back_matter)
        return hashlib.sha1((repr(params) + text).encode("utf-8")).hexdigest()

    def index(self, paper: dict) -> PaperIndex:
        """Load the paper's index from disk, or (re)build and save it."""
        pid = paper["paper_id"]
        path = self.index_dir / f"{pid}.json"
        signature = self._signature(paper)
        cached = PaperIndex.load(path) if path.exists() else None
        if cached is not None and cached.signature == signature:
            return cached
        chunks = chunk_paper(paper, self.cfg.chunk_chars, self.cfg.chunk_overlap,
                             self.include_tables, self.include_back_matter)
        for c in chunks:
            c.tf = dict(Counter(tokenize(f"{c.section} {c.text}")))
        idx = PaperIndex(pid, signature, chunks)
        idx.save(path)
        return idx

    # ---- search -----------------------------------------------------------
    def retrieve(self, paper: dict) -> RetrievedContext:
        idx = self.index(paper)
        chunks = idx.chunks
        fused: Counter = Counter()
        hits_per_query = []
        for q in self.query_tokens:
            hits = idx.bm25.search(q, self.cfg.top_k)
            hits_per_query.append(len(hits))
            for rank, (i, _score) in enumerate(hits):
                fused[i] += 1.0 / (self.cfg.rrf_k + rank + 1)
        if self.section_re is not None and self.cfg.section_boost:
            for i in list(fused):                    # only chunks some query found
                if self.section_re.search(chunks[i].section or ""):
                    fused[i] += self.cfg.section_boost

        must = [i for i, c in enumerate(chunks)
                if c.kind == "abstract"] if self.cfg.include_abstract else []
        order = must + [i for i, _ in fused.most_common() if i not in must]

        chosen: list[int] = []
        used = 0
        for i in order:
            size = len(chunks[i].text) + len(chunks[i].header()) + 2
            if len(chosen) >= self.cfg.max_chunks:
                break
            if used + size > self.cfg.max_context_chars:
                continue                     # a smaller chunk may still fit
            chosen.append(i)
            used += size
        selected = [chunks[i] for i in sorted(chosen)]
        return RetrievedContext(
            chunks=selected,
            text=format_chunks(selected),
            n_chunks_total=len(chunks),
            meta={"chunks_total": len(chunks), "chunks_used": len(selected),
                  "context_chars": used, "hits_per_query": hits_per_query},
        )


def format_chunks(chunks: list[Chunk]) -> str:
    body = "\n\n".join(f"{c.header()}\n{c.text}" for c in chunks)
    return f"{RAG_PREAMBLE}\n\n{body}" if chunks else RAG_PREAMBLE + "\n\n(no passages retrieved)"


# ------------------------------------------------------------- provenance ---
def attach_chunk_ids(records: list[dict], chunks: list[Chunk], schema) -> None:
    """Add ``chunk_ids`` to each record (in place): for every context quote,
    the chunk it was copied from, e.g. {"construct_context": "c012",
    "statistic[0].context": "c031"}."""
    from .validation import normalise           # local import: avoids a cycle

    norm = [(c.chunk_id, normalise(c.text)) for c in chunks]
    for rec in records:
        ids = {}
        for _field, path, quote in schema.evidence(rec):
            q = normalise(quote)
            best_id, best = None, 0.0
            for cid, text in norm:
                score = 100.0 if q and q in text else fuzz.partial_ratio(q, text)
                if score > best:
                    best_id, best = cid, score
                    if score == 100.0:
                        break
            ids[path] = best_id
        rec["chunk_ids"] = ids
