"""Section-aware chunking over the canonical text (Phase 2 E, DECISIONS D-076).

A chunk is a contiguous slice of the canonical text, so chunk.text equals
canonical_text[start:end] exactly. Chunks never cross a section, a page, a heading or a
non-body span (references, boilerplate, front matter), so references and running headers
are never indexed. Sentences are packed up to `max_tokens` with about `overlap_tokens` of
overlap. Token counts use a word-piece-like regex (no tokenizer dependency); 450 of these
stays under the 512-token limit of bge-base for typical scientific text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from engines.e2_corpus.parse import PARSER_RELEASE, ParsedDocument, Span

# The parser release is part of the chunker version, so chunks of a re-parse get new IDs and
# never collide with chunks of an earlier parse of the same document (D-096).
CHUNKER_VERSION = f"sections-0.2/p{PARSER_RELEASE}"
DEFAULT_MAX_TOKENS = 450
DEFAULT_OVERLAP_TOKENS = 50
DEFAULT_MIN_TOKENS = 10

_TOKEN = re.compile(r"\w+|[^\w\s]")
_SENTENCE = re.compile(r"\S.*?(?:[.!?](?=\s)|\Z)", re.S)


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass(frozen=True)
class ChunkSpec:
    start: int
    end: int
    page: int
    section: str | None
    text: str


def _units(text: str, span: Span, max_tokens: int) -> list[tuple[int, int, int]]:
    """(start, end, tokens) sentence units inside one span, oversized sentences split."""
    out = []
    piece = text[span.start:span.end]
    for match in _SENTENCE.finditer(piece):
        start, end = span.start + match.start(), span.start + match.end()
        while end > start and text[end - 1].isspace():
            end -= 1
        tokens = list(_TOKEN.finditer(text, start, end))
        for i in range(0, len(tokens), max_tokens):
            window = tokens[i:i + max_tokens]
            if window:
                out.append((window[0].start(), window[-1].end(), len(window)))
    return out


def _runs(spans: list[Span]) -> list[list[Span]]:
    runs: list[list[Span]] = []
    for span in spans:
        if span.kind != "body":
            runs.append([])
            continue
        if runs and runs[-1] and runs[-1][-1].section == span.section \
                and runs[-1][-1].page == span.page:
            runs[-1].append(span)
        else:
            runs.append([span])
    return [r for r in runs if r]


def chunk_document(doc: ParsedDocument, *, max_tokens: int = DEFAULT_MAX_TOKENS,
                   overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
                   min_tokens: int = DEFAULT_MIN_TOKENS) -> list[ChunkSpec]:
    if doc.status != "ok":
        return []
    text = doc.canonical_text
    chunks: list[ChunkSpec] = []
    for run in _runs(doc.spans):
        units = [u for span in run for u in _units(text, span, max_tokens)]
        i = 0
        while i < len(units):
            j, total = i, 0
            while j < len(units) and total + units[j][2] <= max_tokens:
                total += units[j][2]
                j += 1
            j = max(j, i + 1)
            start, end = units[i][0], units[j - 1][1]
            if total >= min_tokens:
                chunks.append(ChunkSpec(start, end, run[0].page, run[0].section,
                                        text[start:end]))
            if j >= len(units):
                break
            k, overlap = j, 0
            while k - 1 > i and overlap + units[k - 1][2] <= overlap_tokens:
                overlap += units[k - 1][2]
                k -= 1
            i = k
    return chunks
