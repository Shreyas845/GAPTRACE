"""PDF parsing with PyMuPDF (Phase 2 D, docs/PLAN_ADDENDUM_2.md B6).

Produces one canonical text per document: each page's blocks in reading order (two-column
aware) joined with blank lines, pages joined with form feeds. Every block becomes a span
with page, section and kind (title, front_matter, heading, body, references,
boilerplate). Parses that fail the quality checks are quarantined, never indexed.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pymupdf

PARSER_NAME = "pymupdf-layout"
_PYMUPDF_VERSION = getattr(pymupdf, "__version__", None) or getattr(pymupdf, "VersionBind", "?")
PARSER_RELEASE = "0.3"
PARSER_VERSION = f"{PARSER_RELEASE}+pymupdf-{_PYMUPDF_VERSION}"

PAGE_JOIN = "\f"
BLOCK_JOIN = "\n\n"
EDGE_FRACTION = 0.07
MIN_SECTIONS = 2
DEFAULT_MIN_CHARS_PER_PAGE = 500

KNOWN_HEADINGS = {
    "abstract", "introduction", "related work", "background", "preliminaries", "method",
    "methods", "methodology", "approach", "model", "experiments", "experimental setup",
    "experimental results", "evaluation", "results", "analysis", "discussion", "limitations",
    "limitations and future work", "future work", "conclusion", "conclusions",
    "conclusion and future work", "acknowledgments", "acknowledgements", "references",
    "bibliography", "appendix", "ethics statement", "broader impact",
}
REFERENCE_HEADINGS = {"references", "bibliography", "reference", "literature cited"}
_NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]{1,5}\.|[A-H](?:\.\d+)+\.?|[A-H]\.?)\s+\S")
_NUMBER_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]{1,5}\.|[A-H](?:\.\d+)*\.?)\s+")
_APPENDIX = re.compile(r"^(appendix\b|[A-H](?:\.\d+)*\.?\s+\S)", re.I)
_PAGE_NUMBER = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.I)
_ARXIV_STAMP = re.compile(r"arxiv:\s*\d{4}\.\d{4,5}(v\d+)?\s*\[", re.I)
_ABSTRACT_INLINE = re.compile(r"^\s*abstract\b", re.I)
_SECTION_NUMBER = re.compile(r"(?:\d+(?:\.\d+)*|[A-H](?:\.\d+)*)\.?")
SAME_LINE_TOLERANCE = 3.0
_COPYRIGHT = re.compile(r"copyright|©|open[ -]access article|creative commons|licen[cs]e[ds]? "
                        r"under|all rights reserved|received:? \d|accepted:? \d|published:? \d",
                        re.I)
_AFFILIATION = re.compile(r"universit|department|institute|school of|laborator|college|"
                          r"faculty|corresponding author", re.I)
_FRONT_LABEL = re.compile(r"^\s*(key\s*words|index terms|article history|history|jel|"
                          r"msc|subject classification)", re.I)
MIN_INFERRED_ABSTRACT_CHARS = 300


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    page: int
    section: str | None
    kind: str


@dataclass
class ParsedDocument:
    canonical_text: str
    spans: list[Span]
    title: str | None
    page_count: int
    status: str
    warnings: list[str] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)
    parser: str = PARSER_NAME
    parser_version: str = PARSER_VERSION


@dataclass
class _Block:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    bold: float
    rotated: bool
    kind: str = "body"
    section: str | None = None


@dataclass
class _Line:
    text: str
    bbox: tuple[float, float, float, float]
    size: float
    bold: float
    rotated: bool


def clean_text(text: str) -> str:
    """Drop NUL characters, which some PDFs emit and Postgres text cannot store. Applied
    before the canonical text is assembled, so every offset refers to the cleaned text."""
    return text.replace("\x00", "")


def _line(raw: dict[str, Any]) -> _Line | None:
    text = clean_text("".join(span["text"] for span in raw["spans"])).strip()
    weights: Counter[float] = Counter()
    bold = total = 0
    for span in raw["spans"]:
        n = len(span["text"].strip())
        weights[round(span["size"] * 2) / 2] += n
        total += n
        if span["flags"] & 16 or "bold" in span["font"].lower():
            bold += n
    if not text or total == 0:
        return None
    rotated = tuple(round(v) for v in raw.get("dir", (1, 0))) != (1, 0)
    return _Line(text, tuple(raw["bbox"]), weights.most_common(1)[0][0], bold / total, rotated)


def _group(lines: list[_Line], page_no: int) -> _Block:
    total = sum(len(ln.text) for ln in lines)
    return _Block(page_no, min(ln.bbox[0] for ln in lines), min(ln.bbox[1] for ln in lines),
                  max(ln.bbox[2] for ln in lines), max(ln.bbox[3] for ln in lines),
                  "\n".join(ln.text for ln in lines), lines[0].size,
                  sum(ln.bold * len(ln.text) for ln in lines) / total,
                  any(ln.rotated for ln in lines))


def _blocks(page: Any, page_no: int) -> list[_Block]:
    """Text blocks, split wherever the font size or boldness changes between lines, because
    PDF producers often merge a heading line into the paragraph that follows it."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        group: list[_Line] = []
        for raw in block["lines"]:
            line = _line(raw)
            if line is None:
                continue
            if group and (abs(line.size - group[-1].size) >= 0.75
                          or (line.bold >= 0.6) != (group[-1].bold >= 0.6)):
                out.append(_group(group, page_no))
                group = []
            group.append(line)
        if group:
            out.append(_group(group, page_no))
    return out


def _reading_order(blocks: list[_Block], width: float) -> list[_Block]:
    mid = width / 2

    def full_width(b: _Block) -> bool:
        return (b.x1 - b.x0) > 0.55 * width or (b.x0 < mid - 30 and b.x1 > mid + 30)

    ordered: list[_Block] = []
    segment: list[_Block] = []

    def flush() -> None:
        left = sorted((b for b in segment if (b.x0 + b.x1) / 2 < mid), key=lambda b: (b.y0, b.x0))
        right = sorted((b for b in segment if (b.x0 + b.x1) / 2 >= mid), key=lambda b: (b.y0, b.x0))
        ordered.extend(left + right)
        segment.clear()

    for block in sorted(blocks, key=lambda b: (b.y0, b.x0)):
        if full_width(block):
            flush()
            ordered.append(block)
        else:
            segment.append(block)
    flush()
    return ordered


def _norm_edge(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()


def _mark_boilerplate(pages: Sequence[list[_Block]], heights: Sequence[float]) -> None:
    edge_counts: Counter[str] = Counter()
    for blocks, height in zip(pages, heights, strict=True):
        seen = {_norm_edge(b.text) for b in blocks
                if b.y1 < height * EDGE_FRACTION or b.y0 > height * (1 - EDGE_FRACTION)}
        edge_counts.update(seen)
    repeat_min = max(2, len(pages) // 2)
    for blocks, height in zip(pages, heights, strict=True):
        for b in blocks:
            at_edge = b.y1 < height * EDGE_FRACTION or b.y0 > height * (1 - EDGE_FRACTION)
            text = b.text.replace("\n", " ")
            if (b.rotated or _ARXIV_STAMP.search(text)
                    or (at_edge and (_PAGE_NUMBER.match(text)
                                     or edge_counts[_norm_edge(b.text)] >= repeat_min))):
                b.kind = "boilerplate"


def _heading_name(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def despace(text: str) -> str:
    """Undo letter spacing ("a b s t r a c t" -> "abstract", "a r t i c l e  i n f o" ->
    "article info"); other text is returned unchanged."""
    tokens = text.split()
    if len(tokens) < 4 or not all(len(t) == 1 and t.isalpha() for t in tokens):
        return text
    words = re.split(r"\s{2,}", text.strip())
    return " ".join(w.replace(" ", "") for w in words)


def _bare(name: str) -> str:
    return _NUMBER_PREFIX.sub("", despace(name)).strip().rstrip(".:").lower()


def _letters(text: str) -> str:
    return re.sub(r"[^A-Za-z]", "", text)


def _capitals_heading(text: str) -> bool:
    """A numbered heading in capitals ("I. INTRODUCTION"), which IEEE sets in the body font."""
    if not _NUMBERED.match(text):
        return False
    rest = _letters(_NUMBER_PREFIX.sub("", text))
    return len(rest) >= 3 and rest.isupper()


def _is_structural(name: str) -> bool:
    bare = _bare(name)
    return bool(_NUMBERED.match(name)) or bare in KNOWN_HEADINGS or bare == "abstract"


def _prose(text: str, min_words: int = 3) -> bool:
    """Running text rather than names, emails, notices or affiliations. Abstracts are often
    one block per line, so a block needs only a few words; the caller checks total length."""
    words = text.split()
    letters = _letters(text)
    if len(words) < min_words or not letters or "@" in text:
        return False
    if _COPYRIGHT.search(text) or (_AFFILIATION.search(text) and len(text) < 250):
        return False
    return sum(c.islower() for c in letters) / len(letters) >= 0.55


def _infer_abstract(pages: list[list[_Block]]) -> bool:
    """Label the prose paragraph(s) right before the first structural heading on pages 1-2
    as the abstract, for layouts with no "Abstract" label (Hindawi, INFORMS, some arXiv)."""
    ordered = [b for blocks in pages[:2] for b in blocks]
    first = next((i for i, b in enumerate(ordered) if b.kind == "heading"), None)
    if first is None:
        return False
    run: list[_Block] = []
    for b in reversed(ordered[:first]):
        if b.kind in {"boilerplate", "title"}:
            continue
        if not run and _FRONT_LABEL.match(b.text):
            continue
        if not _prose(b.text):
            break
        run.append(b)
    if sum(len(b.text) for b in run) < MIN_INFERRED_ABSTRACT_CHARS:
        return False
    for b in run:
        b.kind, b.section = "body", "Abstract"
    return True


def _merge_split_numbers(blocks: list[_Block]) -> list[_Block]:
    """Join a section number that sits in its own block ("1") with the heading text on the
    same line ("INTRODUCTION"); some templates (ICLR) put them in separate blocks."""
    out: list[_Block] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if (nxt is not None and _SECTION_NUMBER.fullmatch(b.text.strip())
                and abs(nxt.y0 - b.y0) <= SAME_LINE_TOLERANCE and nxt.x0 >= b.x1 - 1
                and "\n" not in nxt.text and len(nxt.text) <= 100):
            out.append(_Block(b.page, b.x0, min(b.y0, nxt.y0), nxt.x1, max(b.y1, nxt.y1),
                              f"{b.text.strip()} {nxt.text.strip()}", max(b.size, nxt.size),
                              max(b.bold, nxt.bold), b.rotated or nxt.rotated))
            i += 2
            continue
        out.append(b)
        i += 1
    return out


def _title_blocks(blocks: list[_Block], body_size: float, page_height: float) -> list[_Block]:
    """Every block in the top 40% of page 1 set in the largest font, so a title broken over
    several blocks is kept whole."""
    top = [b for b in blocks if b.kind != "boilerplate" and b.y0 < page_height * 0.4
           and b.size >= body_size + 2 and len(_letters(b.text)) >= 3]  # not drop caps
    if not top:
        return []
    largest = max(b.size for b in top)
    return [b for b in top if b.size >= largest - 0.5]


def _is_heading(b: _Block, body_size: float) -> bool:
    text = _heading_name(b.text)
    if len(text) > 100 or b.text.count("\n") > 1 or not text:
        return False
    if _bare(text) == "abstract":
        return True  # often set in the body font (ICLR, NeurIPS), so no emphasis check
    if len(_letters(_bare(text))) < 3:
        return False  # drop caps and stray numbers
    if text.endswith(".") and not _NUMBERED.match(text):
        return False
    emphasised = b.bold >= 0.6 or b.size >= body_size + 1.0 or _capitals_heading(text)
    if not emphasised:
        return False
    return bool(_NUMBERED.match(text)) or _bare(text) in KNOWN_HEADINGS or \
        b.size >= body_size + 1.5


def parse_pdf(data: bytes, *,
              min_chars_per_page: int = DEFAULT_MIN_CHARS_PER_PAGE) -> ParsedDocument:
    if data.lstrip()[:4] != b"%PDF":
        return ParsedDocument("", [], None, 0, "failed", ["not_a_pdf"])
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several error types
        return ParsedDocument("", [], None, 0, "failed", [f"open_failed: {type(exc).__name__}"])
    try:
        if doc.page_count == 0:
            return ParsedDocument("", [], None, 0, "failed", ["no_pages"])
        page_objects = [doc[i] for i in range(doc.page_count)]
        pages = [_merge_split_numbers(_reading_order(_blocks(p, i + 1), p.rect.width))
                 for i, p in enumerate(page_objects)]
        heights = [p.rect.height for p in page_objects]
        metadata_title = (doc.metadata or {}).get("title") or None
    finally:
        doc.close()

    _mark_boilerplate(pages, heights)
    sizes: Counter[float] = Counter()
    for blocks in pages:
        for b in blocks:
            if b.kind != "boilerplate":
                sizes[b.size] += len(b.text)
    if not sizes:
        return ParsedDocument("", [], None, len(pages), "failed", ["no_text_layer"])
    body_size = sizes.most_common(1)[0][0]

    title: str | None = None
    title_blocks = _title_blocks(pages[0], body_size, heights[0])
    for b in title_blocks:
        b.kind = "title"
    if title_blocks:
        title = " ".join(_heading_name(b.text) for b in title_blocks)

    section: str | None = None
    in_references = False
    seen_heading = False  # a structural heading: numbered, a known name, or Abstract
    for page_blocks in pages:
        for b in page_blocks:
            if b.kind in {"boilerplate", "title"}:
                continue
            if _is_heading(b, body_size):
                name = _heading_name(b.text)
                if not seen_heading and b.page <= 2 and not _is_structural(name):
                    b.kind = "front_matter"  # author lines, journal labels in large type
                    continue
                if in_references and not _APPENDIX.match(name):
                    b.kind, b.section = "references", section
                    continue
                seen_heading = True
                in_references = _bare(name) in REFERENCE_HEADINGS
                section = "Abstract" if _bare(name) == "abstract" else name
                b.kind, b.section = "heading", section
                continue
            if (section != "Abstract" and b.page <= 2 and not seen_heading
                    and _ABSTRACT_INLINE.match(b.text) and len(b.text) >= 60):
                seen_heading, section = True, "Abstract"
            if not seen_heading and b.page == 1:
                b.kind = "front_matter"
                continue
            b.kind = "references" if in_references else "body"
            b.section = section

    inferred = False
    if not any(b.section == "Abstract" and b.kind == "body" for blocks in pages for b in blocks):
        inferred = _infer_abstract(pages)

    texts, spans, offset = [], [], 0
    for page_no, page_blocks in enumerate(pages, start=1):
        if page_no > 1:
            texts.append(PAGE_JOIN)
            offset += len(PAGE_JOIN)
        for k, b in enumerate(page_blocks):
            if k:
                texts.append(BLOCK_JOIN)
                offset += len(BLOCK_JOIN)
            texts.append(b.text)
            spans.append(Span(offset, offset + len(b.text), page_no, b.section, b.kind))
            offset += len(b.text)
    canonical = "".join(texts)

    content = sum(s.end - s.start for s in spans if s.kind not in {"boilerplate"})
    headings = {s.section for s in spans if s.kind == "heading"} - {None, "Abstract"}
    headings = {h for h in headings if h and _bare(h) not in REFERENCE_HEADINGS}
    quality: dict[str, Any] = {
        "title_found": bool(title or metadata_title),
        "abstract_found": any(s.section == "Abstract" and s.kind == "body" for s in spans),
        "sections_found": len(headings),
        "chars_per_page": round(content / max(1, len(pages))),
        "references_found": any(s.kind == "references" for s in spans),
    }
    warnings = []
    if not quality["title_found"]:
        warnings.append("title_missing")
    if not quality["abstract_found"]:
        warnings.append("abstract_missing")
    if quality["sections_found"] < MIN_SECTIONS:
        warnings.append("sections_missing")
    if quality["chars_per_page"] < min_chars_per_page:
        warnings.append("text_too_short")
    if inferred:
        warnings.append("abstract_inferred")
    if not title and metadata_title:
        title = metadata_title
        warnings.append("title_from_metadata")
    blocking = {"title_missing", "abstract_missing", "sections_missing", "text_too_short"}
    status = "quarantined" if blocking & set(warnings) else "ok"
    return ParsedDocument(canonical, spans, title, len(pages), status, warnings, quality)
