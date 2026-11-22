"""Stage 1: PDF -> section-tagged sentences.

CLI:  python -m gapverify.ingestion data/raw_pdfs data/processed/sentences.jsonl
Output records: {paper_id, sentence_id, sentence, section, position}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SECTION_PATTERNS = [
    ("abstract", re.compile(r"^abstract$", re.I)),
    ("introduction", re.compile(r"^(\d+(\.\d+)*\.?\s*|[ivx]+\.?\s*)?introduction$", re.I)),
    ("related_work", re.compile(
        r"^(\d+(\.\d+)*\.?\s*|[ivx]+\.?\s*)?(related\s+work|related\s+works|background|"
        r"literature\s+review|prior\s+work|background\s+and\s+related\s+work)$", re.I)),
    ("conclusion", re.compile(
        r"^(\d+(\.\d+)*\.?\s*|[ivx]+\.?\s*)?(conclusions?|conclusions?\s+and\s+future\s+work|"
        r"discussion\s+and\s+conclusions?|future\s+work|limitations)$", re.I)),
    ("method", re.compile(r"^(\d+(\.\d+)*\.?\s*|[ivx]+\.?\s*)?(methods?|methodology|approach|model)$", re.I)),
    ("experiments", re.compile(
        r"^(\d+(\.\d+)*\.?\s*|[ivx]+\.?\s*)?(experiments?|experimental\s+setup|results|evaluation|"
        r"results\s+and\s+discussion)$", re.I)),
]
STOP_PATTERN = re.compile(r"^(\d+\.?\s*)?(references|bibliography|acknowledge?ments?|appendix)\b", re.I)
GENERIC_HEADING = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z]\.?|[IVX]+\.?)\s+[A-Z][A-Za-z\- ,:&]{2,60}$")

# PDF fonts often encode fi/fl/ff as single ligature glyphs; without this "ﬁrst" never matches "first".
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
                            "ﬅ": "st", "ﬆ": "st"})

_ABBREV = ["e.g.", "i.e.", "et al.", "etc.", "fig.", "figs.", "eq.", "eqs.", "sec.", "tab.",
           "vs.", "cf.", "approx.", "dr.", "no.", "ref.", "refs."]


def classify_heading(line: str) -> str | None:
    """Return a section type if `line` looks like a section heading, else None."""
    s = line.strip()
    if not s or len(s) > 80:
        return None
    for name, pat in SECTION_PATTERNS:
        if pat.match(s):
            return name
    if GENERIC_HEADING.match(s) and not s.endswith("."):
        return "other"
    return None


def split_sentences(text: str) -> list[str]:
    """Regex sentence splitter with abbreviation protection (no model download needed)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    protected = text
    for ab in _ABBREV:
        protected = re.sub(re.escape(ab), ab.replace(".", "<DOT>"), protected, flags=re.I)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    protected = re.sub(r"\b([A-Z])\.\s(?=[A-Z])", r"\1<DOT> ", protected)  # initials
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])", protected)
    out = []
    for p in parts:
        p = p.replace("<DOT>", ".").strip()
        if len(p) >= 15 and len(p.split()) >= 4:
            out.append(p)
    return out


def _page_blocks(page) -> list[tuple[float, float, float, float, str]]:
    """Text blocks in reading order; handles two-column pages."""
    blocks = [(b[0], b[1], b[2], b[3], b[4]) for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    if not blocks:
        return []
    width = page.rect.width
    mid = width / 2
    narrow = [b for b in blocks if (b[2] - b[0]) < 0.6 * width]
    left = [b for b in narrow if b[2] <= mid + 10]
    right = [b for b in narrow if b[0] >= mid - 10]
    two_col = len(left) >= 3 and len(right) >= 3 and len(left) + len(right) >= 0.7 * len(blocks)
    if not two_col:
        return sorted(blocks, key=lambda b: (round(b[1], 0), b[0]))
    full = [b for b in blocks if b not in left and b not in right]
    ordered = []
    top_full = [b for b in full if b[1] < min(x[1] for x in left + right)]
    ordered += sorted(top_full, key=lambda b: b[1])
    ordered += sorted(left, key=lambda b: b[1])
    ordered += sorted(right, key=lambda b: b[1])
    ordered += sorted([b for b in full if b not in top_full], key=lambda b: b[1])
    return ordered


def extract_text_by_section(pdf_path: str | Path) -> list[tuple[str, str]]:
    """Return [(section_type, text)] in document order. References/appendix are dropped."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    current = "front_matter"
    buf: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush():
        nonlocal buf
        if buf:
            sections.append((current, " ".join(buf)))
            buf = []

    stop = False
    for page in doc:
        for (_x0, _y0, _x1, _y1, text) in _page_blocks(page):
            if stop:
                break
            text = text.translate(_LIGATURES).replace("-\n", "").replace("\n", " ")
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            if STOP_PATTERN.match(text) and len(text) < 40:
                flush()
                stop = True
                break
            head = classify_heading(text)
            if head is not None and len(text.split()) <= 8:
                flush()
                current = head
                continue
            # heading glued to the start of a block ("1 Introduction Text ...")
            m = re.match(r"^((?:\d+\.?\s*)?(?:Introduction|Related Work|Conclusions?))\s+(.*)$", text)
            if m and classify_heading(m.group(1)):
                flush()
                current = classify_heading(m.group(1))
                text = m.group(2)
            if len(text) < 25 and not re.search(r"[.!?]$", text):
                continue  # page numbers, captions fragments
            buf.append(text)
        if stop:
            break
    flush()
    doc.close()
    return sections


def ingest_pdf(pdf_path: str | Path, paper_id: str | None = None) -> list[dict]:
    paper_id = paper_id or Path(pdf_path).stem
    records = []
    pos = 0
    for section, text in extract_text_by_section(pdf_path):
        for sent in split_sentences(text):
            records.append({"paper_id": paper_id, "sentence_id": f"{paper_id}:{pos}", "sentence": sent,
                            "section": section, "position": pos})
            pos += 1
    return records


def ingest_dir(pdf_dir: str | Path, out_path: str | Path) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    failed = []
    with out_path.open("w", encoding="utf-8") as f:
        for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
            try:
                for rec in ingest_pdf(pdf):
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
            except Exception as e:  # keep going; log failures
                failed.append((pdf.name, str(e)))
    for name, err in failed:
        print(f"FAILED {name}: {err}", file=sys.stderr)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract section-tagged sentences from PDFs")
    ap.add_argument("pdf_dir")
    ap.add_argument("out_jsonl")
    a = ap.parse_args(argv)
    n = ingest_dir(a.pdf_dir, a.out_jsonl)
    print(f"wrote {n} sentences to {a.out_jsonl}")


if __name__ == "__main__":
    main()
