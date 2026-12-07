"""Load and validate gold CSVs in the templates of docs/PLAN.md section 8.

Invalid rows are reported, never fatal. Accepted inputs (DECISIONS D-078): paper IDs as a
DOI (with or without https://doi.org/) or an arXiv ID (with or without "arXiv:"); dates as
YYYY-MM-DD or DD-MM-YYYY; the domain as "scm"/"nlp" or the section 1 domain wording.
This module refuses to read data/gold/test (CLAUDE.md rule 8).
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from adapters.scholarly.ids import extract_arxiv_id, normalize_doi

GAP_COLUMNS = ["row_id", "labeler", "domain", "source_paper_id", "source_year", "gap_quote",
               "section", "gap_type", "closing_paper_id", "closing_paper_date",
               "what_closing_paper_shows", "status_guess", "confidence", "search_notes"]
IDEA_COLUMNS = ["idea_id", "labeler", "domain", "idea_text", "idea_type",
                "anticipating_paper_id", "target_row_id", "notes"]
GAP_TYPES = {"EXPLICIT", "IMPLICIT"}
STATUS_GUESSES = {"OPEN", "PARTIALLY_ADDRESSED", "CLOSED", "UNSURE"}
IDEA_TYPES = {"ANTICIPATED", "PARTIALLY_ANTICIPATED", "GAP_TARGETING"}  # D-184
NONE_FOUND = "NONE_FOUND"


@dataclass(frozen=True)
class PaperRef:
    kind: str  # "doi" or "arxiv"
    value: str

    def __str__(self) -> str:
        return f"{self.kind}:{self.value}"


@dataclass(frozen=True)
class GapRow:
    row_id: str
    labeler: str
    domain: str
    source_paper: PaperRef
    source_year: int
    gap_quote: str
    section: str
    gap_type: str
    closing_paper: PaperRef | None
    closing_paper_date: date | None
    what_closing_paper_shows: str
    status_guess: str
    confidence: int
    search_notes: str
    file: str
    line: int


@dataclass(frozen=True)
class IdeaRow:
    idea_id: str
    labeler: str
    domain: str
    idea_text: str
    idea_type: str
    anticipating_paper: PaperRef | None
    target_row_id: str | None
    notes: str
    file: str
    line: int


@dataclass(frozen=True)
class InvalidRow:
    file: str
    line: int
    row_id: str
    errors: list[str]


@dataclass
class LoadResult[T]:
    valid: list[T] = field(default_factory=list)
    invalid: list[InvalidRow] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    skipped: list[InvalidRow] = field(default_factory=list)  # placeholder rows


def parse_paper_ref(value: str | None) -> PaperRef | None:
    text = (value or "").strip()
    if not text or text.upper() == NONE_FOUND:
        return None
    doi = normalize_doi(text)
    if doi and not doi.startswith("10.48550/arxiv."):
        return PaperRef("doi", doi)
    arxiv = extract_arxiv_id(text)
    if arxiv and (doi or re.fullmatch(r"(?i)(arxiv:\s*)?[\w.\-/]+(v\d+)?", text)):
        return PaperRef("arxiv", arxiv)
    return None


def parse_date(value: str) -> date | None:
    text = value.strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def parse_domain(value: str) -> str | None:
    text = value.strip().lower()
    if text in {"scm", "nlp"}:
        return text
    if "supply chain" in text:
        return "scm"
    if "language model" in text or "retrieval" in text:
        return "nlp"
    return None


def count_sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def _guard(directory: Path) -> None:
    parts = [p.lower() for p in directory.resolve().parts]
    if any(a == "gold" and b == "test" for a, b in zip(parts, parts[1:], strict=False)):
        raise ValueError("Refusing to read data/gold/test (CLAUDE.md rule 8); "
                         "load only data/gold/dev")


def _load[T](directory: Path, pattern: str, columns: list[str], id_column: str,
             parse_row: Callable[[dict[str, str], list[str]], T | None],
             is_placeholder: Callable[[dict[str, str]], str | None] | None = None
             ) -> LoadResult[T]:
    _guard(directory)
    result: LoadResult[T] = LoadResult()
    seen: set[str] = set()
    for path in sorted(directory.glob(pattern)):
        result.files.append(path)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if [c.strip() for c in reader.fieldnames or []] != columns:
                result.invalid.append(InvalidRow(path.name, 1, "",
                                                 [f"header must be exactly: {','.join(columns)}"]))
                continue
            for line, raw in enumerate(reader, start=2):
                row = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
                errors: list[str] = []
                row_id = row.get(id_column, "")
                if row_id in seen:
                    errors.append(f"duplicate row_id {row_id}")
                seen.add(row_id)
                if is_placeholder is not None and (reason := is_placeholder(row)):
                    result.skipped.append(InvalidRow(path.name, line, row_id, [reason]))
                    continue
                parsed = parse_row({**row, "__file": path.name, "__line": str(line)}, errors)
                if errors or parsed is None:
                    result.invalid.append(InvalidRow(path.name, line, row_id, errors))
                else:
                    result.valid.append(parsed)
    return result


def _gap(row: dict[str, str], errors: list[str]) -> GapRow | None:
    for name in ("row_id", "labeler", "domain", "source_paper_id", "source_year", "gap_quote",
                 "section", "gap_type", "closing_paper_id", "status_guess", "confidence"):
        if not row[name]:
            errors.append(f"{name} is required")
    domain = parse_domain(row["domain"])
    if row["domain"] and domain is None:
        errors.append(f"domain {row['domain']!r} is neither scm nor nlp")
    source = parse_paper_ref(row["source_paper_id"])
    if row["source_paper_id"] and source is None:
        errors.append(f"source_paper_id {row['source_paper_id']!r} is not a DOI or arXiv ID")
    year = int(row["source_year"]) if row["source_year"].isdigit() else None
    if row["source_year"] and (year is None or not 1900 <= year <= 2100):
        errors.append(f"source_year {row['source_year']!r} is not a year")
    if row["gap_type"] and row["gap_type"] not in GAP_TYPES:
        errors.append(f"gap_type {row['gap_type']!r} must be EXPLICIT or IMPLICIT")
    if row["status_guess"] and row["status_guess"] not in STATUS_GUESSES:
        errors.append(f"status_guess {row['status_guess']!r} is not one of "
                      f"{sorted(STATUS_GUESSES)}")
    confidence = int(row["confidence"]) if row["confidence"].isdigit() else None
    if row["confidence"] and confidence not in {1, 2, 3}:
        errors.append(f"confidence {row['confidence']!r} must be 1, 2 or 3")
    closing: PaperRef | None = None
    closing_date: date | None = None
    if row["closing_paper_id"].upper() == NONE_FOUND:
        if row["closing_paper_date"]:
            errors.append("closing_paper_date must be empty when closing_paper_id is NONE_FOUND")
    elif row["closing_paper_id"]:
        closing = parse_paper_ref(row["closing_paper_id"])
        if closing is None:
            errors.append(f"closing_paper_id {row['closing_paper_id']!r} is not a DOI, an "
                          "arXiv ID or NONE_FOUND")
        closing_date = parse_date(row["closing_paper_date"])
        if closing_date is None:
            errors.append(f"closing_paper_date {row['closing_paper_date']!r} must be "
                          "YYYY-MM-DD or DD-MM-YYYY")
    if errors or domain is None or source is None or year is None or confidence is None:
        return None
    return GapRow(row["row_id"], row["labeler"], domain, source, year, row["gap_quote"],
                  row["section"], row["gap_type"], closing, closing_date,
                  row["what_closing_paper_shows"], row["status_guess"], confidence,
                  row["search_notes"], row["__file"], int(row["__line"]))


def _idea(row: dict[str, str], errors: list[str]) -> IdeaRow | None:
    for name in ("idea_id", "labeler", "domain", "idea_text", "idea_type"):
        if not row[name]:
            errors.append(f"{name} is required")
    domain = parse_domain(row["domain"])
    if row["domain"] and domain is None:
        errors.append(f"domain {row['domain']!r} is neither scm nor nlp")
    if row["idea_type"] and row["idea_type"] not in IDEA_TYPES:
        errors.append(f"idea_type {row['idea_type']!r} must be ANTICIPATED, "
                      "PARTIALLY_ANTICIPATED or GAP_TARGETING")
    sentences = count_sentences(row["idea_text"])
    if row["idea_text"] and not 3 <= sentences <= 5:
        errors.append(f"idea_text must be 3 to 5 sentences (found {sentences})")
    anticipating = parse_paper_ref(row["anticipating_paper_id"])
    if row["idea_type"] == "ANTICIPATED" and anticipating is None:
        errors.append("anticipating_paper_id must be a DOI or arXiv ID for ANTICIPATED ideas")
    if row["idea_type"] == "GAP_TARGETING" and row["anticipating_paper_id"]:
        errors.append("anticipating_paper_id must be empty for GAP_TARGETING ideas")
    if errors or domain is None:
        return None
    return IdeaRow(row["idea_id"], row["labeler"], domain, row["idea_text"], row["idea_type"],
                   anticipating, row["target_row_id"] or None, row["notes"], row["__file"],
                   int(row["__line"]))


def _gap_placeholder(row: dict[str, str]) -> str | None:
    """A template row: its source is not an arXiv ID or DOI, or its quote is empty."""
    if parse_paper_ref(row.get("source_paper_id")) is None:
        return "placeholder: source_paper_id is not an arXiv ID or DOI"
    if not row.get("gap_quote"):
        return "placeholder: empty gap_quote"
    return None


def load_gap_rows(directory: Path) -> LoadResult[GapRow]:
    """Every data/gold/dev/gaprows_*.csv; placeholder rows are skipped and counted."""
    return _load(directory, "gaprows_*.csv", GAP_COLUMNS, "row_id", _gap, _gap_placeholder)


def gold_summary(rows: list[GapRow], skipped: list[InvalidRow]) -> dict[str, int]:
    """Counts printed with every gold-based report (Phase 4B 0.2, V12, C9)."""
    return {"rows": len(rows), "skipped_placeholders": len(skipped),
            "unsure": sum(r.status_guess == "UNSURE" for r in rows),
            "confidence_1": sum(r.confidence == 1 for r in rows),
            "ai_drafted": sum("AI_DRAFTED" in r.search_notes for r in rows),
            "human_verified": sum(_human_verified(r.search_notes) for r in rows)}


def _human_verified(note: str) -> bool:
    match = re.search(r"HUMAN_VERIFIED:\s*(YES|NO)", note or "")
    return bool(match and match.group(1) == "YES")


@dataclass(frozen=True)
class GapRowInput:
    """The only fields of a dev gap row that non-eval code may read (Addendum 4 D1, A2):
    the source paper, the gap quote and the source year. The gold answer fields
    (closing paper, its date, the status guess and what it shows) are not carried."""

    row_id: str
    source_paper: PaperRef
    gap_quote: str
    source_year: int


GOLD_ANSWER_FIELDS = ("closing_paper", "closing_paper_date", "status_guess",
                      "what_closing_paper_shows")


def gap_row_ids(directory: Path) -> list[str]:
    return [row.row_id for row in load_gap_rows(directory).valid]


def gap_row_input(directory: Path, row_id: str) -> GapRowInput | None:
    for row in load_gap_rows(directory).valid:
        if row.row_id == row_id:
            return GapRowInput(row.row_id, row.source_paper, row.gap_quote, row.source_year)
    return None


def load_ideas(directory: Path) -> LoadResult[IdeaRow]:
    """Every data/gold/dev/ideas_*.csv; rows without idea text are skipped."""
    return _load(directory, "ideas_*.csv", IDEA_COLUMNS, "idea_id", _idea,
                 lambda row: None if row.get("idea_text") else "placeholder: empty idea_text")


def evaluation_basis(directory: Path) -> dict[str, int]:
    """The counts every report shows (Addendum 6 B3): dev gap rows with their
    HUMAN_VERIFIED, AI_DRAFTED and confidence-1 counts, and the number of dev ideas. Counts
    only; no gold answer leaves this function (D1)."""
    gaps = load_gap_rows(directory)
    counts = gold_summary(gaps.valid, gaps.skipped)
    return {**counts, "ideas": len(load_ideas(directory).valid)}
