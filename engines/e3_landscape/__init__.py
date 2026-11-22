"""E3 landscape: descriptive counts and coverage only, no score of any kind. It has no
contract in section 4.1, so the result lives in workflow state and the report (D-062)."""

from collections import Counter
from collections.abc import Sequence
from typing import Any

from contracts import Chunk, Document, PaperRecord, PaperRole

ENGINE = "e3_landscape"
VERSION = "0.1.0-stub"


def describe(papers: Sequence[PaperRecord], roles: Sequence[PaperRole],
             documents: Sequence[Document], chunks: Sequence[Chunk]) -> dict[str, Any]:
    years = Counter(str(p.published_date.year) if p.published_date else "unknown" for p in papers)
    return {
        "papers_by_year": dict(sorted(years.items())),
        "papers_by_role": dict(sorted(Counter(r.role for r in roles).items())),
        "coverage": {
            "papers": len(papers),
            "documents_with_full_text": sum(d.has_full_text for d in documents),
            "documents_abstract_only": sum(not d.has_full_text for d in documents),
            "chunks": len(chunks),
        },
    }
