"""E4 evidence extraction (stub: cue-word rules instead of an LLM).

Every quote is checked against the stored chunk text by exact match; a quote that
fails is dropped (docs/PLAN.md section 3.3 step 3). Offsets are document offsets.
"""

import re
from collections.abc import Iterable, Mapping, Sequence

from contracts import Chunk, Document, EvidenceRecord, PaperRole
from contracts.enums import EvidenceType
from contracts.enums import PaperRole as Role
from contracts.ids import evidence_id
from engines.common import EngineContext

ENGINE = "e4_evidence"
VERSION = "0.1.0-stub"
EXTRACTOR_VERSION = "e4-cues-0.1"

CUES: dict[str, list[tuple[EvidenceType, re.Pattern[str]]]] = {
    Role.GAP_SOURCE.value: [
        (EvidenceType.FUTURE_WORK, re.compile(r"\bfuture work\b", re.I)),
        (EvidenceType.LIMITATION,
         re.compile(r"\b(limitation|only on|only english|not measured|untested|assumes)\b",
                    re.I)),
    ],
    Role.COMPETITOR.value: [
        (EvidenceType.CONTRIBUTION, re.compile(r"^we\b", re.I)),
    ],
    Role.CLOSURE_CANDIDATE.value: [
        (EvidenceType.RESULT, re.compile(r"\b(we show|reduces|improves|stays within)\b", re.I)),
    ],
}


def sentence_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"[^\s][^.!?]*[.!?]", text)]


def quote_matches(chunk: Chunk, quote: str, doc_start: int, doc_end: int) -> bool:
    """True when the quote is exactly the stored source text at these document offsets."""
    if not (chunk.char_start <= doc_start < doc_end <= chunk.char_end):
        return False
    return chunk.text[doc_start - chunk.char_start:doc_end - chunk.char_start] == quote


def extract(ctx: EngineContext, chunks: Iterable[Chunk], roles: Sequence[PaperRole],
            documents: Mapping[str, Document],
            done: set[tuple[str, str]]) -> tuple[list[EvidenceRecord], set[tuple[str, str]]]:
    """Extract evidence for every (chunk, role) pair not in `done`."""
    roles_by_paper: dict[str, set[str]] = {}
    for r in roles:
        roles_by_paper.setdefault(r.paper_id, set()).add(r.role)
    out: dict[str, EvidenceRecord] = {}
    processed = set(done)
    for chunk in chunks:
        for role in sorted(roles_by_paper.get(chunk.paper_id, set())):
            if (chunk.chunk_id, role) in processed:
                continue
            processed.add((chunk.chunk_id, role))
            doc = documents[chunk.document_id]
            for start, end in sentence_spans(chunk.text):
                quote = chunk.text[start:end]
                for evidence_type, pattern in CUES.get(role, []):
                    if not pattern.search(quote):
                        continue
                    doc_start, doc_end = chunk.char_start + start, chunk.char_start + end
                    if not quote_matches(chunk, quote, doc_start, doc_end):
                        continue
                    eid = evidence_id(chunk.chunk_id, evidence_type.value, doc_start, doc_end,
                                      EXTRACTOR_VERSION)
                    out[eid] = EvidenceRecord(
                        evidence_id=eid, paper_id=chunk.paper_id, chunk_id=chunk.chunk_id,
                        evidence_type=evidence_type, quote=quote, char_start=doc_start,
                        char_end=doc_end, quote_verified=True,
                        abstract_only=not doc.has_full_text, extractor_version=EXTRACTOR_VERSION,
                        confidence=0.5, **ctx.prov(ENGINE, VERSION, stub=True))
                    break
    return list(out.values()), processed
