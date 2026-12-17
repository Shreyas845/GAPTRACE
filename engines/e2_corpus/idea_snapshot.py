"""build_snapshot_for_idea: a corpus snapshot for an idea outside the prebuilt domains.

E1 formalizes the idea text; its search queries (topped up from the claims' facets) become the
seed queries of an ad-hoc domain spec. The normal corpus build then runs with OpenAlex,
Semantic Scholar and arXiv discovery, deduplication, the embedding relevance filter, a cap of
`limit` papers that have an abstract, open-access PDF download, parsing, chunking, embedding
and a new snapshot ID. A selected paper without parsed full text gets one abstract-only chunk
(the closure-pool rule, `pool._abstract_chunk`), so its abstract is retrievable and every quote
from it is marked abstract-only and capped at CLAIMED downstream (D-167). Nothing here assigns
a status; no gold row names this domain, so no gold paper is forced in.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from types import SimpleNamespace
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.db.models import (
    DocumentParseRow,
    DocumentRow,
    PaperMetadataRow,
    PaperRecordRow,
    SnapshotPaperRow,
    SnapshotRow,
)
from engines.common import EngineContext
from engines.e1_idea import E1Result, formalize_idea
from engines.e2_corpus.build import (
    BuildRequest,
    BuildServices,
    DomainSpec,
    build_bm25,
    build_corpus,
    embed_chunks,
)
from engines.e2_corpus.parse import PARSER_VERSION
from engines.e2_corpus.pool import _abstract_chunk

MIN_QUERIES = 4
MAX_QUERIES = 6
IDEA_SOURCES = ("openalex", "semantic_scholar", "arxiv")


@dataclass(frozen=True)
class IdeaSnapshotPlan:
    domain: str
    label: str
    queries: list[str]
    e1_method: str
    e1_domain: str | None = None


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def plan_queries(e1: E1Result) -> list[str]:
    """E1's queries first, then one query per claim from its facets, deduplicated (case and
    spacing ignored), at most MAX_QUERIES. Deterministic for a given E1 result."""
    out: list[str] = []
    seen: set[str] = set()

    def add(q: str) -> None:
        q = " ".join(q.split())
        if q and _norm(q) not in seen and len(out) < MAX_QUERIES:
            seen.add(_norm(q))
            out.append(q)

    for q in e1.queries:
        add(q)
    for claim in e1.profile.claims:
        if len(out) >= MAX_QUERIES:
            break
        add(" ".join(claim.facets) if claim.facets else claim.text)
    return out


def plan_for_idea(ctx: EngineContext, idea_text: str, llm: Any) -> IdeaSnapshotPlan:
    e1 = formalize_idea(ctx, idea_text, llm)
    queries = plan_queries(e1)
    digest = hashlib.sha256(" ".join(idea_text.split()).encode("utf-8")).hexdigest()[:10]
    label = "Idea snapshot: " + " ".join(idea_text.split())[:100]
    labels = e1.profile.domain_labels
    return IdeaSnapshotPlan(f"idea-{digest}", label, queries, e1.method,
                            labels[0].label if labels else None)


def finish_snapshot(svc: BuildServices, manifest: dict[str, Any], key: str,
                    info: dict[str, Any]) -> dict[str, Any]:
    """Abstract-only chunks for members without parsed full text (so retrieval reaches every
    member), BM25 rebuilt, and full-text counts read from the database written to
    manifest[key] (file and SnapshotRow). Returns that info."""
    sid = manifest["snapshot_id"]
    with Session(svc.engine) as session:
        members = list(session.scalars(select(SnapshotPaperRow.paper_id).where(
            SnapshotPaperRow.snapshot_id == sid)))
        with_full = set(session.scalars(
            select(DocumentRow.paper_id)
            .join(DocumentParseRow, DocumentParseRow.document_id == DocumentRow.document_id)
            .where(DocumentRow.paper_id.in_(members),
                   DocumentParseRow.parser_version == PARSER_VERSION,
                   DocumentParseRow.parse_status == "ok",
                   DocumentParseRow.has_full_text.is_(True))))
        titles = dict(session.execute(select(PaperRecordRow.paper_id, PaperRecordRow.title)
                                      .where(PaperRecordRow.paper_id.in_(members))).all())
        abstracts = dict(session.execute(
            select(PaperMetadataRow.paper_id, PaperMetadataRow.abstract)
            .where(PaperMetadataRow.paper_id.in_(members))).all())
    abstract_docs: list[str] = []
    for pid in sorted(set(members) - with_full):
        abstract = (abstracts.get(pid) or "").strip()
        if not abstract or pid not in titles:
            continue
        # _abstract_chunk reads only paper_id, title and abstract.
        paper = SimpleNamespace(paper_id=pid, title=titles[pid], abstract=abstract)
        did = _abstract_chunk(svc, paper)  # type: ignore[arg-type]
        if did:
            abstract_docs.append(did)
    embedded = embed_chunks(svc, abstract_docs) if abstract_docs else 0
    bm25_path = build_bm25(svc.engine, sid, svc.settings.snapshots_dir)
    info = {**info, "papers": len(members), "full_text_papers": len(with_full),
            "abstract_only_papers": len(abstract_docs),
            "no_text_papers": len(members) - len(with_full) - len(abstract_docs),
            "abstract_chunks_embedded": embedded,
            "providers_disabled_after_429": manifest["providers_disabled_after_429"]}
    manifest[key] = info
    manifest["bm25_path"] = str(bm25_path)
    path = svc.settings.snapshots_dir / sid / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    with Session(svc.engine) as session, session.begin():
        row = session.get(SnapshotRow, sid)
        if row is not None:
            row.manifest = manifest
    return info


def build_snapshot_for_idea(svc: BuildServices, plan: IdeaSnapshotPlan, as_of: date,
                            limit: int = 60) -> dict[str, Any]:
    if len(plan.queries) < MIN_QUERIES:
        svc.echo(f"      NOTE: E1 gave {len(plan.queries)} distinct queries "
                 f"(fewer than {MIN_QUERIES}); building with those")
    spec = DomainSpec(plan.domain, plan.label, plan.queries, sources=IDEA_SOURCES,
                      require_abstract=True)
    manifest = build_corpus(svc, BuildRequest(plan.domain, as_of, limit, with_citations=False,
                                              gold_dir=None), spec=spec)
    counts = manifest["counts"]
    sources_used = {name: counts.get(f"discovered_{name}", 0) for name in IDEA_SOURCES}
    info = finish_snapshot(svc, manifest, "idea_snapshot", {
        "kind": "idea_snapshot", "e1_method": plan.e1_method, "queries": plan.queries,
        "sources_used": sources_used, "citations": "skipped (idea snapshot)"})
    svc.echo(f"Idea snapshot {manifest['snapshot_id']}: {info['papers']} papers, "
             f"{info['full_text_papers']} full text, {info['abstract_only_papers']} "
             f"abstract only; sources {sources_used}")
    return manifest


__all__ = ["IdeaSnapshotPlan", "build_snapshot_for_idea", "finish_snapshot", "plan_for_idea",
           "plan_queries"]
