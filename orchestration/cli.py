"""`gaptrace` command line (DECISIONS D-053)."""

import json
import random
import time
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import httpx
import typer
from pydantic import BaseModel
from sqlalchemy import Engine, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from adapters.http_client import HttpError
from contracts import PaperRecord
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, PROVIDER_NAMES, get_settings
from core.db import make_engine, repository
from core.db.models import (
    ChunkRow,
    CitationEdgeRow,
    DocumentTextRow,
    PaperRecordRow,
    SnapshotPaperRow,
    SnapshotRow,
)
from core.llm import (
    CallBudgetExhausted,
    LLMValidationError,
    NoProviderAvailable,
    load_prompt,
)
from core.logging import configure_logging
from engines.common import EngineContext
from engines.e2_corpus.build import (
    BuildRequest,
    BuildServices,
    BuildState,
    CitedPaper,
    backfill_citations,
    build_corpus,
    fetch_citations_for,
    load_domains,
)
from engines.e2_corpus.retrieval import Retriever, SearchFilters, SnapshotRetriever, latest_snapshot
from eval.gold_loaders import load_gap_rows, load_ideas, parse_paper_ref
from eval.retrieval_eval import (
    EVALUABLE,
    PROXY_NOTE,
    evaluate_rows,
    recall_summary,
    resolve_paper,
)
from orchestration.runner import run_pipeline
from orchestration.services import (
    make_embedder,
    make_http,
    make_llm,
    make_reranker,
    make_scholarly_clients,
    usage_ledger,
)

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="GapTrace: gap verification and idea assessment.")


class Profile(StrEnum):
    fast = "fast"
    full = "full"


class LLMMode(StrEnum):
    mock = "mock"
    real = "real"


def _idea_text(idea_file: Path | None, idea_id: str | None,
               gold_dir: Path | None = None) -> str:
    if (idea_file is None) == (idea_id is None):
        raise typer.BadParameter("give exactly one of --idea-file or --idea-id")
    if idea_file is not None:
        return idea_file.read_text(encoding="utf-8")
    ideas = load_ideas(gold_dir or get_settings().gold_dev_dir).valid  # read only (C9)
    match = [i for i in ideas if i.idea_id == idea_id]
    if not match:
        raise typer.BadParameter(f"no dev idea {idea_id!r}")
    return match[0].idea_text


@app.command()
def run(
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"],
                                            help="As-of date, YYYY-MM-DD.")],
    idea_file: Annotated[Path | None, typer.Option(exists=True, dir_okay=False, readable=True,
                                                   help="Text file with the idea.")] = None,
    idea_id: Annotated[str | None, typer.Option(
        help="A dev idea ID from data/gold/dev (read only), instead of --idea-file.")] = None,
    profile: Annotated[Profile, typer.Option(help="Depth profile.")] = Profile.fast,
    db: Annotated[bool, typer.Option("--db/--no-db",
                                     help="Store every record in Postgres.")] = True,
    runs_dir: Annotated[Path | None, typer.Option(help="Where run folders go.")] = None,
    snapshot: Annotated[str | None, typer.Option(
        help="Retrieve from this corpus snapshot instead of the fixture mock.")] = None,
    llm: Annotated[LLMMode, typer.Option(
        help="real: E1 and E4 call the providers in .env (needs --snapshot).")] = LLMMode.mock,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget for this run (default: the profile's max_llm_calls).")] = None,
) -> None:
    """Run the workflow and write a run folder named by run ID. E5-E8 are still stubs, so
    their records are flagged is_mock and report export is refused."""
    text = _idea_text(idea_file, idea_id)
    try:
        outcome = run_pipeline(idea_text=text, as_of=as_of.date(), profile=profile.value,
                               runs_dir=runs_dir, store_db=db, snapshot_id=snapshot,
                               real_llm=llm is LLMMode.real, max_calls=max_calls,
                               idea_id=idea_id)
    except OperationalError:
        typer.echo("Database not reachable. Start it with: docker compose up -d "
                   "(or pass --no-db).", err=True)
        raise typer.Exit(1) from None
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None

    summary = outcome.summary
    counts = summary["record_counts"]
    typer.echo(f"Run {outcome.run_id} finished (profile {profile.value}, "
               f"as of {as_of.date()}, mock run: {summary['is_mock']})")
    typer.echo(f"Run folder: {outcome.run_dir}")
    typer.echo(f"E1: method {summary['e1']['method']}, {len(outcome.idea.claims)} claims, "
               f"{len(summary['e1']['queries'])} queries"
               + (f" (LLM failure: {summary['e1']['llm_failure']})"
                  if summary['e1']['llm_failure'] else ""))
    e4 = summary.get("e4") or {}
    if e4:
        typer.echo(f"E4: {e4['papers']} papers, {e4['llm_calls']} LLM calls, "
                   f"{e4['proposed']} quotes proposed, {e4['stored']} stored, "
                   f"{e4['dropped_unverified']} dropped as unverified "
                   f"(verification {e4['verification_rate']:.0%})"
                   + (f"; stopped: {e4['budget_stop']}" if e4.get("budget_stop") else ""))
    for provider, row in summary["llm_calls"].items():
        typer.echo(f"LLM {provider}: {row['calls']} calls, {row['cache_hits']} cache hits, "
                   f"{row['tokens']} tokens")
    typer.echo(f"Records: {sum(counts.values())} objects across {len(counts)} contract types; "
               f"{summary['mock_records']} have is_mock=true")
    for name, n in counts.items():
        typer.echo(f"  {name}: {n}")
    for v in outcome.final_verdicts:
        typer.echo(f"Gap {v.gap_id}: {v.status} after {v.search_rounds} targeted round(s)")
    typer.echo(f"Stored in database: {'yes' if outcome.stored_in_db else 'no (--no-db)'}")
    typer.echo(outcome.export_message)


@app.command("list-models")
def list_models(
    provider: Annotated[str, typer.Option(help=f"One of: {', '.join(PROVIDER_NAMES)}")],
) -> None:
    """List the model IDs a provider offers to the first key in .env, for pinning."""
    config = get_settings().provider_config(provider)
    if not config.keys:
        typer.echo(f"No key configured for {provider}.", err=True)
        raise typer.Exit(1)
    response = httpx.get(f"{config.base_url.rstrip('/')}/models", timeout=30.0,
                         headers={"Authorization": f"Bearer {config.keys[0].get_secret_value()}"})
    if response.status_code != 200:
        typer.echo(f"{provider} returned HTTP {response.status_code}.", err=True)
        raise typer.Exit(1)
    for model in sorted(m["id"] for m in response.json().get("data", [])):
        typer.echo(model)


# --- Phase 3: LLM setup ----------------------------------------------------------------------


class SmokeAnswer(BaseModel):
    sum: int


@app.command("smoke-llm")
def smoke_llm() -> None:
    """One tiny structured call per configured provider, then the same call again to show a
    cache hit. Prints provider, model, ok or failed, latency and tokens; never keys."""
    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    llm = make_llm(settings, max_calls=20, command="smoke-llm")
    prompt = load_prompt("smoke", "v1")
    messages = [{"role": "user", "content": prompt.render(
        task="Add 2 and 3 and return the result in the field sum.")}]
    for name in PROVIDER_NAMES:
        config = settings.provider_config(name)
        if not config.keys or not config.model:
            typer.echo(f"{name:17s} skipped ({'no key' if not config.keys else 'no model'})")
            continue
        for attempt in ("first", "repeat"):
            try:
                r = llm.structured(messages, SmokeAnswer, schema_version="smoke-v1",
                                   providers=[name], prompt=prompt)
            except (NoProviderAvailable, LLMValidationError, CallBudgetExhausted) as exc:
                typer.echo(f"{name:17s} {config.model:34s} {attempt:6s} failed  {exc}")
                break
            typer.echo(f"{name:17s} {config.model:34s} {attempt:6s} ok      sum={r.value.sum} "
                       f"latency={r.latency_s:.2f}s tokens={r.total_tokens} "
                       f"cache_hit={r.cached}")


@app.command("llm-usage")
def llm_usage() -> None:
    """LLM calls per provider and in total, from the shared usage ledger."""
    ledger = usage_ledger(get_settings())
    if not ledger.exists():
        typer.echo("No LLM calls recorded yet.")
        return
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
    calls: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    by_command: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    for row in rows:
        if row.get("skipped") or row.get("is_mock"):
            continue
        if row.get("failed"):
            failures[row["provider"]] += 1
            continue
        provider = row["provider"]
        if row.get("cached"):
            hits[provider] += 1
        else:
            calls[provider] += 1
            tokens[provider] += int(row.get("total_tokens") or 0)
            by_command[row.get("command") or "-"] += 1
    typer.echo(f"{'provider':17s} {'answered':>8} {'cache hits':>10} {'failed':>6} "
               f"{'tokens':>9}")
    for provider in sorted(set(calls) | set(hits) | set(failures)):
        typer.echo(f"{provider:17s} {calls[provider]:>8} {hits[provider]:>10} "
                   f"{failures[provider]:>6} {tokens[provider]:>9}")
    typer.echo(f"{'total':17s} {sum(calls.values()):>8} {sum(hits.values()):>10} "
               f"{sum(failures.values()):>6} {sum(tokens.values()):>9}")
    typer.echo("answered = requests sent that returned content; failed = requests sent that got "
               "429, 5xx or a transport error (logged from 2026-11-26 01:00 local).")
    typer.echo("Calls by command: " + ", ".join(f"{k}={v}" for k, v in sorted(by_command.items())))


# --- Phase 2: corpus and retrieval -----------------------------------------------------------


def _engine() -> Engine:
    return make_engine(get_settings().database_url)


def _ctx(profile: Profile, as_of: date, run_id: str, snapshot_id: str) -> EngineContext:
    return EngineContext(run_id=run_id, as_of=as_of, is_mock=False,
                         profile=PROFILES[profile.value], corpus_snapshot_id=snapshot_id)


def _snapshot(engine: Engine, snapshot: str | None, domain: str | None) -> str:
    if snapshot:
        return snapshot
    found = latest_snapshot(engine, domain) if domain else None
    if found is None:
        typer.echo("No snapshot found; build one with: uv run gaptrace build-corpus "
                   "--domain nlp --snapshot-as-of 2026-12-01 --profile fast --limit 60", err=True)
        raise typer.Exit(1)
    return found


@app.command("smoke-scholarly")
def smoke_scholarly() -> None:
    """One live request per scholarly provider; prints ok or fail with a sample title."""
    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    openalex, s2, crossref = make_scholarly_clients(settings, make_http(settings, cache=False))
    typer.echo(f"OpenAlex contact email: {'set' if settings.openalex_contact_email else 'not set'}"
               f"; key: {'set' if settings.openalex_api_key.get_secret_value() else 'not set'}")
    typer.echo("Semantic Scholar key: "
               f"{'set' if settings.semantic_scholar_api_key.get_secret_value() else 'not set'}"
               f"; Crossref contact email: "
               f"{'set' if settings.crossref_contact_email else 'not set'}")
    checks: list[tuple[str, Callable[[], str | None]]] = [
        ("openalex", lambda: next((p.title for p in openalex.search(
            "retrieval-augmented generation", limit=1)), None)),
        ("semantic_scholar", lambda: next((p.title for p in s2.search(
            "retrieval-augmented generation", limit=1)), None)),
        ("crossref", lambda: next(iter(crossref.search_titles(
            "retrieval-augmented generation", rows=1)), None)),
    ]
    failed = 0
    for name, check in checks:
        try:
            title = check()
        except HttpError as exc:
            failed += 1
            typer.echo(f"{name:17s} fail  HTTP {exc.status}")
            continue
        if title:
            typer.echo(f"{name:17s} ok    {title}")
        else:
            failed += 1
            typer.echo(f"{name:17s} fail  empty response")
    raise typer.Exit(1 if failed else 0)


@app.command("build-corpus")
def build_corpus_command(
    domain: Annotated[str, typer.Option(help="Domain from data/snapshots/domains.yaml.")],
    snapshot_as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"])],
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    limit: Annotated[int, typer.Option(help="Papers in the snapshot (gold papers included).")] = 60,
    citations: Annotated[bool, typer.Option("--citations/--no-citations")] = True,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget (C6). This command makes no LLM calls.")] = None,
) -> None:
    """Build a corpus snapshot: discover, dedup, filter, fetch OA PDFs, parse, chunk, embed,
    index and write a manifest. Rerunning resumes; every stage is idempotent."""
    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    if domain not in load_domains(settings.domains_file):
        typer.echo(f"Unknown domain {domain!r}; see {settings.domains_file}", err=True)
        raise typer.Exit(1)
    http = make_http(settings)
    openalex, s2, crossref = make_scholarly_clients(settings, http)
    embedder = make_embedder(settings)
    svc = BuildServices(settings=settings, profile=PROFILES[profile.value], engine=_engine(),
                        openalex=openalex, s2=s2, crossref=crossref, http=http,
                        embedder=embedder, echo=typer.echo, today=date.today(),
                        run_id=new_run_id())
    manifest = build_corpus(svc, BuildRequest(domain, snapshot_as_of.date(), limit, citations,
                                              settings.gold_dev_dir))
    typer.echo(f"Snapshot {manifest['snapshot_id']} ({domain}, as of "
               f"{manifest['snapshot_as_of']}, profile {manifest['profile']})")
    for name, value in manifest["counts"].items():
        typer.echo(f"  {name}: {value}")
    typer.echo(f"  open-access full-text share (OA PDF location): "
               f"{manifest['open_access_full_text_share']:.0%}")
    typer.echo(f"  parsed full-text share (parse ok / selected): "
               f"{manifest['parsed_full_text_share']:.0%}")
    typer.echo(f"  quarantined: {len(manifest['quarantine'])}; parse failures: "
               f"{len(manifest['parse_failures'])}; gold papers missing: "
               f"{manifest['gold_missing'] or 'none'}")


@app.command()
def search(
    query: Annotated[list[str], typer.Option(help="Query text; repeat for several queries.")],
    domain: Annotated[str | None, typer.Option(help="Use this domain's latest snapshot.")] = None,
    snapshot: Annotated[str | None, typer.Option()] = None,
    as_of: Annotated[datetime | None, typer.Option(formats=["%Y-%m-%d"])] = None,
    section_type: Annotated[list[str] | None,
                            typer.Option(help="Only these section types.")] = None,
    top: Annotated[int, typer.Option(help="Hits to print per query.")] = 10,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
) -> None:
    """Hybrid search (BM25 + dense, RRF, cross-encoder rerank) over a snapshot."""
    settings = get_settings()
    engine = _engine()
    sid = _snapshot(engine, snapshot, domain)
    retriever = SnapshotRetriever(engine, sid, make_embedder(settings), make_reranker(settings),
                                  query_instruction=settings.embedder_query_instruction)
    ctx = _ctx(profile, (as_of or datetime.now()).date(), new_run_id(), sid)
    filters = SearchFilters(as_of=as_of.date() if as_of else None,
                            section_types=frozenset(section_type) if section_type else None)
    for text_ in query:
        found = retriever.search(ctx, text_, filters)
        typer.echo(f"\nQuery: {text_}  ({len(found.hits)} hits from {sid})")
        typer.echo(f"{'#':>2} {'channel':7} {'bm25':>7} {'dense':>6} {'rrf':>4} {'rerank':>7}  "
                   "paper / section / page")
        for i, hit in enumerate(found.hits[:top], start=1):
            chunk, paper = found.chunks[hit.chunk_id], found.papers[hit.paper_id]
            bm25 = f"{hit.bm25:7.2f}" if hit.bm25 is not None else f"{'-':>7}"
            dense = f"{hit.dense:6.3f}" if hit.dense is not None else f"{'-':>6}"
            typer.echo(f"{i:>2} {hit.channel:7} {bm25} {dense} {hit.rrf_rank or 0:>4} "
                       f"{hit.rerank_score or 0:7.3f}  {paper.title[:70]} / "
                       f"{(chunk.section or '-')[:40]} / p.{chunk.page_start}")


@app.command("verify-offsets")
def verify_offsets(
    sample: Annotated[int, typer.Option(help="Random chunks to check.")] = 20,
    domain: Annotated[str | None, typer.Option()] = None,
    snapshot: Annotated[str | None, typer.Option()] = None,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """Check that chunk text equals canonical_text[char_start:char_end] exactly."""
    engine = _engine()
    sid = _snapshot(engine, snapshot, domain)
    with Session(engine) as session:
        members = select(SnapshotPaperRow.paper_id).where(SnapshotPaperRow.snapshot_id == sid)
        snapshot_row = session.get(SnapshotRow, sid)
        chunker = (snapshot_row.manifest or {}).get("chunker_version") if snapshot_row else None
        query = (select(ChunkRow.chunk_id, ChunkRow.text, ChunkRow.char_start, ChunkRow.char_end,
                        DocumentTextRow.text)
                 .join(DocumentTextRow, (DocumentTextRow.document_id == ChunkRow.document_id)
                       & (DocumentTextRow.parser_version == ChunkRow.parser_version))
                 .where(ChunkRow.paper_id.in_(members)))
        if chunker:
            query = query.where(ChunkRow.chunker_version == chunker)
        rows = session.execute(query).all()
    picked = random.Random(seed).sample(rows, min(sample, len(rows)))
    exact = sum(1 for _, chunk_text, start, end, canonical in picked
                if canonical[start:end] == chunk_text)
    typer.echo(f"Snapshot {sid}: {exact}/{len(picked)} sampled chunks match their canonical "
               f"text offsets exactly ({exact / len(picked):.0%})" if picked else
               f"Snapshot {sid} has no chunks")
    raise typer.Exit(0 if picked and exact == len(picked) else 1)


@app.command()
def landscape(
    snapshot: Annotated[str | None, typer.Option(help="Snapshot ID.")] = None,
    domain: Annotated[str | None, typer.Option(help="Latest snapshot of this domain.")] = None,
    output: Annotated[Path | None, typer.Option(help="Also write the JSON here.")] = None,
) -> None:
    """E3: descriptive statistics of a snapshot (papers per year, source mix, open-access
    share, top TF-IDF terms, citation counts). No scores of any kind."""
    from engines.e3_landscape.snapshot import snapshot_landscape

    engine = _engine()
    sid = _snapshot(engine, snapshot, domain)
    data = snapshot_landscape(engine, sid)
    typer.echo(data["label"])
    typer.echo(f"Snapshot {sid}: {data['papers']} papers "
               f"({data['gold_forced_papers']} force-included from the dev gold set)")
    typer.echo("Papers per year: " + ", ".join(f"{y} {n}"
                                               for y, n in data["papers_per_year"].items()))
    typer.echo("Source mix: " + ", ".join(f"{k} {n}" for k, n in data["source_mix"].items()))
    oa = data["open_access"]
    typer.echo(f"Open access (any OA location): {oa['papers']} of {data['papers']}"
               + (f" ({oa['share']:.0%})" if oa["share"] is not None else "")
               + f"; with an OA PDF URL: {oa['with_oa_pdf_url']}")
    typer.echo("Top TF-IDF terms (title + abstract): " + ", ".join(
        f"{t['term']} ({t['documents']})" for t in data["top_terms_tfidf"]))
    dist = data["citation_count_distribution"]
    typer.echo("Citation counts: " + ", ".join(f"{k}: {n}" for k, n in dist["buckets"].items())
               + f"; no count for {dist['papers_without_count']}")
    if "quantiles" in dist:
        typer.echo("  quantiles: " + ", ".join(f"{k} {v:g}" for k, v in dist["quantiles"].items()))
    if output is not None:
        output.write_text(json.dumps(data, indent=2), encoding="utf-8")
        typer.echo(f"Wrote {output}")


def _build_services(profile: Profile, command: str) -> BuildServices:
    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    http = make_http(settings)
    openalex, s2, crossref = make_scholarly_clients(settings, http)
    return BuildServices(settings=settings, profile=PROFILES[profile.value], engine=_engine(),
                         openalex=openalex, s2=s2, crossref=crossref, http=http,
                         embedder=make_embedder(settings), echo=typer.echo, today=date.today(),
                         run_id=new_run_id())


@app.command()
def citing(
    paper: Annotated[str, typer.Option(help="DOI or arXiv ID of a snapshot paper.")],
    domain: Annotated[str | None, typer.Option()] = None,
    snapshot: Annotated[str | None, typer.Option()] = None,
    source: Annotated[str, typer.Option(help="auto, semantic_scholar or openalex.")] = "auto",
    sample: Annotated[int, typer.Option(help="Citers to print.")] = 5,
    refresh: Annotated[bool, typer.Option(
        help="Fetch even when edges are stored; existing edges are kept, new ones added.")]
        = False,
) -> None:
    """Fetch and store citing papers of one snapshot paper (Semantic Scholar, else OpenAlex)
    and print counts and a sample of citers with their dates."""
    svc = _build_services(Profile.fast, "citing")
    sid = _snapshot(svc.engine, snapshot, domain)
    ref = parse_paper_ref(paper)
    found = resolve_paper(svc.engine, sid, ref) if ref else None
    if found is None:
        typer.echo(f"{paper} is not in snapshot {sid}", err=True)
        raise typer.Exit(1)
    with Session(svc.engine) as session:
        record = repository.load_in(session, PaperRecord, "paper_id", [found[0]])[0]
        have = session.scalar(select(func.count()).select_from(CitationEdgeRow).where(
            CitationEdgeRow.cited_paper_id == record.paper_id,
            *([CitationEdgeRow.provider == source] if source != "auto" else [])))
    state = BuildState(echo=typer.echo)
    used = None
    if refresh or not have:
        used, _ = fetch_citations_for(svc, CitedPaper.of(record), state, source=source)
    with Session(svc.engine) as session:
        edges = session.scalars(select(CitationEdgeRow).where(
            CitationEdgeRow.cited_paper_id == record.paper_id)).all()
        titles = dict(session.execute(select(PaperRecordRow.paper_id, PaperRecordRow.title).where(
            PaperRecordRow.paper_id.in_([e.citing_paper_id for e in edges]))).all())
    by_source = Counter(e.provider for e in edges)
    fetched_note = ("nothing (already stored)" if have and not refresh
                    else "nothing (fetch failed)")
    typer.echo(f"{record.title} ({paper}, OpenAlex {record.openalex_id}): {len(edges)} citing "
               f"papers stored; by source {dict(by_source)}; fetched now from: "
               f"{used or fetched_note}; date_suspect: "
               f"{sum(e.date_suspect for e in edges)}; with contexts: "
               f"{sum(e.has_contexts for e in edges)}; contexts available: "
               f"{sum(e.contexts_available for e in edges)}")
    if state.provider_failures:
        typer.echo(f"provider failures: {state.provider_failures[:3]}")
    trusted = sorted((e for e in edges if not e.date_suspect and e.citing_date),
                     key=lambda e: e.citing_date or date.min, reverse=True)
    for e in trusted[:sample]:
        typer.echo(f"  {e.citing_date}  [{e.provider}, {e.date_source}]  "
                   f"{(titles.get(e.citing_paper_id) or '')[:90]}")


@app.command("backfill-citations")
def backfill_citations_command(
    snapshot: Annotated[str, typer.Option(help="Snapshot whose papers to backfill.")],
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget (C6). This command makes no LLM calls.")] = None,
) -> None:
    """Add Semantic Scholar contexts and intents to stored edges and add missing edges.
    Idempotent; needs SEMANTIC_SCHOLAR_API_KEY; stops using Semantic Scholar after repeated
    HTTP 429s."""
    svc = _build_services(Profile.fast, "backfill-citations")
    with Session(svc.engine) as session:
        members = select(SnapshotPaperRow.paper_id).where(SnapshotPaperRow.snapshot_id == snapshot)
        papers = session.scalars(select(PaperRecordRow.paper_id).where(
            PaperRecordRow.paper_id.in_(members))).all()
        records = repository.load_in(session, PaperRecord, "paper_id", papers)
    result = backfill_citations(svc, [CitedPaper.of(r) for r in records],
                                BuildState(echo=typer.echo))
    typer.echo(f"Snapshot {snapshot}: {result}")


@app.command("eval-retrieval")
def eval_retrieval(
    k: Annotated[int, typer.Option()] = 20,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget (C6). This command makes no LLM calls.")] = None,
) -> None:
    """Rank of each dev row's closing paper when querying with its gap quote."""
    settings = get_settings()
    loaded = load_gap_rows(settings.gold_dev_dir) if settings.gold_dev_dir.exists() else None
    if loaded is None or not loaded.files:
        typer.echo("no gold rows found")
        raise typer.Exit(0)
    for bad in loaded.invalid:
        typer.echo(f"invalid row {bad.file}:{bad.line} {bad.row_id}: {'; '.join(bad.errors)}")
    if not loaded.valid:
        typer.echo("no gold rows found")
        raise typer.Exit(0)
    engine = _engine()
    domains = sorted({r.domain for r in loaded.valid})
    snapshots = {d: latest_snapshot(engine, d) for d in domains}
    embedder, reranker = make_embedder(settings), make_reranker(settings)
    retrievers: dict[str, Retriever] = {
        d: SnapshotRetriever(engine, s, embedder, reranker,
                             query_instruction=settings.embedder_query_instruction)
        for d, s in snapshots.items() if s}
    run_id = new_run_id()
    results = evaluate_rows(
        loaded.valid, snapshots=snapshots, retrievers=retrievers, engine=engine, k=k,
        make_ctx=lambda as_of: _ctx(profile, as_of, run_id, "eval"))
    typer.echo(f"{'row':8} {'domain':6} {'closing paper':22} {'as of':10} {'rank':>5}  status")
    for r in results:
        typer.echo(f"{r.row_id:8} {r.domain:6} {r.closing:22} {str(r.as_of or '-'):10} "
                   f"{r.paper_rank or '-':>5}  {r.status} {r.detail}")
    n, recall = recall_summary(results, k)
    ranks = [r.paper_rank for r in results if r.status in EVALUABLE]
    mrr = sum(1 / x for x in ranks if x) / len(ranks) if ranks else 0.0
    typer.echo(f"Closing-paper recall@{k} (paper level): {recall:.2f} over {n} rows; "
               f"MRR {mrr:.2f}. Snapshots: {snapshots}")
    typer.echo(PROXY_NOTE)


def _domain_snapshots(engine: Engine, nlp: str | None, scm: str | None) -> dict[str, str]:
    chosen = {"nlp": nlp or latest_snapshot(engine, "nlp"),
              "scm": scm or latest_snapshot(engine, "scm")}
    return {d: s for d, s in chosen.items() if s}


def _eval_dir(run_id: str) -> Path:
    path = get_settings().runs_dir / "eval" / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


@app.command("eval-e4")
def eval_e4(
    llm: Annotated[LLMMode, typer.Option(
        help="real: run the LLM extractor too; mock: regex baseline only.")] = LLMMode.real,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget (default: the profile's max_llm_calls, 400 on fast).")] = None,
    nlp_snapshot: Annotated[str | None, typer.Option(help="Default: latest nlp.")] = None,
    scm_snapshot: Annotated[str | None, typer.Option(help="Default: latest scm.")] = None,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
) -> None:
    """F2: GAP_SOURCE recovery on the dev gap rows (LLM vs regex baseline). Reads only
    data/gold/dev; never data/gold/test."""
    from adapters.mocks import MockEmbedder, MockReranker
    from eval.e4_eval import NEAR_MISS_OVERLAP, RECOVERY_OVERLAP, evaluate_rows, summarize

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    loaded = load_gap_rows(settings.gold_dev_dir)
    for bad in loaded.invalid:
        typer.echo(f"invalid row {bad.file}:{bad.line} {bad.row_id}: {'; '.join(bad.errors)}")
    engine = _engine()
    snapshots = _domain_snapshots(engine, nlp_snapshot, scm_snapshot)
    retrievers = {d: SnapshotRetriever(engine, s, MockEmbedder(dim=settings.embedding_dim),
                                       MockReranker()) for d, s in snapshots.items()}
    run_id = new_run_id()
    depth = PROFILES[profile.value]
    client = (make_llm(settings, max_calls=max_calls or depth.max_llm_calls,
                       command="eval-e4")
              if llm is LLMMode.real else None)

    def resolve(snapshot_id: str, row: object) -> str | None:
        found = resolve_paper(engine, snapshot_id, row.source_paper)  # type: ignore[attr-defined]
        return found[0] if found else None

    results = evaluate_rows(
        loaded.valid, retrievers=retrievers, resolve=resolve,
        make_ctx=lambda: _ctx(profile, date.today(), run_id, "eval-e4"), llm=client,
        max_chunks=depth.e4_chunks_per_paper, max_items=depth.e4_candidates_per_paper)
    typer.echo(f"Snapshots: {snapshots}; recovery = token overlap >= {RECOVERY_OVERLAP}")
    typer.echo(f"{'row':8} {'dom':4} {'source':24} {'status':22} {'in text':7} {'in sel':6} "
               f"{'llm n':>5} {'llm ov':>6} {'rx n':>4} {'rx ov':>5}")
    for r in results:
        def cell(m: object, attr: str) -> str:
            if m is None:
                return "-"
            value = getattr(m, attr)
            return f"{value:.2f}" if isinstance(value, float) else str(len(value))
        typer.echo(f"{r.row_id:8} {r.domain:4} {r.source:24} {r.status:22} "
                   f"{str(r.gold_in_canonical)[:5]:7} {str(r.gold_in_selected_chunks)[:5]:6} "
                   f"{cell(r.llm, 'candidates'):>5} {cell(r.llm, 'best_overlap'):>6} "
                   f"{cell(r.regex, 'candidates'):>4} {cell(r.regex, 'best_overlap'):>5}")
    typer.echo(f"Near misses (overlap {NEAR_MISS_OVERLAP}-{RECOVERY_OVERLAP}) and failures:")
    for r in results:
        for name, m in (("llm", r.llm), ("regex", r.regex)):
            if m is not None and not m.recovered and m.best_quote:
                typer.echo(f"  {r.row_id} {name} best {m.best_overlap:.2f}: {m.best_quote[:160]!r}")
            if m is not None and (m.error or m.stats.failure_reasons):
                typer.echo(f"  {r.row_id} {name} error: {m.error or m.stats.failure_reasons[0]}")
    summary = summarize(results)
    for name in ("llm", "regex_baseline"):
        m = summary[name]
        typer.echo(f"{name}: recovered {m['recovered']}/{m['rows']}, near misses "
                   f"{m['near_misses']}, candidates per paper {m['candidates_per_paper']}, "
                   f"proposed {m['proposed']}, dropped unverified {m['dropped_unverified']} "
                   f"(drop rate {m['drop_rate']:.1%}), stored quotes verified "
                   f"{m['verification']} ({m['verification_rate']:.0%}), LLM calls "
                   f"{m['llm_calls']}, LLM failures {m['llm_failures']}")
    literal = sum("HUMAN_VERIFIED: YES" in r.search_notes for r in loaded.valid)
    typer.echo(f"HUMAN_VERIFIED: YES (first marker, D-112): {summary['human_verified_rows']} of "
               f"{summary['rows']} rows; rows whose notes contain the text at all: {literal}. "
               "All metrics are provisional.")
    out = _eval_dir(run_id) / "e4.json"
    out.write_text(json.dumps({"run_id": run_id, "snapshots": snapshots, "summary": summary,
                               "rows": [{"row_id": r.row_id, "status": r.status,
                                         "gold_in_canonical": r.gold_in_canonical,
                                         "gold_in_selected_chunks": r.gold_in_selected_chunks,
                                         **{f"{n}_best_overlap": m.best_overlap
                                            for n, m in (("llm", r.llm), ("regex", r.regex))
                                            if m is not None},
                                         **{f"{n}_best_quote": m.best_quote
                                            for n, m in (("llm", r.llm), ("regex", r.regex))
                                            if m is not None}}
                                        for r in results]}, indent=2), encoding="utf-8")
    typer.echo(f"Wrote {out}")


@app.command("eval-e1")
def eval_e1(
    llm: Annotated[LLMMode, typer.Option(
        help="real: E1 with the LLM (private routing); mock: rule baseline only.")]
        = LLMMode.real,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget (default: the profile's max_llm_calls, 400 on fast).")] = None,
    nlp_snapshot: Annotated[str | None, typer.Option(help="Default: latest nlp.")] = None,
    scm_snapshot: Annotated[str | None, typer.Option(help="Default: latest scm.")] = None,
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"])] = datetime(2026, 12, 1),
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
) -> None:
    """F3: E1 output for each dev idea, and whether its anticipating paper is in the E2 top 20
    with E1 queries vs rule-baseline queries. Reads only data/gold/dev."""
    from eval.e1_eval import TOP_PAPERS, evaluate_idea, summarize
    from eval.e4_eval import human_verified

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    loaded = load_ideas(settings.gold_dev_dir)
    for bad in loaded.invalid:
        typer.echo(f"invalid row {bad.file}:{bad.line} {bad.row_id}: {'; '.join(bad.errors)}")
    engine = _engine()
    snapshots = _domain_snapshots(engine, nlp_snapshot, scm_snapshot)
    embedder, reranker = make_embedder(settings), make_reranker(settings)
    retrievers = {d: SnapshotRetriever(engine, s, embedder, reranker,
                                       query_instruction=settings.embedder_query_instruction)
                  for d, s in snapshots.items()}
    client = (make_llm(settings,
                       max_calls=max_calls or PROFILES[profile.value].max_llm_calls,
                       command="eval-e1")
              if llm is LLMMode.real else None)
    run_id = new_run_id()

    def resolve(snapshot_id: str, idea: object) -> str | None:
        ref = idea.anticipating_paper  # type: ignore[attr-defined]
        found = resolve_paper(engine, snapshot_id, ref) if ref else None
        return found[0] if found else None

    results = []
    for idea in loaded.valid:
        ctx = _ctx(profile, as_of.date(), run_id, snapshots.get(idea.domain, "none"))
        results.append(evaluate_idea(idea, retriever=retrievers.get(idea.domain),
                                     snapshot_id=snapshots.get(idea.domain), resolve=resolve,
                                     ctx=ctx, llm=client))
    for r in results:
        e1 = r.e1
        assert e1 is not None
        meta = (e1.profile.constraints or {}).get("e1", {})
        types = meta.get("claim_types", {})
        typer.echo("")
        typer.echo(f"{r.idea_id} (gold domain {r.domain}; E1 domain "
                   f"{e1.profile.domain_labels[0].label if e1.profile.domain_labels else '-'}"
                   f"; method {e1.method}"
                   + (f"; via {e1.provider}/{e1.model}" if e1.provider else "")
                   + (f"; LLM failure: {e1.llm_failure}" if e1.llm_failure else "") + ")")
        spans = meta.get("claim_spans", {})
        for claim in e1.profile.claims:
            s0, s1 = spans.get(claim.claim_id, [None, None])
            typer.echo(f"  claim [{types.get(claim.claim_id, '?')}] span {s0}-{s1}: "
                       f"{claim.text[:110]}")
        typer.echo(f"  spans valid: {r.spans_exact[0]}/{r.spans_exact[1]}; dropped claims "
                   f"(span not found): {e1.dropped_claims}")
        typer.echo(f"  queries: {e1.queries}")
        typer.echo(f"  ambiguity flags: {list(e1.profile.ambiguity_flags)}")
        for name, qs in (("E1 queries", r.llm), ("baseline queries", r.baseline),
                         ("idea text", r.idea_text)):
            if qs is not None:
                typer.echo(f"  anticipating {r.anticipating} via {name}: "
                           + (f"rank {qs.best_rank} (query {qs.best_query!r})" if qs.found
                              else f"not in top {TOP_PAPERS}")
                           + f"; per query {qs.per_query_rank}")
        if r.status != "evaluated":
            typer.echo(f"  not scored: {r.status}")
    summary = summarize(results)
    typer.echo("")
    typer.echo(f"Snapshots: {snapshots}")
    typer.echo(f"Anticipating paper in top {TOP_PAPERS} (any query): "
               f"E1 {summary['found_in_top20']['e1_llm_queries']}, baseline "
               f"{summary['found_in_top20']['baseline_queries']}, idea text "
               f"{summary['found_in_top20']['idea_text_query']}; status {summary['status_counts']}")
    hv = sum(human_verified(i.notes) for i in loaded.valid)
    literal = sum("HUMAN_VERIFIED: YES" in i.notes for i in loaded.valid)
    typer.echo(f"HUMAN_VERIFIED: YES (first marker, D-112): {hv} of {len(loaded.valid)} ideas; "
               f"ideas whose notes contain the text at all: {literal}. "
               "All metrics are provisional.")
    if client is not None:
        typer.echo(f"LLM calls sent: {client.calls_made}")
    out = _eval_dir(run_id) / "e1.json"
    out.write_text(json.dumps({"run_id": run_id, "snapshots": snapshots, "summary": summary,
                               "ideas": [{"idea_id": r.idea_id, "status": r.status,
                                          "profile": r.e1.profile.model_dump(mode="json")
                                          if r.e1 else None,
                                          **{n: {"queries": q.queries, "best_rank": q.best_rank,
                                                 "per_query_rank": q.per_query_rank}
                                             for n, q in (("e1", r.llm), ("baseline", r.baseline),
                                                          ("idea_text", r.idea_text))
                                             if q is not None}}
                                         for r in results]}, indent=2), encoding="utf-8")
    typer.echo(f"Wrote {out}")


@app.command("gpu-check")
def gpu_check(
    chunks: Annotated[int, typer.Option(help="Chunks to embed for the timing.")] = 1000,
    domain: Annotated[str | None, typer.Option(help="Take chunk texts from this snapshot.")] = None,
) -> None:
    """Verify CUDA, print the device and time embedding chunks with bge-base on the GPU.
    Fails instead of falling back to the CPU."""
    import torch

    if not torch.cuda.is_available():
        typer.echo("CUDA is not available to PyTorch; not falling back to the CPU.", err=True)
        raise typer.Exit(1)
    settings = get_settings()
    typer.echo(f"torch {torch.__version__} (CUDA {torch.version.cuda}); device: "
               f"{torch.cuda.get_device_name(0)}")
    texts: list[str] = []
    if domain:
        engine = _engine()
        sid = _snapshot(engine, None, domain)
        with Session(engine) as session:
            members = select(SnapshotPaperRow.paper_id).where(SnapshotPaperRow.snapshot_id == sid)
            texts = list(session.scalars(select(ChunkRow.text).where(
                ChunkRow.paper_id.in_(members)).order_by(ChunkRow.chunk_id).limit(chunks)))
    source = f"snapshot chunks ({len(texts)})"
    if len(texts) < chunks:
        texts += [f"Synthetic timing passage {i}. " + "Retrieval readers compress passages "
                  "and report accuracy, latency and memory. " * 20
                  for i in range(chunks - len(texts))]
        source += " padded with synthetic ~300-token passages"
    embedder = make_embedder(settings)
    embedder.embed(texts[:16])  # load the model and warm up CUDA
    if embedder.device != "cuda":
        typer.echo(f"Embedder loaded on {embedder.device}, not cuda.", err=True)
        raise typer.Exit(1)
    torch.cuda.synchronize()
    start = time.perf_counter()
    vectors = embedder.embed(texts)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    typer.echo(f"Embedded {len(vectors)} chunks ({source}) with {embedder.model_id} on "
               f"{embedder.device}, batch size {embedder.batch_size}: {seconds:.2f} s "
               f"({len(vectors) / seconds:.0f} chunks/s), dimension {len(vectors[0])}; "
               f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
