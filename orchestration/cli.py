"""`gaptrace` command line (DECISIONS D-053)."""

import random
import time
from collections.abc import Callable
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import httpx
import typer
from sqlalchemy import Engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from adapters.http_client import HttpError
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, PROVIDER_NAMES, get_settings
from core.db import make_engine
from core.db.models import ChunkRow, DocumentTextRow, SnapshotPaperRow
from core.logging import configure_logging
from engines.common import EngineContext
from engines.e2_corpus.build import BuildRequest, BuildServices, build_corpus, load_domains
from engines.e2_corpus.retrieval import Retriever, SearchFilters, SnapshotRetriever, latest_snapshot
from eval.gold_loaders import load_gap_rows
from eval.retrieval_eval import EVALUABLE, PROXY_NOTE, evaluate_rows, recall_summary
from orchestration.runner import run_pipeline
from orchestration.services import make_embedder, make_http, make_reranker, make_scholarly_clients

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="GapTrace: gap verification and idea assessment.")


class Profile(StrEnum):
    fast = "fast"
    full = "full"


@app.command()
def run(
    idea_file: Annotated[Path, typer.Option(exists=True, dir_okay=False, readable=True,
                                            help="Text file with the idea.")],
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"],
                                            help="As-of date, YYYY-MM-DD.")],
    profile: Annotated[Profile, typer.Option(help="Depth profile.")] = Profile.fast,
    db: Annotated[bool, typer.Option("--db/--no-db",
                                     help="Store every record in Postgres.")] = True,
    runs_dir: Annotated[Path | None, typer.Option(help="Where run folders go.")] = None,
    snapshot: Annotated[str | None, typer.Option(
        help="Retrieve from this corpus snapshot instead of the fixture mock.")] = None,
) -> None:
    """Run the workflow and write a run folder named by run ID. Engines other than E2 are
    still Phase 1 stubs, so every record this run produces is flagged is_mock."""
    try:
        outcome = run_pipeline(idea_text=idea_file.read_text(encoding="utf-8"),
                               as_of=as_of.date(), profile=profile.value, runs_dir=runs_dir,
                               store_db=db, snapshot_id=snapshot)
    except OperationalError:
        typer.echo("Database not reachable. Start it with: docker compose up -d "
                   "(or pass --no-db).", err=True)
        raise typer.Exit(1) from None

    counts = outcome.summary["record_counts"]
    typer.echo(f"Run {outcome.run_id} finished (profile {profile.value}, "
               f"as of {as_of.date()}, mock run: {outcome.summary['is_mock']})")
    typer.echo(f"Run folder: {outcome.run_dir}")
    typer.echo(f"Records: {sum(counts.values())} objects across {len(counts)} contract types; "
               f"{outcome.summary['mock_records']} have is_mock=true")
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
        rows = session.execute(select(ChunkRow.chunk_id, ChunkRow.text, ChunkRow.char_start,
                                      ChunkRow.char_end, DocumentTextRow.text)
                               .join(DocumentTextRow,
                                     DocumentTextRow.document_id == ChunkRow.document_id)
                               .where(ChunkRow.paper_id.in_(members))).all()
    picked = random.Random(seed).sample(rows, min(sample, len(rows)))
    exact = sum(1 for _, chunk_text, start, end, canonical in picked
                if canonical[start:end] == chunk_text)
    typer.echo(f"Snapshot {sid}: {exact}/{len(picked)} sampled chunks match their canonical "
               f"text offsets exactly ({exact / len(picked):.0%})" if picked else
               f"Snapshot {sid} has no chunks")
    raise typer.Exit(0 if picked and exact == len(picked) else 1)


@app.command("eval-retrieval")
def eval_retrieval(
    k: Annotated[int, typer.Option()] = 20,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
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
