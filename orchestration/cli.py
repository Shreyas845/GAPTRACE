"""`gaptrace` command line (DECISIONS D-053)."""

import json
import random
import time
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from pydantic import BaseModel
from sqlalchemy import Engine, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from adapters.http_client import HttpError
from adapters.scholarly.arxiv import ArxivClient
from contracts import PaperRecord
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, PROVIDER_NAMES, get_settings
from core.db import make_engine, repository
from core.db.models import (
    ChunkRow,
    CitationEdgeRow,
    DocumentTextRow,
    GapPoolRow,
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
from core.llm.pinning import PinnedModelMissing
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
from orchestration.runner import llm_call_counts, run_pipeline
from orchestration.services import (
    http_totals,
    make_build_services,
    make_embedder,
    make_http,
    make_llm,
    make_reranker,
    make_scholarly_clients,
    usage_ledger,
)


class _GapTraceApp(typer.Typer):
    """Prints a retired model pin (D-158) as one clear error line instead of a traceback."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return super().__call__(*args, **kwargs)
        except PinnedModelMissing as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise SystemExit(2) from None


app = _GapTraceApp(no_args_is_help=True, add_completion=False,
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
        help="real: E1, E4 and E5 call the providers in .env (needs --snapshot).")]
        = LLMMode.mock,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget for this run (default: the profile's max_llm_calls).")] = None,
    offline: Annotated[bool, typer.Option(
        help="Replay: LLM answers from the cache only and stored gap pools only; no network "
             "(needs --llm real and a prebuilt idea).")] = False,
    auto_snapshot: Annotated[bool, typer.Option(
        help="Route by E1's domain: the domain's snapshot for nlp/scm ideas, else this "
             "idea's topic snapshot, built first if missing (--idea-file, --llm real).")]
        = False,
    domain: Annotated[str, typer.Option(
        help="With --auto-snapshot: auto (E1 label, then similarity), a domain name from "
             "domains.yaml, or topic.")] = "auto",
) -> None:
    """Run the workflow and write a run folder named by run ID, with report.md and
    report.pdf when every export check passes (mock runs are never exported)."""
    text = _idea_text(idea_file, idea_id)
    if llm is LLMMode.real:
        from orchestration.verification import expected_e5_calls

        depth = PROFILES[profile.value]
        per_gap = expected_e5_calls(3, depth.passages_per_condition, depth)
        typer.echo(f"Expected LLM calls (upper bounds, V10): E5 up to {depth.e5_max_gaps} gaps x "
                   f"{per_gap}; E1/E4 bounded by the budget; budget --max-calls "
                   f"{max_calls or depth.max_llm_calls} (the run stops at the budget and "
                   "unfinished gaps are reported as incomplete)")
    try:
        outcome = run_pipeline(idea_text=text, as_of=as_of.date(), profile=profile.value,
                               runs_dir=runs_dir, store_db=db, snapshot_id=snapshot,
                               real_llm=llm is LLMMode.real, max_calls=max_calls,
                               idea_id=idea_id, echo=lambda m: typer.echo(m, err=True),
                               offline=offline, auto_snapshot=auto_snapshot,
                               domain_override=domain)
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
    for gap_id, reason in (summary.get("incomplete_gaps") or {}).items():
        typer.echo(f"Gap {gap_id}: INCOMPLETE ({reason[:160]})")
    from contracts import ClaimAssessment
    from engines.e6_align import internal_label

    for c in outcome.records:
        if isinstance(c, ClaimAssessment):
            typer.echo(f"Claim {c.claim_id}: anticipation {internal_label(c)}; "
                       f"gap alignment {c.gap_alignment}; outcome {c.gap_outcome}")
    if (dom := summary.get("domain")):
        typer.echo(f"Domain: {dom['banner']}")
    if (route := summary.get("snapshot_routing")):
        typer.echo(f"Routing: {route['domain']} via {route['via']} ({route['rule']}); snapshot "
                   f"{route['snapshot_id']}; E1 label {route['e1_label'].get('domain')} "
                   f"({route['e1_label'].get('confidence')})")
    typer.echo(f"Stored in database: {'yes' if outcome.stored_in_db else 'no (--no-db)'}")
    typer.echo(outcome.export_message)
    for path in summary["export"].get("paths") or []:
        typer.echo(f"Exported: {path}")


@app.command("prebuild-pools")
def prebuild_pools(
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"],
                                            help="As-of date, YYYY-MM-DD.")],
    snapshot: Annotated[str, typer.Option(help="Corpus snapshot to retrieve from.")],
    idea_file: Annotated[Path | None, typer.Option(exists=True, dir_okay=False,
                                                   readable=True)] = None,
    idea_id: Annotated[str | None, typer.Option(
        help="A dev idea ID from data/gold/dev (read only), instead of --idea-file.")] = None,
    profile: Annotated[Profile, typer.Option(help="Depth profile.")] = Profile.fast,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget for E1, E4 and condition forming.")] = None,
) -> None:
    """Build and cache the closure pool of every gap a run of this idea would verify
    (Addendum 6 0.5): E1 -> E2 -> E4 -> E5 forming with the real LLM (cached), then each
    gap's pool is found or built. A later `run` with the same idea, snapshot, as-of and
    profile reuses these pools and the cached LLM answers."""
    from contracts import RunContext
    from core.config import config_hash
    from core.provenance import producer_name, stamp
    from orchestration.deps import build_snapshot_deps
    from orchestration.graph import build_graph
    from orchestration.verification import PoolBuildFailed

    text = _idea_text(idea_file, idea_id)
    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    depth = PROFILES[profile.value]
    budget = max_calls or depth.max_llm_calls
    typer.echo(f"Expected work (upper bounds): LLM calls for E1, E4 and conditions within the "
               f"budget {budget}; up to {depth.e5_max_gaps} gap pools of {depth.pool_size} "
               "papers each (stored pools are reused, no fetch)")
    deps = build_snapshot_deps(settings, depth, snapshot, real_llm=True, max_calls=budget,
                               pools=True, echo=lambda m: typer.echo(m, err=True))
    assert deps.pools is not None
    rid = new_run_id()
    run_ctx = RunContext(as_of_date=as_of.date(), corpus_snapshot_id=snapshot,
                         config_hash=config_hash(settings),
                         **stamp(run_id=rid, is_mock=False,
                                 producer=producer_name("prebuild_pools", "0.1.0")))
    final = build_graph(deps, until="e5_form").invoke(
        {"run": run_ctx, "idea_text": text, "records": [run_ctx]},
        config={"recursion_limit": 50})
    ctx = EngineContext(run_id=rid, as_of=as_of.date(), is_mock=False, profile=depth,
                        corpus_snapshot_id=snapshot)
    typer.echo(f"{len(final['gaps'])} gap(s) with frozen conditions")
    failed = 0
    for gap in final["gaps"]:
        source = final["papers"].get(gap.source_paper_ids[0]) if gap.source_paper_ids else None
        frozen = [c for c in final["conditions"] if c.gap_id == gap.gap_id]
        if source is None:
            typer.echo(f"  {gap.gap_id}: no source paper, no pool")
            failed += 1
            continue
        started = time.monotonic()
        try:
            pool = deps.pools.pool_id(ctx, gap, source, frozen)
        except PoolBuildFailed as exc:
            typer.echo(f"  {gap.gap_id}: pool failed: {exc}")
            failed += 1
            continue
        with Session(_engine()) as session:
            row = session.get(GapPoolRow, pool)
            cov = dict(row.coverage) if row else {}
        typer.echo(f"  {gap.gap_id}: pool {pool} ({time.monotonic() - started:.0f}s) "
                   f"selected {cov.get('selected')}, full text {cov.get('parsed_full_text')}, "
                   f"conditions {len(frozen)}")
    for provider, row_ in llm_call_counts(deps.usage.records).items():
        typer.echo(f"LLM {provider}: {row_['calls']} calls, {row_['cache_hits']} cache hits, "
                   f"{row_['failed']} failed")
    if failed:
        raise typer.Exit(1)


@app.command()
def prebuild(
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"],
                                            help="As-of date, YYYY-MM-DD.")],
    snapshot: Annotated[str, typer.Option(help="Corpus snapshot to retrieve from.")],
    idea_id: Annotated[str | None, typer.Option(help="A dev idea ID (read only).")] = None,
    idea_file: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    profile: Annotated[Profile, typer.Option(help="Depth profile.")] = Profile.fast,
    max_calls: Annotated[int | None, typer.Option(help="LLM call budget of the real run.")]
        = None,
) -> None:
    """Demo support (Addendum 6 B5): one real run caches everything for this idea (gap
    pools, every LLM answer, verdicts, report), then an offline replay checks that the
    same run works with no network. Prints both runs' verdicts and any cache miss."""
    text = _idea_text(idea_file, idea_id)
    outcomes = []
    for offline in (False, True):
        typer.echo(f"== {'offline replay' if offline else 'real run'} ==")
        outcome = run_pipeline(idea_text=text, as_of=as_of.date(), profile=profile.value,
                               snapshot_id=snapshot, real_llm=True, max_calls=max_calls,
                               idea_id=idea_id, echo=lambda m: typer.echo(m, err=True),
                               offline=offline)
        outcomes.append(outcome)
        for provider, row in outcome.summary["llm_calls"].items():
            typer.echo(f"  LLM {provider}: {row['calls']} calls, {row['cache_hits']} cache "
                       f"hits, {row['failed']} failed")
        for v in outcome.final_verdicts:
            typer.echo(f"  Gap {v.gap_id}: {v.status}")
        for gap_id, reason in (outcome.summary.get("incomplete_gaps") or {}).items():
            typer.echo(f"  Gap {gap_id}: INCOMPLETE ({reason[:120]})")
        typer.echo(f"  {outcome.export_message} Run folder: {outcome.run_dir}")
    real, replay = outcomes

    def labels(o: Any) -> set[tuple[str, str]]:
        return {(d["claim_id"], d["label"]) for d in json.loads(
            (o.run_dir / "details.json").read_text(encoding="utf-8"))
            if d.get("engine") == "e6_align"}

    real_verdicts = {(v.gap_id, v.status) for v in real.final_verdicts}
    same = real_verdicts == {(v.gap_id, v.status) for v in replay.final_verdicts}
    same_e6 = labels(real) == labels(replay)
    misses = sum(row["failed"] for row in replay.summary["llm_calls"].values())
    failures = [*real.summary["e6"].get("failures", []), *real.summary["e7"].get("failures", [])]
    typer.echo(f"Offline replay reproduces the verdicts: {'yes' if same else 'NO'}; the E6 "
               f"labels: {'yes' if same_e6 else 'NO'}; cache misses in the replay: {misses}; "
               f"E6/E7 failures in the real run: {len(failures)}; replay export allowed: "
               f"{replay.export_allowed}")
    for f in failures:
        typer.echo(f"  real-run failure: {f[:160]}")
    if not same or not same_e6 or misses or failures or not replay.export_allowed:
        raise typer.Exit(1)


@app.command()
def serve(
    port: Annotated[int, typer.Option(help="Port on 127.0.0.1.")] = 8765,
    snapshot: Annotated[str | None, typer.Option(help="Default snapshot in the form.")] = None,
    as_of: Annotated[str, typer.Option(help="Default as-of date in the form.")] = "2026-12-01",
    timeout_minutes: Annotated[int, typer.Option(help="Job timeout.")] = 90,
) -> None:
    """Start the local API and web UI on http://127.0.0.1:PORT (laptop only, no cloud)."""
    import uvicorn

    from api.app import create_app
    from api.enrich import DbRecordStore
    from api.jobs import JobManager

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    ideas = load_ideas(settings.gold_dev_dir).valid  # read only (C9); never the sealed set
    manager = JobManager(run_pipeline, settings.runs_dir, timeout_s=timeout_minutes * 60,
                         idea_lookup=lambda i: _idea_text(None, i),
                         secrets=settings.all_secrets())
    registry = load_domains(settings.domains_file)
    defaults = {"snapshot": snapshot, "as_of": as_of, "mode": "offline",
                "idea_ids": [i.idea_id for i in ideas],
                # the domain selector: auto, each registry domain, or a topic snapshot
                "domains": [{"name": n, "id": d.id, "label": d.label, "measured": d.measured}
                            for n, d in registry.items()]}
    typer.echo(f"GapTrace UI: http://127.0.0.1:{port}/ (Ctrl+C to stop)")
    store = DbRecordStore(make_engine())  # read-only: closing dates and passages (D-185)
    uvicorn.run(create_app(manager, defaults=defaults, store=store), host="127.0.0.1",
                port=port, log_level="warning")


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
    llm = make_llm(settings, max_calls=20, command="smoke-llm", check_models=False)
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
                        run_id=new_run_id(), arxiv=ArxivClient(http))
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


@app.command("build-domain-snapshot")
def build_domain_snapshot_command(
    domain: Annotated[str, typer.Option(help="An unmeasured domain from domains.yaml.")],
    snapshot_as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"])],
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    target_papers: Annotated[int | None, typer.Option(
        "--target-papers", "--limit",
        help="Papers to keep (default: the domain's target_size).")] = None,
    fetch_minutes: Annotated[float, typer.Option(
        help="PDF fetching time budget; the rest stay abstract-only (partial).")] = 40.0,
    fetch_workers: Annotated[int, typer.Option(
        help="Concurrent PDF downloads (1: the serial build).")] = 6,
    file_cap_seconds: Annotated[float, typer.Option(
        help="Time cap per PDF over all its locations and attempts.")] = 45.0,
) -> None:
    """Build a snapshot for an unmeasured registry domain (no gold data, no citations,
    abstract-only chunks for papers without full text). Rerunning resumes from the caches:
    searches, fetched PDFs and parses are reused, so only the missing work is done."""
    import shutil

    from sqlalchemy import text as sql_text

    from engines.e2_corpus.domain_snapshot import BuildLocked, build_domain_snapshot
    from engines.e2_corpus.pdf_fetch import FetchPolicy

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    free_gb = shutil.disk_usage(Path.cwd()).free / 1e9
    typer.echo(f"Free disk: {free_gb:.1f} GB")
    if free_gb < 15:
        typer.echo("Under 15 GB free: not building.", err=True)
        raise typer.Exit(1)
    spec = load_domains(settings.domains_file).get(domain)
    if spec is None or spec.measured:
        typer.echo(f"{domain!r} is not an unmeasured domain in {settings.domains_file}",
                   err=True)
        raise typer.Exit(1)
    typer.echo("OpenAlex key set: "
               f"{'yes' if settings.openalex_api_key.get_secret_value() else 'no'}; "
               "Semantic Scholar key set: "
               f"{'yes' if settings.semantic_scholar_api_key.get_secret_value() else 'no'}")

    def stamped(msg: str) -> None:  # stage times are read from these stamps
        typer.echo(f"[{datetime.now():%H:%M:%S}] {msg}")

    svc = make_build_services(settings, PROFILES[profile.value], run_id=new_run_id(),
                              echo=stamped, engine=_engine())
    started = datetime.now()
    policy = FetchPolicy(file_cap_s=file_cap_seconds) if fetch_workers > 1 else None
    try:
        manifest = build_domain_snapshot(svc, spec, snapshot_as_of.date(), limit=target_papers,
                                         fetch_budget_s=fetch_minutes * 60,
                                         fetch_workers=fetch_workers, policy=policy)
    except BuildLocked as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    info, sid = manifest["domain_snapshot"], manifest["snapshot_id"]
    with svc.engine.connect() as conn:
        lo, hi = conn.execute(sql_text(
            "select min(coalesce(pr.first_version_date, pr.published_date)), "
            "max(coalesce(pr.first_version_date, pr.published_date)) from snapshot_papers sp "
            "join paper_records pr on pr.paper_id = sp.paper_id where sp.snapshot_id = :s"),
            {"s": sid}).one()
        size = conn.execute(sql_text(
            "select coalesce(sum(pg_column_size(c.*)), 0) from chunks c join documents d on "
            "d.document_id = c.document_id join snapshot_papers sp on sp.paper_id = d.paper_id "
            "where sp.snapshot_id = :s"), {"s": sid}).scalar_one()
    typer.echo(f"Snapshot {sid} ({domain}, {spec.id}): {info['status']}")
    typer.echo(f"  papers: {info['papers']}; with full text: {info['full_text_papers']}; "
               f"abstract-only: {info['abstract_only_papers']}; no text: "
               f"{info['no_text_papers']}; evidence mode: {info['evidence_mode']}")
    typer.echo(f"  date range: {lo} to {hi}; chunk data: {size / 1e6:.1f} MB; free disk now: "
               f"{shutil.disk_usage(Path.cwd()).free / 1e9:.1f} GB; time: "
               f"{(datetime.now() - started).total_seconds() / 60:.1f} min")
    typer.echo(f"  sources: {info['sources_used']}; arXiv-readable relevant: "
               f"{info['relevant_arxiv']}; disabled after 429: "
               f"{info['providers_disabled_after_429'] or 'none'}")
    typer.echo(f"  abstract-only reasons: {info['abstract_only_reasons']}")
    fetch = info["fetch"]
    typer.echo(f"  fetch: {fetch['workers']} workers, per host {fetch['per_host']} "
               f"{fetch['host_limits']}, cap {fetch['file_cap_s']} s; hosts skipped by the "
               f"breaker: {fetch['hosts_skipped_by_breaker'] or 'none'}")
    typer.echo(f"  embedder device: {getattr(svc.embedder, 'device', None)}; model batch "
               f"{getattr(svc.embedder, 'batch_size', None)}; "
               f"{settings.embed_batch_size * 8} chunks per database batch")


@app.command("build-idea-snapshot")
def build_idea_snapshot_command(
    idea_file: Annotated[Path, typer.Option(exists=True, dir_okay=False, readable=True)],
    snapshot_as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"])],
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    limit: Annotated[int, typer.Option(help="Papers with an abstract to keep.")] = 60,
    max_calls: Annotated[int | None, typer.Option(help="LLM budget (E1 only).")] = 20,
) -> None:
    """A new snapshot for an idea outside the prebuilt domains: E1 queries, OpenAlex, Semantic
    Scholar and arXiv discovery, OA full text where available, abstract-only otherwise."""
    from engines.e2_corpus.idea_snapshot import build_snapshot_for_idea, plan_for_idea

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    text = idea_file.read_text(encoding="utf-8")
    run_id = new_run_id()
    llm = make_llm(settings, max_calls=max_calls, command="build-idea-snapshot")
    plan = plan_for_idea(_ctx(profile, snapshot_as_of.date(), run_id, "none"), text, llm)
    typer.echo(f"E1 ({plan.e1_method}) queries for {plan.domain}:")
    for q in plan.queries:
        typer.echo(f"  - {q}")
    http = make_http(settings)
    openalex, s2, crossref = make_scholarly_clients(settings, http)
    svc = BuildServices(settings=settings, profile=PROFILES[profile.value], engine=_engine(),
                        openalex=openalex, s2=s2, crossref=crossref, http=http,
                        embedder=make_embedder(settings), echo=typer.echo, today=date.today(),
                        run_id=run_id, arxiv=ArxivClient(http))
    manifest = build_snapshot_for_idea(svc, plan, snapshot_as_of.date(), limit)
    info = manifest["idea_snapshot"]
    typer.echo(f"Snapshot {manifest['snapshot_id']} ({plan.domain}, as of "
               f"{manifest['snapshot_as_of']}): papers {info['papers']}, full text "
               f"{info['full_text_papers']}, abstract only {info['abstract_only_papers']}, "
               f"no text {info['no_text_papers']}; sources {info['sources_used']}")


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
                         run_id=new_run_id(), arxiv=ArxivClient(http))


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


@app.command("resolve-dates")
def resolve_dates_command(
    snapshot: Annotated[str | None, typer.Option(help="Snapshot whose papers to resolve.")]
        = None,
    domain: Annotated[str | None, typer.Option(help="Latest snapshot of this domain.")] = None,
    max_calls: Annotated[int | None, typer.Option(
        help="LLM call budget (C6). This command makes no LLM calls.")] = None,
) -> None:
    """D2: resolve available_date (arXiv v1 vs provider dates) for a snapshot's papers and
    append the rows; stored paper records are not changed. Prints papers whose date moved
    earlier. Older snapshots keep filtering with the dates they were built with."""
    from engines.e2_corpus.date_store import resolve_dates
    from engines.e2_corpus.dates import RESOLVER_VERSION

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    engine = _engine()
    sid = _snapshot(engine, snapshot, domain)
    with Session(engine) as session:
        members = list(session.scalars(select(SnapshotPaperRow.paper_id).where(
            SnapshotPaperRow.snapshot_id == sid)))
    http = make_http(settings)
    typer.echo(f"Expected HTTP calls: at most {-(-len(members) // 50)} arXiv requests "
               f"(50 IDs each, 3 s apart); LLM calls: 0")
    report = resolve_dates(engine, members, ArxivClient(http), today=date.today(),
                           run_id=new_run_id())
    typer.echo(f"Snapshot {sid}: {len(members)} papers; resolver {RESOLVER_VERSION}; "
               f"{report['counts']}")
    for moved in report["moved_earlier"]:
        typer.echo(f"  {moved['before']} -> {moved['after']} ({moved['source']}): "
                   f"{moved['title'][:80]}")
    for error in report["errors"]:
        typer.echo(f"  error: {error}")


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


# --- Phase 4A: gap rows, frozen conditions, closure pools ------------------------------------


def _phase4_llm(settings: Any, llm: LLMMode, max_calls: int | None, profile: Profile,
                command: str) -> Any:
    from core.llm import LLMCache, LLMClient, MockLLM, QuotaScheduler
    from orchestration.deps import MOCK_RESPONDERS

    if llm is LLMMode.mock:
        return LLMClient([], cache=LLMCache(settings.cache_dir), scheduler=QuotaScheduler(),
                         mock=MockLLM(MOCK_RESPONDERS))
    return make_llm(settings, max_calls=max_calls or PROFILES[profile.value].max_llm_calls,
                    command=command)


def _prepare_rows(row_ids: list[str], snapshot: str | None, profile: Profile, run_id: str,
                  is_mock: bool) -> tuple[list[Any], dict[str, str]]:
    """Gaps for dev rows from their quote (source paper, quote and year only: D1)."""
    from engines.e2_corpus.paper_text import DbPaperText, ingest_paper
    from eval.gold_loaders import gap_row_input
    from orchestration.gap_rows import find_source, prepare_gap

    settings = get_settings()
    engine = _engine()
    http = make_http(settings)
    texts = DbPaperText(engine)
    prepared, errors = [], {}
    for row_id in row_ids:
        row = gap_row_input(settings.gold_dev_dir, row_id)
        if row is None:
            errors[row_id] = "no such dev row"
            continue
        found = find_source(engine, row.source_paper, snapshot)
        if found is None or not texts.paper_chunks(found[1].paper_id):
            typer.echo(f"{row_id}: source paper {row.source_paper} has no stored text; "
                       "ingesting it (OpenAlex, OA PDF)")
            svc = _build_services(profile, "ingest")
            if ingest_paper(svc, row.source_paper.kind, row.source_paper.value) is not None:
                found = find_source(engine, row.source_paper, snapshot)
        if found is None or not texts.paper_chunks(found[1].paper_id):
            errors[row_id] = f"source paper {row.source_paper} could not be stored or parsed"
            continue
        sid, source = found
        ctx = EngineContext(run_id=run_id, as_of=date.today(), is_mock=is_mock,
                            profile=PROFILES[profile.value], corpus_snapshot_id=sid)
        prepared.append(prepare_gap(ctx, engine, texts, row, source, arxiv=ArxivClient(http),
                                    today=date.today(), label=sid))
    return prepared, errors


@app.command("conditions")
def conditions_command(
    gap_row: Annotated[list[str] | None, typer.Option(
        help="Dev gap row ID (repeatable).")] = None,
    all_rows: Annotated[bool, typer.Option("--all-rows", help="Every dev gap row.")] = False,
    snapshot: Annotated[str | None, typer.Option(
        help="Snapshot holding the source paper (default: newest that has it).")] = None,
    llm: Annotated[LLMMode, typer.Option(help="real or mock LLM.")] = LLMMode.real,
    max_calls: Annotated[int | None, typer.Option(help="LLM call budget.")] = None,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    runs_dir: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Parts A2 and B: form each dev row's gap from its quote, draft, review and freeze its
    closure conditions, store them, and write runs/<run_id>/conditions_review.md. No gap
    status is assigned."""
    from eval.gold_loaders import gap_row_ids
    from orchestration.gap_rows import (
        freeze_conditions,
        stored_frozen_conditions,
        write_review,
    )
    from orchestration.runner import llm_call_counts, llm_model_ids, prompt_versions

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    row_ids = gap_row_ids(settings.gold_dev_dir) if all_rows else list(gap_row or [])
    if not row_ids:
        raise typer.BadParameter("give --gap-row or --all-rows")
    typer.echo(f"Expected calls: LLM 2 per row (generator + critic), at most 4 with one "
               f"regeneration: <= {4 * len(row_ids)} for {len(row_ids)} rows; HTTP: at most "
               f"{len(row_ids)} arXiv date lookups")
    run_id = new_run_id()
    client = _phase4_llm(settings, llm, max_calls, profile, "conditions")
    prepared, errors = _prepare_rows(row_ids, snapshot, profile, run_id,
                                     is_mock=llm is LLMMode.mock)
    engine = _engine()
    for p in prepared:
        if not p.gap.eligible:  # V5: an ineligible gap is not assessed; no new conditions
            p.previous_frozen = p.stored_frozen = stored_frozen_conditions(engine, p.gap.gap_id)
            continue
        ctx = EngineContext(run_id=run_id, as_of=date.today(), is_mock=llm is LLMMode.mock,
                            profile=PROFILES[profile.value], corpus_snapshot_id=p.snapshot_id)
        freeze_conditions(ctx, engine, p, client)
    for p in prepared:
        cs = p.conditions
        typer.echo("")
        typer.echo(f"{p.row_id}: gap {p.gap.gap_id} (source {p.source.title[:60]}; t0 {p.t0} "
                   f"from {p.t0_source}; quote located: "
                   f"{'yes' if p.quote_gap.evidence else 'no'}; eligible {p.gap.eligible})")
        typer.echo(f"  outcome {cs.outcome if cs else '-'}; attempts {cs.attempts if cs else 0};"
                   f" generator {cs.generator if cs else '-'}; critic {cs.critic if cs else '-'}")
        if not p.gap.eligible:
            typer.echo(f"  not regenerated: gap ineligible ({p.gap.eligibility_reason})")
        for c in p.previous_frozen:
            typer.echo(f"  OLD v{c.version} {c.condition_id}: {c.text}")
        for c in (p.stored_frozen if cs else []):
            typer.echo(f"  NEW FROZEN v{c.version} {c.condition_id} at {c.frozen_at}:")
            typer.echo(f"    {c.text}")
        for r in (cs.reviews if cs else []):
            if r.state == "REJECTED":
                typer.echo(f"  REJECTED (attempt {r.attempt}): {r.draft.text[:120]} "
                           f"[{'; '.join(r.reasons)}]")
        if cs and cs.failures:
            typer.echo(f"  LLM failures: {cs.failures}")
    for row_id, error in errors.items():
        typer.echo(f"{row_id}: {error}")
    usage = client.usage.records
    run_dir = (runs_dir or settings.runs_dir) / run_id
    write_review(run_dir, prepared, {
        "run_id": run_id, "kind": "conditions", "rows": row_ids, "errors": errors,
        "snapshots": sorted({p.snapshot_id for p in prepared}),
        "model_ids": {"llm": llm_model_ids(usage)}, "prompt_versions": prompt_versions(usage),
        "llm_calls": llm_call_counts(usage), "is_mock": llm is LLMMode.mock})
    typer.echo(f"\nLLM calls: {llm_call_counts(usage)}")
    typer.echo(f"HTTP calls per host: {http_totals()}")
    typer.echo(f"Review file: {run_dir / 'conditions_review.md'}")


def _pool_for_row(row_id: str, as_of: date, snapshot: str | None, profile: Profile,
                  llm: LLMMode, max_calls: int | None, run_id: str) -> tuple[Any, Any]:
    """Conditions frozen and stored first (D4), then the pool (D6)."""
    from engines.e2_corpus.pool import (
        PoolRequest,
        build_gap_pool,
        condition_queries,
        expected_calls,
    )
    from orchestration.gap_rows import freeze_conditions, stored_frozen_conditions

    settings = get_settings()
    items, errors = _prepare_rows([row_id], snapshot, profile, run_id,
                                  is_mock=llm is LLMMode.mock)
    if not items:
        typer.echo(f"{row_id}: {errors.get(row_id, 'not prepared')}")
        return None, None
    prepared = items[0]
    engine = _engine()
    frozen = stored_frozen_conditions(engine, prepared.gap.gap_id)
    if not frozen:
        ctx = EngineContext(run_id=run_id, as_of=date.today(), is_mock=llm is LLMMode.mock,
                            profile=PROFILES[profile.value],
                            corpus_snapshot_id=prepared.snapshot_id)
        typer.echo(f"{row_id}: no stored frozen conditions; forming them first "
                   "(LLM: 2-4 calls)")
        freeze_conditions(ctx, engine, prepared,
                          _phase4_llm(settings, llm, max_calls, profile, "build-gap-pool"))
        frozen = prepared.stored_frozen
    if not frozen:
        typer.echo(f"{row_id}: conditions_not_formed; no pool is built")
        return prepared, None
    svc = _build_services(profile, "build-gap-pool")
    svc.run_id = run_id
    n_queries = sum(len(condition_queries(c.text)) for c in frozen)
    estimate = expected_calls(svc, n_queries, int(bool(prepared.source.openalex_id)))
    typer.echo(f"{row_id}: gap {prepared.gap.gap_id}; {len(frozen)} frozen condition(s); "
               f"window ({prepared.t0}, {as_of}]; expected calls (upper bounds): {estimate}")
    result = build_gap_pool(svc, make_reranker(settings), PoolRequest(
        prepared.gap, frozen, prepared.source, prepared.t0, as_of))
    return prepared, result


def _print_coverage(row_id: str, result: Any) -> None:
    cov = result.coverage
    typer.echo(f"{row_id}: pool {result.pool_id} ({'reused' if result.reused else 'built'}) "
               f"window {cov['window']['start_exclusive']} < d <= "
               f"{cov['window']['end_inclusive']}")
    typer.echo(f"  candidates per source {cov['candidates_per_source']}; after dedup "
               f"{cov['candidates_after_dedup']}; in window {cov['in_window']}; skipped "
               f"{cov['skipped']}; selected {cov['selected']}/{cov['cap']}")
    typer.echo(f"  OA share (selected) {cov['oa_share_selected']}; parsed full text "
               f"{cov['parsed_full_text']}; abstract-only {cov['abstract_only']}; no text "
               f"{cov['no_text']}; PDF failures {cov['pdf_failures']}; quarantined "
               f"{cov['quarantined']}")
    for q in cov["queries"]:
        typer.echo(f"  query [{q['source'].split(':')[0]}] {q['query'][:90]!r}: {q['status']}"
                   + (f", {q['found']} found" if "found" in q else ""))
    for skip in cov["source_skips"]:
        typer.echo(f"  skip: {skip}")
    if cov["errors"]:
        typer.echo(f"  errors: {cov['errors'][:5]}")


@app.command("build-gap-pool")
def build_gap_pool_command(
    gap_row: Annotated[str, typer.Option(help="Dev gap row ID.")],
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"],
                                            help="Latest as-of date the pool must serve.")],
    snapshot: Annotated[str | None, typer.Option()] = None,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    llm: Annotated[LLMMode, typer.Option(help="For conditions if none are frozen yet.")]
        = LLMMode.real,
    max_calls: Annotated[int | None, typer.Option(help="LLM call budget.")] = None,
) -> None:
    """Part C1 (Addendum 4 D6): the closure-candidate pool of one gap, after its conditions
    are frozen. Gold closing papers are never used."""
    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    _, result = _pool_for_row(gap_row, as_of.date(), snapshot, profile, llm, max_calls,
                              new_run_id())
    if result is not None:
        _print_coverage(gap_row, result)
    typer.echo(f"HTTP calls per host: {http_totals()}")


@app.command("eval-pool")
def eval_pool(
    build: Annotated[bool, typer.Option("--build/--no-build",
                                        help="Build missing pools first.")] = False,
    snapshot: Annotated[str | None, typer.Option()] = None,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    llm: Annotated[LLMMode, typer.Option()] = LLMMode.real,
    max_calls: Annotated[int | None, typer.Option(help="LLM call budget.")] = None,
    pool: Annotated[list[str] | None, typer.Option(
        help="Score these stored pools instead (ROW=POOL_ID, repeatable), e.g. an earlier "
             "pool version.")] = None,
) -> None:
    """Part C2: for each dev row, is the gold closing paper in the candidates, in the window,
    in the selected set, and at what rank? Pools use as_of = closing date + 30 days. Gold is
    read only by eval code."""
    from engines.e2_corpus.pool import pool_id_for
    from eval.pool_eval import pool_targets, score_pools
    from orchestration.gap_rows import stored_frozen_conditions

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    targets = pool_targets(settings.gold_dev_dir)
    run_id = new_run_id()
    pools: dict[str, str] = dict(p.split("=", 1) for p in (pool or []))
    for target in ([] if pool else targets.targets):
        if build:
            _, result = _pool_for_row(target.row_id, target.as_of, snapshot, profile, llm,
                                      max_calls, run_id)
            if result is not None:
                pools[target.row_id] = result.pool_id
                _print_coverage(target.row_id, result)
            continue
        items, _ = _prepare_rows([target.row_id], snapshot, profile, run_id, False)
        if not items:
            continue
        frozen = stored_frozen_conditions(_engine(), items[0].gap.gap_id)
        prepared = items[0]
        if frozen:
            pools[target.row_id] = pool_id_for(prepared.gap.gap_id, target.as_of,
                                               profile.value, [c.condition_id for c in frozen])
    rows = score_pools(_engine(), settings.gold_dev_dir, pools)
    typer.echo("")
    typer.echo(f"{'row':8} {'pool':19} {'closing paper':22} {'as of':10} {'cand':>4} "
               f"{'window':>6} {'sel':>4} {'rank/cap':>8} {'in window':>9}  status")
    for r in rows:
        cap = PROFILES[profile.value].pool_size
        rank = f"{r['rank']}/{cap}" if r.get("rank") else f"-/{cap}"
        typer.echo(f"{r['row_id']:8} {r.get('pool_id') or '-':19} {r['closing'][:22]:22} "
                   f"{str(r.get('as_of') or '-'):10} "
                   f"{'yes' if r.get('in_candidates') else 'no':>4} "
                   f"{'yes' if r.get('in_window') else 'no':>6} "
                   f"{'yes' if r.get('selected') else 'no':>4} {rank:>8} "
                   f"{r.get('candidates_in_window') or '-':>9}  {r['status']}")
    typer.echo(f"HTTP calls per host: {http_totals()}")
    typer.echo(f"Rows with no closing paper: {len(targets.no_closing_paper)} "
               f"{targets.no_closing_paper}; HUMAN_VERIFIED: YES {targets.human_verified} of "
               f"{targets.rows} rows (provisional).")


def _e5_tools(settings: Any, llm: LLMMode) -> tuple[Any, Any]:
    from adapters.mocks import MockNLI
    from adapters.nli import CrossEncoderNLI

    nli = MockNLI() if llm is LLMMode.mock else CrossEncoderNLI(settings.nli_model)
    return nli, make_reranker(settings)


@app.command("verify-gap")
def verify_gap_command(
    gap_row: Annotated[str, typer.Option(help="Dev gap row ID.")],
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"])],
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    llm: Annotated[LLMMode, typer.Option()] = LLMMode.real,
    max_calls: Annotated[int, typer.Option(help="LLM call budget (V10).")] = 600,
    snapshot: Annotated[str | None, typer.Option()] = None,
) -> None:
    """E5 for one dev gap at one as_of (V7): verdicts are appended, never overwritten."""
    from orchestration.verification import expected_e5_calls, format_verdict, verify_prepared

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    run_id = new_run_id()
    items, errors = _prepare_rows([gap_row], snapshot, profile, run_id,
                                  is_mock=llm is LLMMode.mock)
    if not items:
        typer.echo(f"{gap_row}: {errors.get(gap_row)}")
        raise typer.Exit(1)
    depth = PROFILES[profile.value]
    typer.echo(f"Expected calls (upper bounds): "
               f"{expected_e5_calls(3, depth.passages_per_condition, depth)}; a missing pool "
               "is built first (see build-gap-pool for its HTTP bounds)")
    client = _phase4_llm(settings, llm, max_calls, profile, "verify-gap")
    nli, reranker = _e5_tools(settings, llm)
    svc = _build_services(profile, "verify-gap")
    svc.run_id = run_id
    outcome = verify_prepared(svc, reranker, nli, client, items[0], as_of.date(), run_id=run_id,
                              query_instruction=settings.embedder_query_instruction,
                              is_mock=llm is LLMMode.mock)
    typer.echo(format_verdict(outcome.details))
    typer.echo(f"LLM calls: {llm_call_counts(client.usage.records)}")
    typer.echo(f"HTTP calls per host: {http_totals()}")


@app.command("show-verdict")
def show_verdict(
    gap_row: Annotated[str, typer.Option(help="Dev gap row ID.")],
    as_of: Annotated[datetime | None, typer.Option(formats=["%Y-%m-%d"])] = None,
) -> None:
    """Print stored verdicts of a dev gap (all as_of values unless one is given)."""
    from orchestration.verification import format_verdict, load_details

    items, errors = _prepare_rows([gap_row], None, Profile.fast, new_run_id(), False)
    if not items:
        typer.echo(f"{gap_row}: {errors.get(gap_row)}")
        raise typer.Exit(1)
    found = load_details(_engine(), items[0].gap.gap_id, as_of.date() if as_of else None)
    if not found:
        typer.echo(f"{gap_row}: no stored verdict")
    for details in found:
        typer.echo(format_verdict(details))
        typer.echo("")


@app.command("eval-e5")
def eval_e5(
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    llm: Annotated[LLMMode, typer.Option()] = LLMMode.real,
    max_calls: Annotated[int, typer.Option(help="LLM call budget (V10).")] = 600,
    baselines: Annotated[bool, typer.Option("--baselines/--no-baselines")] = True,
    row: Annotated[list[str] | None, typer.Option(help="Only these rows (repeatable).")]
        = None,
) -> None:
    """Part B: E5 before/after per dev row, metrics, baselines B1-B3 and ablations. Gold is
    read only in eval/. Stored complete verdicts with the same rules, thresholds, profile
    and condition set are reused, so the run resumes across days."""
    from engines.e2_corpus.paper_text import DbPaperText
    from engines.e2_corpus.pool import pool_top_passages
    from engines.e5_verify.rules import RULES_VERSION, b1_status, thresholds_hash
    from eval.e5_eval import (
        B1_HYPOTHESIS,
        B2Answer,
        RunRecord,
        ablation_status,
        closing_paper_ids,
        e5_extra_metrics,
        e5_targets,
        false_partial_runs,
        metrics,
        score_run,
        undetermined_reasons,
    )
    from orchestration.gap_rows import latest_condition_set
    from orchestration.verification import expected_e5_calls, load_details, verify_prepared

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    depth = PROFILES[profile.value]
    t = depth.e5
    targets, summary = e5_targets(settings.gold_dev_dir, date.today())
    if row:
        targets = [x for x in targets if x.row_id in row]
    typer.echo(f"Gold: {summary}")
    bounds = expected_e5_calls(3, depth.passages_per_condition, depth)
    typer.echo(f"Targets: {len(targets)} runs; expected LLM calls (upper bounds): "
               f"{len(targets)} x {bounds} + {len(targets)} B2 calls; budget --max-calls "
               f"{max_calls}; pools are built where missing (HTTP bounds as build-gap-pool)")
    run_id = new_run_id()
    client = _phase4_llm(settings, llm, max_calls, profile, "eval-e5")
    nli, reranker = _e5_tools(settings, llm)
    svc = _build_services(profile, "eval-e5")
    svc.run_id = run_id
    engine = _engine()
    texts = DbPaperText(engine)
    prepared_rows, errors = _prepare_rows(sorted({x.row_id for x in targets}), None, profile,
                                          run_id, is_mock=llm is LLMMode.mock)
    prepared = {p.row_id: p for p in prepared_rows}

    def text_of(chunk_id: str, paper_id: str) -> str | None:
        with Session(engine) as session:
            doc = session.scalar(select(ChunkRow.document_id).where(
                ChunkRow.chunk_id == chunk_id))
        return texts.canonical_text(doc) if doc else None

    runs: list[RunRecord] = []
    for target in targets:
        p = prepared.get(target.row_id)
        rec = RunRecord(target)
        if p is None:
            rec.incomplete = f"not prepared: {errors.get(target.row_id)}"
            runs.append(rec)
            continue
        cs = latest_condition_set(engine, p.gap.gap_id)
        reuse = [d for d in load_details(engine, p.gap.gap_id, target.as_of)
                 if not d.get("incomplete") and d.get("rules_version") == RULES_VERSION
                 and d.get("thresholds_hash") == thresholds_hash(t)
                 and d.get("profile") == profile.value
                 and d.get("condition_set") == (cs.set_id if cs else None)
                 # verdicts from before D-188 carry no pool_search: they used "ann"
                 and d.get("pool_search", "ann") == settings.pool_search]
        if reuse:
            details = reuse[-1]
        else:
            details = verify_prepared(svc, reranker, nli, client, p, target.as_of,
                                      run_id=run_id,
                                      query_instruction=settings.embedder_query_instruction,
                                      is_mock=llm is LLMMode.mock).details
        rec.details = details
        rec.status = details.get("status")
        rec.incomplete = details.get("incomplete")
        rec.invalid_at_source = bool(details.get("invalid_at_source"))
        rec.condition_states = [c["state"] for c in details.get("conditions", [])]
        rec.reason_codes = list(details.get("gap_reason_codes", []))
        ids = closing_paper_ids(engine, target.closing) if target.closing else set()
        score_run(rec, ids, text_of)
        pool_id = details.get("pool_id")
        if baselines and pool_id and not rec.incomplete and not rec.invalid_at_source:
            hypothesis = B1_HYPOTHESIS.format(quote=p.gap.statement)
            top = pool_top_passages(engine, svc.embedder, reranker, pool_id, target.as_of,
                                    hypothesis, p.source, 10, exclude_source_versions=False,
                                    search=settings.pool_search,
                                    query_instruction=settings.embedder_query_instruction)
            scores = nli.predict([(x.chunk.text, hypothesis) for x in top])
            rec.b1 = b1_status([(s.entailment, False) for s in scores], t)
            prompt = load_prompt("b2_status", "v1")
            content = prompt.render(gap_quote=p.gap.statement, passages_json=json.dumps(
                [{"id": f"p{i + 1}", "paper": x.paper.title, "text": x.chunk.text}
                 for i, x in enumerate(top)], ensure_ascii=False, indent=1))
            try:
                answer = client.structured(
                    [{"role": "user", "content": content}], B2Answer,
                    schema_version="b2-status-v1", temperature=0.0,
                    role="long_public" if len(content) > 20_000 else "bulk",
                    sensitivity="public", prompt=prompt)
                rec.b2 = (answer.value.status, answer.value.reason)
            except (CallBudgetExhausted, NoProviderAvailable, LLMValidationError) as exc:
                rec.b2 = None
                typer.echo(f"  B2 failed for {target.row_id} {target.kind}: "
                           f"{type(exc).__name__}")
        runs.append(rec)
        typer.echo(f"{target.row_id} {target.kind} {target.as_of}: E5 "
                   f"{rec.status or 'INCOMPLETE'}; B1 {rec.b1[0] if rec.b1 else '-'}; "
                   f"B2 {rec.b2[0] if rec.b2 else '-'}")

    typer.echo("")
    typer.echo(f"{'row':7} {'run':6} {'as of':10} {'gold':19} {'E5':19} {'B1':19} {'B2':19} "
               f"conditions / cited / reasons")
    for r in runs:
        typer.echo(f"{r.target.row_id:7} {r.target.kind:6} {r.target.as_of!s:10} "
                   f"{r.target.gold:19} {(r.status or 'INCOMPLETE'):19} "
                   f"{(r.b1[0] if r.b1 else '-'):19} {(r.b2[0] if r.b2 else '-'):19} "
                   f"{r.condition_states} {r.cited_papers} {r.reason_codes}"
                   + (" [AI_DRAFTED]" if r.target.ai_drafted else "")
                   + (" [confidence 1]" if r.target.confidence == 1 else "")
                   + (f" [{r.group}]" if r.group.startswith("excluded") else ""))
    headline = [r for r in runs if r.group == "headline"]
    conf1 = [r for r in runs if r.group == "confidence_1"]
    excluded: dict[str, int] = {}
    for r in runs:
        if r.group.startswith("excluded"):
            excluded[r.group] = excluded.get(r.group, 0) + 1
    hv = summary["human_verified"]
    typer.echo("")
    typer.echo(f"HEADLINE (HUMAN_VERIFIED rows: {hv} of {summary['rows']}; "
               f"AI_DRAFTED rows: {summary['ai_drafted']}; provisional)")
    methods = {"E5": lambda r: r.status,
               "B1": lambda r: r.b1[0] if r.b1 else None,
               "B2": lambda r: r.b2[0] if r.b2 else None}
    table = {name: metrics(headline, fn) for name, fn in methods.items()}
    keys = ["runs", "false_closure_rate", "false_partial", "closed_recall", "coverage",
            "accuracy_on_decided"]
    typer.echo(f"{'metric':22} " + " ".join(f"{m:28}" for m in methods))
    for k in keys:
        typer.echo(f"{k:22} " + " ".join(f"{table[m][k][:28]:28}" for m in methods))
    typer.echo("false closure = CLOSED where gold is not CLOSED or on a before run "
               "(PARTIALLY_ADDRESSED does not count); false PARTIAL = PARTIALLY_ADDRESSED where "
               "gold is OPEN, over gold-OPEN runs (D-160)")
    for name, fn in methods.items():
        typer.echo(f"  false PARTIAL runs, {name}: {false_partial_runs(headline, fn) or 'none'}")
    extra = e5_extra_metrics(headline)
    typer.echo(f"E5 / B3 closing-paper recall@20 (papers of the assessed passages): "
               f"{extra['closing_paper_recall@20']}; evidence attribution: "
               f"{extra['evidence_attribution']}; quote verification: "
               f"{extra['quote_verification']}")
    typer.echo("UNDETERMINED reason codes (E5 headline runs; per UNDETERMINED condition):")
    typer.echo(f"  {'reason code':38} {'conditions':>10}  runs")
    for code, n, labels in undetermined_reasons(headline):
        typer.echo(f"  {code:38} {n:>10}  {', '.join(labels)}")
    typer.echo(f"Confidence-1 runs (separate, V12): {len(conf1)}: "
               f"{metrics(conf1, methods['E5'])}")
    typer.echo(f"Excluded runs: {excluded or 'none'}; UNSURE rows not run: "
               f"{summary['unsure_rows']}")
    typer.echo("")
    typer.echo("ABLATIONS (recomputed from stored features, headline runs)")
    variants: list[tuple[str, dict[str, bool]]] = [
        ("E5", {}), ("without NLI", {"use_nli": False}),
        ("without self-description exclusion", {"exclude_self": False}),
        ("without second opinion", {"use_second_opinion": False})]
    for name, flags in variants:
        statuses: dict[int, str | None] = {
            id(r): ablation_status(r.details, t, **flags) for r in headline}

        def lookup(r: RunRecord, st: dict[int, str | None] = statuses) -> str | None:
            return st[id(r)]

        m = metrics(headline, lookup)
        changed = sum(statuses[id(r)] != r.status for r in headline)
        typer.echo(f"  {name:38} false closure {m['false_closure_rate']:14} coverage "
                   f"{m['coverage']:14} accuracy {m['accuracy_on_decided']:14} "
                   f"changed runs {changed}")
    typer.echo("")
    typer.echo(f"LLM calls: {llm_call_counts(client.usage.records)}")
    typer.echo(f"HTTP calls per host: {http_totals()}")
    out = _eval_dir(run_id) / "e5.json"
    out.write_text(json.dumps({"run_id": run_id, "gold": summary, "runs": [
        {"row_id": r.target.row_id, "kind": r.target.kind, "as_of": r.target.as_of,
         "gold": r.target.gold, "e5": r.status, "incomplete": r.incomplete,
         "group": r.group, "conditions": r.condition_states, "cited": r.cited_papers,
         "reasons": r.reason_codes, "b1": r.b1, "b2": r.b2, "recall20": r.recall20,
         "attribution": r.attribution, "quotes": r.quotes,
         "detail_pool": r.details.get("pool_id")} for r in runs],
        "headline": table, "extra": extra}, indent=2, default=str), encoding="utf-8")
    typer.echo(f"Wrote {out}")


@app.command("gold-check")
def gold_check() -> None:
    """Counts of the dev gold set (read only; never data/gold/test): rows, skipped
    placeholders, invalid rows, UNSURE, confidence 1, AI_DRAFTED and HUMAN_VERIFIED."""
    from eval.gold_loaders import gold_summary

    settings = get_settings()
    gaps = load_gap_rows(settings.gold_dev_dir)
    ideas = load_ideas(settings.gold_dev_dir)
    typer.echo(f"Files: {[f.name for f in gaps.files + ideas.files]}")
    typer.echo(f"Gap rows: {gold_summary(gaps.valid, gaps.skipped)}; invalid "
               f"{len(gaps.invalid)}")
    for row in gaps.skipped + gaps.invalid:
        typer.echo(f"  {row.file}:{row.line} {row.row_id}: {'; '.join(row.errors)}")
    typer.echo(f"Ideas: {len(ideas.valid)} valid, {len(ideas.skipped)} skipped, "
               f"{len(ideas.invalid)} invalid")


@app.command("eval-e6")
def eval_e6(
    as_of: Annotated[datetime, typer.Option(formats=["%Y-%m-%d"])] = datetime(2026, 12, 1),
    snapshot: Annotated[list[str] | None, typer.Option(
        help="Snapshot to use for its domain (repeatable); else the domain's latest.")] = None,
    reuse: Annotated[list[str] | None, typer.Option(
        help="IDEA=RUN_ID: score an earlier run folder instead of running again.")] = None,
    profile: Annotated[Profile, typer.Option()] = Profile.fast,
    llm: Annotated[LLMMode, typer.Option()] = LLMMode.real,
    max_calls: Annotated[int | None, typer.Option(help="LLM call budget per run.")] = None,
    pools: Annotated[bool, typer.Option(
        "--pools/--no-pools", help="Verify gaps on closure pools (slow) or skip them; the "
        "E6 metrics use labels and alignments, not gap statuses.")] = True,
) -> None:
    """E6 on the dev ideas that name an anticipating paper or a target gap row (Addendum 6
    C2). Each idea is run end to end (pools and LLM answers are cached); gold is read only
    in eval/. Prints n/N with HUMAN_VERIFIED counts; no significance is claimed."""
    from contracts import GapObject, PaperRole
    from eval.e6_eval import e6_metrics, eval_ideas, fill_from_run, run_paper_ids

    settings = get_settings()
    configure_logging(console=False, secrets=settings.all_secrets())
    engine = _engine()
    with Session(engine) as session:
        chosen = {session.scalar(select(SnapshotRow.domain)
                                 .where(SnapshotRow.snapshot_id == s)): s for s in snapshot or []}
    reused = dict(r.split("=", 1) for r in reuse or [])
    domains = {i.idea_id: i.domain for i in load_ideas(settings.gold_dev_dir).valid}
    results = eval_ideas(settings.gold_dev_dir)
    typer.echo(f"Ideas in scope: {[r.idea_id for r in results]}")
    for res in results:
        domain = domains[res.idea_id]
        snap = chosen.get(domain) or latest_snapshot(engine, domain)
        if snap is None:
            res.failure = f"no snapshot for domain {domain}"
            continue
        if res.known_paper:
            ref = parse_paper_ref(res.known_paper)
            res.known_in_snapshot = ref is not None and resolve_paper(engine, snap, ref) is not None
        try:
            if res.idea_id in reused:
                run_dir = settings.runs_dir / reused[res.idea_id]
                run_id = reused[res.idea_id]
            else:
                outcome = run_pipeline(idea_text=_idea_text(None, res.idea_id), idea_id=res.idea_id,
                                       as_of=as_of.date(), profile=profile.value,
                                       snapshot_id=snap, real_llm=llm == LLMMode.real,
                                       max_calls=max_calls, store_db=pools,
                                       echo=lambda m: typer.echo(m, err=True))
                run_dir, run_id = outcome.run_dir, outcome.run_id
            records: list[Any] = []
            for name, cls in (("GapObject", GapObject), ("PaperRole", PaperRole)):
                path = run_dir / "contracts" / f"{name}.json"
                if path.exists():
                    records += [cls.model_validate(o)
                                for o in json.loads(path.read_text(encoding="utf-8"))]
            details = json.loads((run_dir / "details.json").read_text(encoding="utf-8"))
            with Session(engine) as session:  # run folders hold no PaperRecords (D-184)
                records += repository.load_in(session, PaperRecord, "paper_id",
                                              sorted(run_paper_ids(records, details)))
            fill_from_run(res, run_id, records, details)
        except (CallBudgetExhausted, NoProviderAvailable, OSError) as exc:
            res.failure = f"{type(exc).__name__}: {exc}"[:200]
        typer.echo(f"{res.idea_id} ({res.idea_type}, {snap}) run {res.run_id}: "
                   f"labels {res.labels}; alignment {res.alignments}; "
                   f"known {res.known_paper or res.target_source}: in snapshot "
                   f"{res.known_in_snapshot}, among candidates {res.known_in_candidates}, "
                   f"named {res.anticipation_hit}, gap link {res.gap_link_hit}"
                   + (f"; {len(res.missing_papers)} referenced papers not in the store"
                      if res.missing_papers else "")
                   + (f"; FAILED {res.failure}" if res.failure else ""))
    typer.echo("| Metric | n/N |")
    typer.echo("| --- | --- |")
    for name, (n, total) in e6_metrics(results).items():
        typer.echo(f"| {name} | {n}/{total} |")
    typer.echo("Dev ideas only (the sealed set is never opened); counts, no significance.")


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
