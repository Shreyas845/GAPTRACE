"""`gaptrace` command line (DECISIONS D-053)."""

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import httpx
import typer
from sqlalchemy.exc import OperationalError

from core.config import PROVIDER_NAMES, get_settings
from orchestration.runner import run_pipeline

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
) -> None:
    """Run the workflow on mocks (Phase 1) and write a run folder named by run ID."""
    try:
        outcome = run_pipeline(idea_text=idea_file.read_text(encoding="utf-8"),
                               as_of=as_of.date(), profile=profile.value, runs_dir=runs_dir,
                               store_db=db)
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
