"""D2 date store: resolved dates are appended per resolver version; records are untouched."""

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import httpx
import pytest
from sqlalchemy import Connection, Engine, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from adapters.http_client import CachedHttp
from adapters.scholarly.arxiv import ArxivClient
from contracts import PaperRecord
from core.db import repository
from core.db.models import PaperMetadataRow, PaperRecordRow
from engines.e2_corpus.date_store import load_available_dates, resolve_dates
from tests.factories import prov

pytestmark = pytest.mark.db

FEED = (Path(__file__).resolve().parents[1] / "fixtures" / "api" / "arxiv_feed.xml").read_text(
    encoding="utf-8")
PID = "P-loftqsynthetic1"


@pytest.fixture
def conn(engine: Engine) -> Iterator[Connection]:
    connection = engine.connect()
    trans = connection.begin()
    yield connection
    trans.rollback()
    connection.close()


def _store_loftq_like_paper(conn: Connection) -> None:
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        repository.insert(session, PaperRecord(
            paper_id=PID, doi="10.48550/arxiv.2310.00001", arxiv_id="2310.00001",
            title="Synthetic LoftQ-like paper", first_version_date=date(2024, 5, 31),
            published_date=date(2024, 5, 31), date_source="openalex.publication_date",
            **prov("e2_corpus")))
        session.add(PaperMetadataRow(
            paper_id=PID, provider_ids={"arxiv": "2310.00001"}, citation_counts={},
            date_suspect=False, raw=[{"provider": "openalex",
                                      "record": {"publication_date": "2024-05-31"}}],
            **prov("e2_corpus")))
        session.flush()
        session.commit()


def test_arxiv_v1_moves_the_available_date_earlier_without_touching_the_record(
        conn: Connection, tmp_path: Path) -> None:
    _store_loftq_like_paper(conn)
    http = CachedHttp(tmp_path / "http", client=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text=FEED))))
    report = resolve_dates(conn, [PID], ArxivClient(http), today=date(2026, 11, 26),
                           run_id="R-DATES")
    assert report["counts"]["arxiv_v1"] == 1 and report["counts"]["moved_earlier"] == 1
    assert report["moved_earlier"][0]["after"] == "2023-10-12"
    assert load_available_dates(conn, [PID]) == {PID: (date(2023, 10, 12), False)}
    with Session(bind=conn, join_transaction_mode="create_savepoint") as session:
        stored = session.scalar(select(PaperRecordRow.first_version_date).where(
            PaperRecordRow.paper_id == PID))
    assert stored == date(2024, 5, 31)  # the record is never rewritten
    again = resolve_dates(conn, [PID], None, today=date(2026, 11, 26), run_id="R-DATES2")
    assert again["counts"] == {"already_resolved": 1}
    with pytest.raises(DBAPIError, match="append-only"):
        with conn.begin_nested():
            conn.execute(text("UPDATE paper_available_dates SET date_suspect = true "
                              f"WHERE paper_id = '{PID}'"))


def test_without_the_arxiv_api_the_id_month_end_is_used(conn: Connection) -> None:
    _store_loftq_like_paper(conn)
    report = resolve_dates(conn, [PID], None, today=date(2026, 11, 26), run_id="R-DATES")
    assert report["counts"]["arxiv_id_month_end"] == 1
    assert load_available_dates(conn, [PID]) == {PID: (date(2023, 10, 31), False)}
