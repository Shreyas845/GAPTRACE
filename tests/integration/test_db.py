from collections.abc import Callable

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, func, inspect, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from contracts import BaseContract, GapVerdict, PaperRecord
from core.db import Base, models, repository
from core.db.models import APPEND_ONLY_TABLES, CONTRACT_MODELS, GapVerdictRow
from core.db.repository import AppendOnlyViolation
from core.provenance import ProvenanceError
from tests.factories import (
    ALL_FACTORIES,
    RUN_ID,
    make_closure_condition,
    make_gap_verdict,
    make_paper_record,
)

pytestmark = pytest.mark.db

EXPECTED_TABLES = {
    "alembic_version", "runs", "run_contexts", "idea_profiles", "paper_records", "paper_roles",
    "documents", "chunks", "retrieval_hits", "evidence_records", "gap_objects",
    "closure_conditions", "condition_assessments", "gap_verdicts", "claim_assessments",
    "feasibility_profiles", "reports",
    "document_texts", "paper_metadata", "pdf_acquisitions", "citation_edges", "snapshots",
    "snapshot_papers", "document_parses",
    "paper_available_dates", "gap_pools", "gap_pool_papers", "condition_sets",
    "verdict_details", "assessment_details", "pool_rankings",
}


def count(session: Session, row_type: type[Base]) -> int:
    query = select(func.count()).select_from(row_type).where(
        row_type.run_id == RUN_ID)  # type: ignore[attr-defined]
    return session.scalar(query) or 0


def test_migration_creates_every_table_and_vector_column(engine: Engine) -> None:
    assert set(inspect(engine).get_table_names()) == EXPECTED_TABLES
    with engine.connect() as conn:
        ext = conn.scalar(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))
        col = conn.scalar(text(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"))
    assert ext == "vector"
    assert col == "vector(768)"


def test_chunk_embeddings_have_an_hnsw_cosine_index(engine: Engine) -> None:
    with engine.connect() as conn:
        definition = conn.scalar(text(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_embedding_hnsw'"))
    assert definition is not None
    assert "USING hnsw" in definition and "vector_cosine_ops" in definition


def test_canonical_text_is_immutable(session: Session) -> None:
    session.execute(text(
        "INSERT INTO document_texts (document_id, text, char_count, page_count, spans, parser, "
        f"parser_version, run_id, producer, created_at, is_mock) VALUES ('D-immutable', 'abc', "
        f"3, 1, '[]', 'p', '1', '{RUN_ID}', 'e2_corpus@0.2.0', now(), true)"))
    for statement in ("UPDATE document_texts SET text = 'xyz' WHERE document_id = 'D-immutable'",
                      "DELETE FROM document_texts WHERE document_id = 'D-immutable'"):
        with pytest.raises(DBAPIError, match="append-only"):
            with session.begin_nested():
                session.execute(text(statement))


def test_a_second_parser_version_adds_a_row_and_parse_rows_are_immutable(
        session: Session) -> None:
    for version in ("0.2", "0.3"):
        session.execute(text(
            "INSERT INTO document_texts (document_id, parser_version, text, char_count, "
            f"page_count, spans, parser, run_id, producer, created_at, is_mock) VALUES "
            f"('D-two', '{version}', 'text {version}', 8, 1, '[]', 'p', '{RUN_ID}', "
            "'e2_corpus@0.3.0', now(), true)"))
        session.execute(text(
            "INSERT INTO document_parses (document_id, parser_version, parser, parse_status, "
            f"has_full_text, warnings, run_id, producer, created_at, is_mock) VALUES ('D-two', "
            f"'{version}', 'p', 'ok', true, '[]', '{RUN_ID}', 'e2_corpus@0.3.0', now(), true)"))
    texts = session.scalars(text(
        "SELECT text FROM document_texts WHERE document_id = 'D-two' ORDER BY parser_version"))
    assert list(texts) == ["text 0.2", "text 0.3"]
    with pytest.raises(DBAPIError, match="append-only"):
        with session.begin_nested():
            session.execute(text("UPDATE document_parses SET parse_status = 'failed' "
                                 "WHERE document_id = 'D-two'"))


def test_migration_matches_models(engine: Engine) -> None:
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def test_every_contract_has_a_table() -> None:
    produced = {type(factory()) for factory in ALL_FACTORIES}
    assert produced == set(CONTRACT_MODELS)


@pytest.mark.parametrize("factory", ALL_FACTORIES, ids=lambda f: f.__name__)
def test_contract_round_trip(session: Session, factory: Callable[[], BaseContract]) -> None:
    record = factory()
    assert repository.insert(session, record) is True
    loaded = repository.load(session, type(record), run_id=RUN_ID)
    assert loaded == [record]


def test_reinserting_same_record_is_idempotent(session: Session) -> None:
    paper = make_paper_record()
    assert repository.insert(session, paper) is True
    assert repository.insert(session, paper) is False
    assert count(session, models.PaperRecordRow) == 1


def test_reinserting_same_verdict_with_new_timestamp_is_idempotent(session: Session) -> None:
    verdict = make_gap_verdict()
    later = verdict.model_copy(update={"created_at": verdict.created_at.replace(year=2027)})
    assert repository.insert_many(session, [verdict, later]) == 1
    assert count(session, GapVerdictRow) == 1


def test_reassessment_appends_a_new_row(session: Session) -> None:
    verdict = make_gap_verdict()
    reassessed = verdict.model_copy(update={"status": "UNDETERMINED", "rule_version": "0.2"})
    repository.insert_many(session, [verdict, reassessed])
    rows = repository.load(session, GapVerdict, run_id=RUN_ID)
    assert sorted(r.status for r in rows) == ["PARTIALLY_ADDRESSED", "UNDETERMINED"]


def test_orm_cannot_update_append_only_rows(session: Session) -> None:
    repository.insert(session, make_gap_verdict())
    row = session.scalars(select(GapVerdictRow).where(GapVerdictRow.run_id == RUN_ID)).one()
    row.status = "CLOSED"
    with pytest.raises(AppendOnlyViolation):
        session.flush()


def test_orm_cannot_delete_append_only_rows(session: Session) -> None:
    repository.insert(session, make_gap_verdict())
    row = session.scalars(select(GapVerdictRow).where(GapVerdictRow.run_id == RUN_ID)).one()
    session.delete(row)
    with pytest.raises(AppendOnlyViolation):
        session.flush()


@pytest.mark.parametrize("table", sorted(APPEND_ONLY_TABLES))
def test_database_trigger_blocks_update_and_delete(session: Session, table: str) -> None:
    factory = {"closure_conditions": "make_closure_condition",
               "condition_assessments": "make_condition_assessment",
               "gap_verdicts": "make_gap_verdict",
               "claim_assessments": "make_claim_assessment",
               "feasibility_profiles": "make_feasibility_profile"}[table]
    record = next(f for f in ALL_FACTORIES if f.__name__ == factory)()
    repository.insert(session, record)
    for statement in (f"UPDATE {table} SET run_id = 'x' WHERE run_id = '{RUN_ID}'",
                      f"DELETE FROM {table} WHERE run_id = '{RUN_ID}'"):
        with pytest.raises(DBAPIError, match="append-only"):
            with session.begin_nested():
                session.execute(text(statement))


def test_repository_has_no_update_or_delete_path() -> None:
    names = [n.lower() for n in dir(repository) if not n.startswith("_")]
    assert not [n for n in names if "update" in n or "delete" in n or "upsert" in n]


def test_invalid_vocabulary_rejected_by_database(session: Session) -> None:
    repository.insert(session, make_gap_verdict())
    with pytest.raises(DBAPIError):
        with session.begin_nested():
            session.execute(text(
                "INSERT INTO gap_verdicts (record_hash, run_id, producer, created_at, is_mock, "
                "gap_id, as_of, status, invalid_at_source, assessment_ids, search_rounds, "
                "rule_version) VALUES ('h', 'R', 'p@1', now(), true, 'G', '2026-12-01', "
                "'RESOLVED', false, '[]', 0, '1')"))


def test_record_without_run_id_is_refused(session: Session) -> None:
    orphan = make_paper_record().model_copy(update={"run_id": None})
    with pytest.raises(ProvenanceError):
        repository.insert(session, orphan)


def test_paper_record_round_trip_keeps_dates(session: Session) -> None:
    paper = make_paper_record()
    repository.insert(session, paper)
    (loaded,) = repository.load(session, PaperRecord, paper_id=paper.paper_id)
    assert loaded.published_date == paper.published_date


def test_a_frozen_condition_cannot_be_edited_and_a_new_version_is_a_new_row(
        session: Session) -> None:
    """D4: a change to a frozen condition is a new version with a new condition_id."""
    from contracts.ids import condition_id

    frozen = make_closure_condition()
    repository.insert(session, frozen)
    row = session.scalars(select(models.ClosureConditionRow).where(
        models.ClosureConditionRow.condition_id == frozen.condition_id)).one()
    row.text = "edited"
    with pytest.raises(AppendOnlyViolation):
        session.flush()
    session.rollback()
    revised_text = frozen.text + " at 65B scale"
    revised = frozen.model_copy(update={
        "text": revised_text, "version": frozen.version + 1,
        "condition_id": condition_id(frozen.gap_id, revised_text, frozen.version + 1)})
    assert repository.insert(session, frozen) is True
    assert repository.insert(session, revised) is True
    assert count(session, models.ClosureConditionRow) == 2


def test_row_extras_fill_non_contract_columns_per_row(session: Session) -> None:
    """D-137: the case_folded flag lives beside the evidence row (the contract is frozen)."""
    from contracts import EvidenceRecord
    from tests.factories import make_evidence_record

    plain = make_evidence_record()
    folded = plain.model_copy(update={"evidence_id": "E-casefolded00001"})
    flags = {folded.evidence_id: True}
    repository.insert_many(session, [plain, folded], row_extras=lambda r: (
        {"case_folded": flags.get(r.evidence_id, False)} if isinstance(r, EvidenceRecord)
        else {}))
    rows = dict(session.execute(select(models.EvidenceRecordRow.evidence_id,
                                       models.EvidenceRecordRow.case_folded).where(
        models.EvidenceRecordRow.run_id == RUN_ID)).all())
    assert rows == {plain.evidence_id: False, folded.evidence_id: True}
