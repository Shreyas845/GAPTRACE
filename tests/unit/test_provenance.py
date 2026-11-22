from datetime import UTC, datetime

import pytest

from contracts import PaperRecord
from core.provenance import (
    ProvenanceError,
    assessment_id,
    check_provenance,
    claim_id,
    idea_id,
    producer_name,
    query_id,
    record_hash,
    report_id,
    stamp,
)
from tests.factories import make_condition_assessment

NOW = datetime(2026, 11, 22, 10, 0, tzinfo=UTC)


def test_stamp_sets_every_provenance_field() -> None:
    fields = stamp(run_id="R-1", producer=producer_name("e1_idea", "0.1.0"), is_mock=True,
                   now=NOW)
    assert fields == {"run_id": "R-1", "producer": "e1_idea@0.1.0", "created_at": NOW,
                      "is_mock": True}


def test_check_provenance_requires_run_id() -> None:
    record = PaperRecord(created_at=NOW, producer="e2_corpus@0.1.0", paper_id="P-1", title="t")
    with pytest.raises(ProvenanceError):
        check_provenance(record)


def test_check_provenance_requires_engine_and_version() -> None:
    record = PaperRecord(run_id="R-1", created_at=NOW, producer="e2_corpus", paper_id="P-1",
                         title="t")
    with pytest.raises(ProvenanceError):
        check_provenance(record)


def test_extra_ids_are_deterministic_and_prefixed() -> None:
    assert idea_id("An idea.") == idea_id("An idea.")
    assert idea_id("An idea.").startswith("I-")
    assert claim_id("I-1", "claim").startswith("CL-")
    assert query_id("R-1", 0, "q") == query_id("R-1", 0, "q") != query_id("R-1", 1, "q")
    assert report_id("R-1").startswith("RP-")


def test_record_hash_ignores_created_at_only() -> None:
    a = make_condition_assessment()
    later = a.model_copy(update={"created_at": datetime(2030, 1, 1, tzinfo=UTC)})
    changed = a.model_copy(update={"state": "UNMET"})
    assert record_hash(a) == record_hash(later)
    assert record_hash(a) != record_hash(changed)
    assert assessment_id(a) == "A-" + record_hash(a)[:16]
