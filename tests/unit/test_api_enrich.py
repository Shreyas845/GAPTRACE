"""Additive, read-only report fields for the UI (D-185, P-UI-1, P-UI-2): the closing paper
and the stored status before it, and the passage and section around each quote. No status
is assigned here; every value is read from stored records or is null with a note."""

from datetime import UTC, date, datetime
from typing import Any

from api.enrich import ENRICH_VERSION, ChunkInfo, StoredVerdict, enrich, gap_timeline, passages

TEXT = "Intro words. We do not consider it for comparison. Closing words."
QUOTE = "We do not consider it for comparison."


def ev(eid: str, paper: str, chunk: str = "C-1", start: int = 1013, quote: str = QUOTE
       ) -> dict[str, Any]:
    return {"evidence_id": eid, "paper_id": paper, "paper_title": f"title {paper}",
            "chunk_id": chunk, "quote": quote, "char_start": start,
            "char_end": start + len(quote), "quote_verified": True, "abstract_only": False}


def cond(cid: str, state: str, support: list[dict[str, Any]]) -> dict[str, Any]:
    return {"condition_id": cid, "text": "t", "state": state, "adequacy": "MODERATE",
            "evidence_strength": "DEMONSTRATED", "reason_codes": [], "support": support,
            "counter_ids": [], "summary": ""}


def gap(status: str, conditions: list[dict[str, Any]], gid: str = "G-1",
        rule: str = "e5-rules-3") -> dict[str, Any]:
    return {"gap_id": gid, "statement": "s", "source_paper": {"paper_id": "P-src", "title": "x"},
            "t0": "2022-01-01", "source_quotes": [ev("E-src", "P-src")], "status": status,
            "invalid_at_source": False, "as_of": "2026-12-01", "rule_version": rule,
            "search_rounds": 0, "conditions": conditions, "summary": ""}


DATES = {"P-a": date(2023, 5, 23), "P-b": date(2024, 2, 1), "P-c": date(2023, 1, 10),
         "P-src": date(2022, 1, 1)}


def verdict(as_of: date, status: str, rule: str = "e5-rules-3", gid: str = "G-1",
            hour: int = 0) -> StoredVerdict:
    return StoredVerdict(gap_id=gid, as_of=as_of, status=status, rule_version=rule,
                         created_at=datetime(2026, 12, 1, hour, tzinfo=UTC))


def test_the_closing_paper_is_the_latest_of_each_conditions_earliest_support() -> None:
    g = gap("CLOSED", [cond("K-1", "MET", [ev("E-1", "P-b"), ev("E-2", "P-c")]),
                       cond("K-2", "PARTLY_MET", [ev("E-3", "P-a")]),
                       cond("K-3", "UNMET", [ev("E-4", "P-b")])])
    out = gap_timeline([g], DATES, [])["G-1"]
    # K-1 is first supported by P-c (2023-01-10), K-2 by P-a (2023-05-23): the later one.
    assert out["closing_paper"] == {"paper_id": "P-a", "title": "title P-a",
                                    "available_date": "2023-05-23"}
    assert out["basis_conditions"] == ["K-1", "K-2"]


def test_status_before_is_the_latest_stored_verdict_of_the_same_rules_before_the_date() -> None:
    g = gap("PARTIALLY_ADDRESSED", [cond("K-1", "PARTLY_MET", [ev("E-1", "P-a")])])
    stored = [verdict(date(2023, 5, 1), "OPEN", hour=1), verdict(date(2023, 5, 1), "UNDETERMINED"),
              verdict(date(2023, 4, 1), "UNDETERMINED"),
              verdict(date(2023, 5, 20), "OPEN", rule="e5-rules-2"),
              verdict(date(2023, 5, 23), "CLOSED"),
              verdict(date(2023, 5, 2), "OPEN", gid="G-other")]
    out = gap_timeline([g], DATES, stored)["G-1"]
    assert out["status_before"] == {"status": "OPEN", "as_of": "2023-05-01",
                                    "rule_version": "e5-rules-3"}
    assert out["note"] is None


def test_no_earlier_verdict_gives_null_with_a_note() -> None:
    g = gap("PARTIALLY_ADDRESSED", [cond("K-1", "PARTLY_MET", [ev("E-1", "P-a")])])
    out = gap_timeline([g], DATES, [verdict(date(2026, 12, 1), "PARTIALLY_ADDRESSED")])["G-1"]
    assert out["closing_paper"]["paper_id"] == "P-a"
    assert out["status_before"] is None
    assert out["note"] == ("No verdict under e5-rules-3 was stored for a date before "
                           "2023-05-23.")


def test_open_and_undetermined_gaps_have_no_closing_paper() -> None:
    for status in ("OPEN", "UNDETERMINED"):
        out = gap_timeline([gap(status, [cond("K-1", "UNMET", [])])], DATES, [])["G-1"]
        assert out["closing_paper"] is None and out["status_before"] is None
        assert out["note"] == "Only CLOSED or PARTIALLY_ADDRESSED gaps have a closing paper."


def test_an_undated_supporting_paper_gives_null_with_a_note() -> None:
    g = gap("CLOSED", [cond("K-1", "MET", [ev("E-1", "P-unknown")])])
    out = gap_timeline([g], DATES, [])["G-1"]
    assert out["closing_paper"] is None
    assert out["note"] == "A supporting paper of K-1 has no stored available date."


def test_passages_give_the_section_and_quote_offsets_inside_the_chunk() -> None:
    chunks = {"C-1": ChunkInfo(chunk_id="C-1", section="2.3 RELATED WORK", char_start=1000,
                               text=TEXT)}
    report = [{"title": "Gap verdicts", "items": [gap("CLOSED", [cond("K-1", "MET", [
        ev("E-1", "P-a")])])]},
              {"title": "Alignment", "items": [{"claim_id": "C1", "evidence": [
                  ev("E-9", "P-b", chunk="C-missing")]}]}]
    out = passages(report, chunks)
    p = out["E-1"]
    assert p is not None
    assert p["section"] == "2.3 RELATED WORK" and p["text"] == TEXT
    assert TEXT[p["quote_start"]:p["quote_end"]] == QUOTE
    assert p["quote_in_passage"] is True
    assert set(out) == {"E-src", "E-1", "E-9"}
    assert out["E-9"] is None  # no stored chunk: no passage, never a made-up one


def test_a_quote_that_does_not_sit_at_its_offsets_is_searched_then_left_unmarked() -> None:
    chunks = {"C-1": ChunkInfo(chunk_id="C-1", section=None, char_start=1000, text=TEXT)}
    shifted = [{"title": "Gap verdicts", "items": [
        gap("OPEN", [cond("K-1", "UNMET", [ev("E-1", "P-a", start=1002)])])]}]
    p = passages(shifted, chunks)["E-1"]
    assert p is not None
    assert TEXT[p["quote_start"]:p["quote_end"]] == QUOTE and p["quote_in_passage"] is True
    absent = [{"title": "Gap verdicts", "items": [
        gap("OPEN", [cond("K-1", "UNMET", [ev("E-1", "P-a", quote="not in the text")])])]}]
    q = passages(absent, chunks)["E-1"]
    assert q is not None
    assert q["quote_start"] is None and q["quote_in_passage"] is False and q["text"] == TEXT


class FakeStore:
    def __init__(self) -> None:
        self.asked: dict[str, list[str]] = {}

    def chunks(self, ids: list[str]) -> dict[str, ChunkInfo]:
        self.asked["chunks"] = ids
        return {"C-1": ChunkInfo(chunk_id="C-1", section="Intro", char_start=1000, text=TEXT)}

    def available_dates(self, paper_ids: list[str]) -> dict[str, date | None]:
        self.asked["papers"] = paper_ids
        return dict(DATES)

    def verdicts(self, gap_ids: list[str]) -> list[StoredVerdict]:
        self.asked["gaps"] = gap_ids
        return [verdict(date(2023, 1, 1), "OPEN")]


def test_enrich_asks_the_store_only_for_ids_in_the_report() -> None:
    store = FakeStore()
    report = [{"title": "Gap verdicts", "items": [
        gap("CLOSED", [cond("K-1", "MET", [ev("E-1", "P-a")])])]}]
    out = enrich(report, store)
    assert out["enrichment"] == {"version": ENRICH_VERSION, "note": None}
    assert out["gap_timeline"]["G-1"]["status_before"]["status"] == "OPEN"
    assert set(out["passages"]) == {"E-src", "E-1"}
    assert store.asked == {"chunks": ["C-1"], "papers": ["P-a"], "gaps": ["G-1"]}


def test_a_store_failure_leaves_the_fields_empty_with_a_note() -> None:
    class Broken(FakeStore):
        def chunks(self, ids: list[str]) -> dict[str, ChunkInfo]:
            raise ConnectionError("db down")

    out = enrich([{"title": "Gap verdicts", "items": [gap("OPEN", [])]}], Broken())
    assert out["gap_timeline"] == {} and out["passages"] == {}
    assert out["enrichment"]["note"] == "Stored records could not be read (ConnectionError)."
