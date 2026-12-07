from datetime import date
from pathlib import Path

import pytest

from eval.gold_loaders import (
    GAP_COLUMNS,
    IDEA_COLUMNS,
    PaperRef,
    load_gap_rows,
    load_ideas,
    parse_paper_ref,
)
from eval.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k

GAP_HEADER = ",".join(GAP_COLUMNS)
IDEA_HEADER = ",".join(IDEA_COLUMNS)
GOOD_GAP = ('G1,Tester,Retrieval-augmented and efficient language models,arXiv:2005.00001,2020,'
            '"Readers process every passage at full length.",4 Limitations,EXPLICIT,'
            'arXiv:2109.00004,20-09-2021,Shows compression.,PARTIALLY_ADDRESSED,2,notes')


def write(tmp_path: Path, name: str, header: str, *rows: str) -> Path:
    d = tmp_path / "gold" / "dev"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return d


def test_valid_gap_row_is_normalized(tmp_path: Path) -> None:
    result = load_gap_rows(write(tmp_path, "gaprows_tester.csv", GAP_HEADER, GOOD_GAP))
    assert result.invalid == []
    (row,) = result.valid
    assert row.domain == "nlp"
    assert row.source_paper == PaperRef("arxiv", "2005.00001")
    assert row.closing_paper == PaperRef("arxiv", "2109.00004")
    assert row.closing_paper_date == date(2021, 9, 20)
    assert row.confidence == 2 and row.gap_type == "EXPLICIT"


def test_none_found_and_iso_dates_and_supply_chain_domain(tmp_path: Path) -> None:
    rows = [
        'G2,Tester,AI and ML methods in supply chain management,10.0000/Fixture.1,2019,'
        '"Quote.",Limitations,IMPLICIT,NONE_FOUND,,,UNSURE,1,searched 15 min',
        'G3,Tester,scm,10.0000/fixture.2,2020,"Quote.",Discussion,EXPLICIT,10.0000/fixture.3,'
        '2022-04-01,Closes it.,CLOSED,3,',
    ]
    result = load_gap_rows(write(tmp_path, "gaprows_tester.csv", GAP_HEADER, *rows))
    assert result.invalid == []
    g2, g3 = result.valid
    assert g2.domain == "scm" and g2.closing_paper is None and g2.closing_paper_date is None
    assert g2.source_paper == PaperRef("doi", "10.0000/fixture.1")
    assert g3.closing_paper_date == date(2022, 4, 1)


def test_invalid_rows_are_reported_without_failing(tmp_path: Path) -> None:
    rows = [
        GOOD_GAP,
        GOOD_GAP.replace("G1,", "G4,").replace("EXPLICIT", "MAYBE"),
        GOOD_GAP.replace("G1,", "G5,").replace("PARTIALLY_ADDRESSED,2", "PARTIALLY_ADDRESSED,7"),
        GOOD_GAP.replace("G1,", "G6,").replace("arXiv:2005.00001", "not-an-id"),
        GOOD_GAP.replace("G1,", "G7,").replace("20-09-2021", ""),
        GOOD_GAP.replace("G1,", "G8,").replace("Retrieval-augmented and efficient language models",
                                               "astronomy"),
        GOOD_GAP,
    ]
    result = load_gap_rows(write(tmp_path, "gaprows_tester.csv", GAP_HEADER, *rows))
    assert [r.row_id for r in result.valid] == ["G1"]
    errors = {r.row_id: r.errors for r in result.invalid}
    assert "gap_type" in errors["G4"][0]
    assert "confidence" in errors["G5"][0]
    # Since Phase 4B 0.2 a row whose source is not an arXiv ID or DOI is a skipped
    # placeholder, not an invalid row.
    assert "source_paper_id" in {s.row_id: s.errors for s in result.skipped}["G6"][0]
    assert "closing_paper_date" in errors["G7"][0]
    assert "domain" in errors["G8"][0]
    assert any("duplicate row_id" in e for e in errors["G1"])
    assert all(r.line >= 2 for r in result.invalid)


def test_wrong_header_marks_the_whole_file_invalid(tmp_path: Path) -> None:
    result = load_gap_rows(write(tmp_path, "gaprows_bad.csv", "row_id,quote", "x,y"))
    assert result.valid == [] and "header" in result.invalid[0].errors[0]


def test_ideas_are_validated(tmp_path: Path) -> None:
    rows = [
        'I1,Tester,nlp,"One sentence here. Two sentences here. Three sentences here.",'
        'ANTICIPATED,arXiv:2305.14314,,note',
        'I2,Tester,nlp,"Only one sentence.",GAP_TARGETING,,G1,note',
        'I3,Tester,nlp,"One. Two. Three.",ANTICIPATED,,,note',
    ]
    result = load_ideas(write(tmp_path, "ideas_tester.csv", IDEA_HEADER, *rows))
    assert [i.idea_id for i in result.valid] == ["I1"]
    errors = {r.row_id: " ".join(r.errors) for r in result.invalid}
    assert "3 to 5 sentences" in errors["I2"]
    assert "anticipating_paper_id" in errors["I3"]


def test_partially_anticipated_ideas_are_valid_with_or_without_a_paper(tmp_path: Path) -> None:
    """D-184: PARTIALLY_ANTICIPATED is an idea type; its anticipating paper is optional."""
    text = '"One sentence here. Two sentences here. Three sentences here."'
    rows = [f"P1,Tester,scm,{text},PARTIALLY_ANTICIPATED,,,note",
            f"P2,Tester,scm,{text},PARTIALLY_ANTICIPATED,arXiv:1803.08475,,note",
            f"P3,Tester,scm,{text},PARTLY,,,note"]
    result = load_ideas(write(tmp_path, "ideas_tester.csv", IDEA_HEADER, *rows))
    assert [i.idea_id for i in result.valid] == ["P1", "P2"]
    assert "PARTIALLY_ANTICIPATED" in result.invalid[0].errors[0]


def test_refuses_to_read_the_sealed_test_set(tmp_path: Path) -> None:
    sealed = tmp_path / "data" / "gold" / "test"
    sealed.mkdir(parents=True)
    with pytest.raises(ValueError, match="gold/test"):
        load_gap_rows(sealed)


def test_paper_refs() -> None:
    assert parse_paper_ref("arXiv:2004.12832") == PaperRef("arxiv", "2004.12832")
    assert parse_paper_ref("2004.12832") == PaperRef("arxiv", "2004.12832")
    assert parse_paper_ref("https://doi.org/10.1145/ABC") == PaperRef("doi", "10.1145/abc")
    assert parse_paper_ref("NONE_FOUND") is None


def test_metrics_on_toy_rankings() -> None:
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d", "z"}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert precision_at_k(ranked, relevant, 2) == pytest.approx(0.5)
    assert precision_at_k(ranked, relevant, 10) == pytest.approx(2 / 10)
    assert mrr([ranked, ["z"], ["x"]], [relevant, relevant, relevant]) == pytest.approx(
        (1 / 2 + 1 + 0) / 3)
    ideal = 1 + 1 / 1.5849625007211562 + 1 / 2.0
    dcg = 1 / 1.5849625007211562 + 1 / 2.321928094887362
    assert ndcg_at_k(ranked, relevant, 4) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["x"], set(), 5) == 0.0
    assert recall_at_k([], set(), 5) == 0.0


def test_placeholder_rows_are_skipped_and_counted_not_rejected(tmp_path: Path) -> None:
    """Phase 4B 0.2: template rows without a real source ID or quote are skipped."""
    from eval.gold_loaders import GAP_COLUMNS, gold_summary, load_gap_rows

    rows = [
        'XX-G01,X,scm,arXiv:2005.00001,2020,"A real quote of a gap.",4,EXPLICIT,'
        'arXiv:2109.00004,20-09-2021,Shows it.,PARTIALLY_ADDRESSED,2,'
        '"AI_DRAFTED: YES. HUMAN_VERIFIED: NO"',
        'XX-G02,X,scm,<paste arXiv id>,2020,"Quote.",4,EXPLICIT,NONE_FOUND,,,OPEN,2,template',
        'XX-G03,X,scm,arXiv:2005.00002,2020,,4,EXPLICIT,NONE_FOUND,,,OPEN,2,empty quote',
        'XX-G04,X,scm,arXiv:2005.00003,2020,"Another quote.",4,EXPLICIT,NONE_FOUND,,,UNSURE,1,'
        '"HUMAN_VERIFIED: YES, X, 2026-11-27"',
    ]
    (tmp_path / "gaprows_x.csv").write_text(",".join(GAP_COLUMNS) + "\n" + "\n".join(rows)
                                            + "\n", encoding="utf-8")
    loaded = load_gap_rows(tmp_path)
    assert [r.row_id for r in loaded.valid] == ["XX-G01", "XX-G04"]
    assert [s.row_id for s in loaded.skipped] == ["XX-G02", "XX-G03"]
    assert loaded.invalid == []
    summary = gold_summary(loaded.valid, loaded.skipped)
    assert summary == {"rows": 2, "skipped_placeholders": 2, "unsure": 1,
                       "confidence_1": 1, "ai_drafted": 1, "human_verified": 1}
