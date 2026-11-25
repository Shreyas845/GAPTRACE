from typing import Any

import pytest

from engines.e2_corpus.chunking import CHUNKER_VERSION, chunk_document, count_tokens
from engines.e2_corpus.parse import (
    PARSER_NAME,
    _Block,
    _merge_split_numbers,
    _title_blocks,
    clean_text,
    parse_pdf,
)
from tests.fakes.pdfs import (
    make_bad_pdf,
    make_dash_abstract_pdf,
    make_elsevier_abstract_pdf,
    make_iclr_style_pdf,
    make_ieee_pdf,
    make_no_abstract_chapter_pdf,
    make_paper_pdf,
    make_two_column_probe,
    make_unlabelled_abstract_pdf,
    paragraph,
)

LONG_SECTIONS = [
    ("1 Introduction", [paragraph(f"topic {i}", 6) for i in range(6)]),
    ("2 Method", [paragraph(f"method part {i}", 6) for i in range(8)]),
    ("3 Results", [paragraph("results", 6)]),
]


@pytest.fixture(scope="module")
def parsed():
    return parse_pdf(make_paper_pdf())


def test_two_column_reading_order() -> None:
    doc = parse_pdf(make_two_column_probe())
    text = doc.canonical_text
    assert text.index("LEFTA") < text.index("LEFTB") < text.index("RIGHTA")


def test_title_abstract_headings_and_quality(parsed) -> None:
    assert parsed.status == "ok", parsed.warnings
    assert parsed.parser == PARSER_NAME and parsed.parser_version
    assert parsed.title == "A Fixture Study of Passage Compression for Readers"
    headings = [s.section for s in parsed.spans if s.kind == "heading"]
    assert headings[:3] == ["Abstract", "1 Introduction", "2 Method"]
    assert "2.1 Compression Details" in headings and "4 Limitations" in headings
    abstract = [s for s in parsed.spans if s.section == "Abstract" and s.kind == "body"]
    assert abstract and "compressing retrieved passages" in \
        parsed.canonical_text[abstract[0].start:abstract[0].end]
    assert parsed.quality["abstract_found"] and parsed.quality["sections_found"] >= 4


def test_references_and_boilerplate_are_labelled(parsed) -> None:
    kinds = {parsed.canonical_text[s.start:s.end]: s.kind for s in parsed.spans}
    refs = [t for t, k in kinds.items() if k == "references"]
    assert any(t.startswith("[1] Fixture Author") for t in refs)
    boiler = [t for t, k in kinds.items() if k == "boilerplate"]
    assert "Fixture Workshop on Retrieval 2021" in boiler
    assert "1" in boiler or "2" in boiler


def test_canonical_text_pages_joined_with_form_feeds_and_spans_carry_pages(parsed) -> None:
    assert parsed.page_count >= 2
    assert parsed.canonical_text.count("\f") == parsed.page_count - 1
    for span in parsed.spans:
        page_index = parsed.canonical_text.count("\f", 0, span.start)
        assert span.page == page_index + 1
        assert "\f" not in parsed.canonical_text[span.start:span.end]


def test_low_quality_parse_is_quarantined_with_reasons() -> None:
    doc = parse_pdf(make_bad_pdf())
    assert doc.status == "quarantined"
    assert {"sections_missing", "abstract_missing", "text_too_short"} <= set(doc.warnings)


def test_iclr_style_title_abstract_and_split_section_numbers() -> None:
    doc = parse_pdf(make_iclr_style_pdf())
    assert doc.title == "FIXTURE: EFFICIENT CONTEXT WINDOWS FOR LARGE LANGUAGE MODELS"
    headings = [s.section for s in doc.spans if s.kind == "heading"]
    assert headings == ["Abstract", "1 INTRODUCTION", "2 METHOD", "3 RESULTS"]
    assert doc.quality["abstract_found"]
    assert doc.status == "ok", doc.warnings


def block(text: str, x0: float, y0: float, x1: float, size: float = 11.0,
          bold: float = 1.0) -> _Block:
    return _Block(1, x0, y0, x1, y0 + size, text, size, bold, False)


def test_section_number_in_its_own_block_is_merged_with_the_heading_text() -> None:
    blocks = [block("1", 50, 300, 56), block("INTRODUCTION", 70, 300.5, 160),
              block("Body text follows here.", 50, 320, 290, size=9, bold=0.0),
              block("2.1", 50, 400, 62), block("Details", 75, 400, 120)]
    merged = _merge_split_numbers(blocks)
    assert [b.text for b in merged] == ["1 INTRODUCTION", "Body text follows here.",
                                        "2.1 Details"]


def test_a_number_on_another_line_is_not_merged() -> None:
    blocks = [block("3", 50, 300, 56), block("Something below", 70, 330, 160)]
    assert [b.text for b in _merge_split_numbers(blocks)] == ["3", "Something below"]


def test_title_spanning_several_blocks_is_joined() -> None:
    blocks = [block("FIXTURE: EFFICIENT CONTEXT WINDOWS FOR", 50, 60, 545, size=17),
              block("LARGE LANGUAGE MODELS", 50, 90, 400, size=17),
              block("Author One", 50, 130, 200, size=10, bold=0.0)]
    titles = _title_blocks(blocks, body_size=9.0, page_height=842.0)
    assert [b.text for b in titles] == ["FIXTURE: EFFICIENT CONTEXT WINDOWS FOR",
                                        "LARGE LANGUAGE MODELS"]


def _abstract_text(doc: Any) -> str:
    return " ".join(doc.canonical_text[s.start:s.end] for s in doc.spans
                    if s.section == "Abstract" and s.kind == "body")


def test_dash_abstract_after_bold_author_lines() -> None:
    doc = parse_pdf(make_dash_abstract_pdf())
    assert doc.status == "ok", doc.warnings
    assert "replenishment policies" in _abstract_text(doc)
    headings = [s.section for s in doc.spans if s.kind == "heading"]
    assert not any("Fixture" in h for h in headings if h)  # author lines are not headings
    assert "I. INTRODUCTION" in headings


def test_elsevier_letter_spaced_abstract_label() -> None:
    doc = parse_pdf(make_elsevier_abstract_pdf())
    assert doc.status == "ok", doc.warnings
    assert "replenishment policies" in " ".join(_abstract_text(doc).split())


def test_ieee_capitals_heading_and_drop_cap() -> None:
    doc = parse_pdf(make_ieee_pdf())
    assert doc.status == "ok", doc.warnings
    headings = [s.section for s in doc.spans if s.kind == "heading"]
    assert "I. INTRODUCTION" in headings and "E" not in headings
    assert "replenishment policies" in _abstract_text(doc)


def test_unlabelled_abstract_is_inferred_and_flagged() -> None:
    doc = parse_pdf(make_unlabelled_abstract_pdf())
    assert doc.status == "ok", doc.warnings
    assert "abstract_inferred" in doc.warnings
    abstract = _abstract_text(doc)
    assert "replenishment policies" in abstract and "Copyright" not in abstract


def test_document_without_any_abstract_stays_quarantined() -> None:
    doc = parse_pdf(make_no_abstract_chapter_pdf())
    assert doc.status == "quarantined" and "abstract_missing" in doc.warnings


def test_nul_characters_are_removed_before_canonical_text() -> None:
    assert clean_text("LoRA\x00 adapters\x00") == "LoRA adapters"


def test_bytes_that_are_not_a_pdf_fail() -> None:
    doc = parse_pdf(b"<html>not a pdf</html>")
    assert doc.status == "failed" and doc.canonical_text == ""


def test_chunks_resolve_exactly_to_canonical_offsets() -> None:
    doc = parse_pdf(make_paper_pdf(sections=LONG_SECTIONS))
    chunks = chunk_document(doc)
    assert chunks
    for c in chunks:
        assert c.text == doc.canonical_text[c.start:c.end]
        assert "\f" not in c.text


def test_chunks_are_section_aware_sized_and_overlapping() -> None:
    doc = parse_pdf(make_paper_pdf(sections=LONG_SECTIONS))
    chunks = chunk_document(doc, max_tokens=450, overlap_tokens=50)
    assert {c.section for c in chunks} >= {"Abstract", "1 Introduction", "2 Method", "3 Results"}
    assert all(count_tokens(c.text) <= 450 for c in chunks)
    method = [c for c in chunks if c.section == "2 Method"]
    assert max(count_tokens(c.text) for c in method) >= 300
    same_page = [(a, b) for a, b in zip(method, method[1:], strict=False) if a.page == b.page]
    assert same_page and all(b.start < a.end for a, b in same_page)


def test_chunks_exclude_references_title_and_boilerplate() -> None:
    doc = parse_pdf(make_paper_pdf())
    # Canonical text keeps the PDF's line breaks; compare with whitespace collapsed.
    text = " ".join(" ".join(c.text for c in chunk_document(doc)).split())
    assert "Fixture Workshop on Retrieval 2021" not in text
    assert "[1] Fixture Author" not in text
    assert "Fixture Author One" not in text
    assert "We leave compression before reading to future work." in text


def test_chunking_is_deterministic() -> None:
    data = make_paper_pdf(sections=LONG_SECTIONS)
    first = [(c.start, c.end) for c in chunk_document(parse_pdf(data))]
    second = [(c.start, c.end) for c in chunk_document(parse_pdf(data))]
    assert first == second and CHUNKER_VERSION
