"""Generate synthetic paper PDFs with PyMuPDF inside tests (no files from the network).

Layout: full-width title, authors and abstract on page 1, then two columns of numbered
sections; a running header and a page number on every page; a References section.
"""

from __future__ import annotations

from collections.abc import Sequence

import pymupdf

PAGE_W, PAGE_H = 595.0, 842.0
TOP, BOTTOM = 70.0, 790.0
LEFT_COL = (50.0, 290.0)
RIGHT_COL = (305.0, 545.0)
FULL = (50.0, 545.0)
BODY = 9.0
HEADING = 11.0
TITLE = 17.0

LOREM = ("Retrieval systems select passages for a reader model and the reader answers the "
         "question from those passages. We measure accuracy, latency and memory for each "
         "configuration and report the averages over three random seeds. ")


def paragraph(topic: str, sentences: int = 4) -> str:
    return f"This paragraph is about {topic}. " + LOREM * max(1, sentences // 2)


class _Writer:
    def __init__(self, doc: pymupdf.Document, header: str, two_column: bool) -> None:
        self.doc = doc
        self.header = header
        self.two_column = two_column
        self.page: pymupdf.Page | None = None
        self.col = 0
        self.y = TOP

    def new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        number = self.doc.page_count
        self.page.insert_textbox(pymupdf.Rect(180, 25, 415, 45), self.header, fontsize=8,
                                 fontname="helv", align=1)
        self.page.insert_textbox(pymupdf.Rect(280, 805, 315, 825), str(number), fontsize=8,
                                 fontname="helv", align=1)
        self.col, self.y = 0, TOP

    def columns(self) -> tuple[float, float]:
        if not self.two_column:
            return FULL
        return LEFT_COL if self.col == 0 else RIGHT_COL

    def place(self, text: str, size: float, font: str = "helv", full: bool = False,
              gap: float = 6.0) -> None:
        if self.page is None:
            self.new_page()
        for _ in range(4):
            assert self.page is not None
            x0, x1 = FULL if full else self.columns()
            rect = pymupdf.Rect(x0, self.y, x1, BOTTOM)
            remaining = self.page.insert_textbox(rect, text, fontsize=size, fontname=font)
            if remaining >= 0:
                self.y = BOTTOM - remaining + gap
                return
            if self.two_column and not full and self.col == 0:
                self.col, self.y = 1, self.top_of_columns
            else:
                self.new_page()
                self.top_of_columns = TOP
        raise ValueError(f"block does not fit on a page: {text[:40]}")

    top_of_columns = TOP


def make_paper_pdf(*, title: str = "A Fixture Study of Passage Compression for Readers",
                   authors: str = "Fixture Author One, Fixture Author Two",
                   abstract: str = "We study how compressing retrieved passages changes reader "
                                   "accuracy and cost. " * 3,
                   sections: Sequence[tuple[str, Sequence[str]]] | None = None,
                   references: Sequence[str] = (
                       "[1] Fixture Author. 2019. A fixture paper about readers. In Proc. FWR.",
                       "[2] Another Author. 2020. A second fixture paper. Fixture Journal 3(1)."),
                   header: str = "Fixture Workshop on Retrieval 2021",
                   two_column: bool = True) -> bytes:
    sections = sections if sections is not None else [
        ("1 Introduction", [paragraph("the motivation for compression"),
                            paragraph("prior readers")]),
        ("2 Method", [paragraph("how passages are compressed", 6)]),
        ("2.1 Compression Details", [paragraph("the token budget")]),
        ("3 Experiments", [paragraph("the benchmark setup", 6), paragraph("the baselines")]),
        ("4 Limitations", ["Our reader processes all retrieved passages at full length, so "
                           "inference cost grows with the number of passages. We leave "
                           "compression before reading to future work."]),
        ("5 Conclusion", [paragraph("what we found")]),
    ]
    doc = pymupdf.open()
    w = _Writer(doc, header, two_column)
    w.new_page()
    w.place(title, TITLE, "hebo", full=True, gap=10)
    w.place(authors, 10, "helv", full=True, gap=12)
    w.place("Abstract", HEADING, "hebo", full=True, gap=4)
    w.place(abstract, BODY, "helv", full=True, gap=14)
    w.top_of_columns = w.y
    for heading, paragraphs in sections:
        w.place(heading, HEADING, "hebo", gap=4)
        for text in paragraphs:
            w.place(text, BODY, "helv")
    w.place("References", HEADING, "hebo", gap=4)
    for ref in references:
        w.place(ref, 8, "helv", gap=3)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def make_bad_pdf() -> bytes:
    """One page with a few words: a parse that must be quarantined."""
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((72, 100), "Scanned page placeholder", fontsize=11)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def make_iclr_style_pdf() -> bytes:
    """ICLR-like page 1: a two-line title in two blocks, an ABSTRACT label in the body font
    (not bold), and section numbers set apart from the heading text on the same line."""
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((50, 75), "FIXTURE: EFFICIENT CONTEXT WINDOWS FOR", fontsize=TITLE,
                     fontname="hebo")
    page.insert_text((50, 112), "LARGE LANGUAGE MODELS", fontsize=TITLE, fontname="hebo")
    page.insert_text((50, 135), "Fixture Author One", fontsize=10)
    page.insert_text((270, 160), "ABSTRACT", fontsize=BODY)
    page.insert_textbox(pymupdf.Rect(90, 170, 505, 260), LOREM * 3, fontsize=BODY)
    y = 280.0
    for number, heading in (("1", "INTRODUCTION"), ("2", "METHOD"), ("3", "RESULTS")):
        page.insert_text((50, y), number, fontsize=HEADING, fontname="hebo")
        page.insert_text((80, y), heading, fontsize=HEADING, fontname="hebo")
        page.insert_textbox(pymupdf.Rect(50, y + 8, 545, y + 150), LOREM * 3, fontsize=BODY)
        y += 170
    data: bytes = doc.tobytes()
    doc.close()
    return data


Placed = tuple[str, float, str, tuple[float, float]]  # text, size, font, (x, y baseline)


def make_layout_pdf(page_one: list[Placed], body_pages: int = 2,
                    body_heading: str = "2 METHOD") -> bytes:
    """Page 1 laid out line by line from `page_one`, then `body_pages` pages of numbered
    body text, so length and section checks pass and only page 1 varies between tests."""
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    for text, size, font, (x, y) in page_one:
        page.insert_text((x, y), text, fontsize=size, fontname=font)
    for n in range(body_pages):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_text((50, 70), body_heading if n == 0 else f"{n + 2} RESULTS",
                         fontsize=HEADING, fontname="hebo")
        page.insert_textbox(pymupdf.Rect(50, 85, 545, 780), LOREM * 14, fontsize=BODY)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def prose_lines(text: str, y: float, x: float = 50.0, width: int = 95,
                size: float = BODY) -> list[Placed]:
    words, lines, line = text.split(), [], ""
    for word in words:
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    return [(ln, size, "helv", (x, y + i * (size + 2.5))) for i, ln in enumerate(lines)]


ABSTRACT_TEXT = ("We study how learned replenishment policies behave in multi-echelon supply "
                 "chains with stochastic lead times and report cost reductions against base "
                 "stock policies on three benchmark networks with real demand traces. ") * 2


def make_dash_abstract_pdf() -> bytes:
    """Bold author lines (often read as headings) followed by 'Abstract--- ...' inline."""
    page_one: list[Placed] = [
        ("A Fixture Survey of Forecasting Methods", TITLE, "hebo", (50, 80)),
        ("K. Fixture, J. Example, and S. Sample Author", 12, "hebo", (50, 110)),
        ("and A. Further Fixture Author", 12, "hebo", (50, 128)),
        *prose_lines("Abstract--- " + ABSTRACT_TEXT, 160),
        ("Keywords--- Supply chain, forecasting", BODY, "helv", (50, 260)),
        ("I. INTRODUCTION", BODY, "helv", (50, 300)),
        *prose_lines(LOREM * 3, 320),
    ]
    return make_layout_pdf(page_one, body_heading="II. METHOD")


def make_elsevier_abstract_pdf() -> bytes:
    """Letter-spaced 'a r t i c l e i n f o' and 'a b s t r a c t' labels."""
    page_one: list[Placed] = [
        ("Fixture Journal of Operations 12 (2022) 1-12", 8, "helv", (50, 50)),
        ("Deep fixture learning for inventory control", TITLE, "hebo", (50, 100)),
        ("Fixture Author a, Second Fixture b", 10, "helv", (50, 125)),
        ("a r t i c l e   i n f o", 8, "helv", (50, 160)),
        ("a b s t r a c t", 8, "helv", (310, 160)),
        ("Article history: Received 16 May 2020", 7, "helv", (50, 180)),
        *prose_lines(ABSTRACT_TEXT, 180, x=310, width=48),
    ]
    return make_layout_pdf(page_one, body_heading="1. Introduction")


def make_ieee_pdf() -> bytes:
    """IEEE style: inline 'Abstract—', a non-bold capitals 'I. INTRODUCTION' heading and a
    large drop cap that must not become a heading."""
    page_one: list[Placed] = [
        ("Deep Fixture Learning for Vehicle Routing", TITLE, "hebo", (50, 80)),
        ("Fixture Author One, Fixture Author Two", 10, "helv", (50, 105)),
        *prose_lines("Abstract—" + ABSTRACT_TEXT, 140),
        ("I. INTRODUCTION", BODY, "helv", (230, 260)),
        ("E", 22, "helv", (50, 300)),
        *prose_lines("LECTRIC vehicles are routed by fixture policies. " + LOREM * 3, 290,
                     x=70, width=85),
    ]
    return make_layout_pdf(page_one, body_heading="II. METHOD")


def make_unlabelled_abstract_pdf() -> bytes:
    """No 'Abstract' label: a prose paragraph after a copyright notice, before Introduction."""
    page_one: list[Placed] = [
        ("Research Article", 12, "helv", (50, 60)),
        ("An Improved Fixture Demand Forecasting Model", TITLE, "hebo", (50, 95)),
        ("Fixture Author One,1 Fixture Author Two2", 10, "helv", (50, 120)),
        ("1Department of Fixture Engineering, Example University", 8, "helv", (50, 138)),
        ("Copyright 2019 Fixture Author et al. This is an open access article distributed "
         "under the Creative Commons Attribution License.", 7, "helv", (50, 160)),
        *prose_lines(ABSTRACT_TEXT, 185),
        ("1. Introduction", HEADING, "hebo", (50, 300)),
        *prose_lines(LOREM * 3, 320),
    ]
    return make_layout_pdf(page_one)


def make_no_abstract_chapter_pdf() -> bytes:
    """A book chapter that starts directly with the introduction: no abstract at all."""
    page_one: list[Placed] = [
        ("Multi-Echelon Fixture Optimization", TITLE, "hebo", (50, 80)),
        ("Fixture Author One and Fixture Author Two", 10, "helv", (50, 105)),
        ("1 Introduction", HEADING, "hebo", (50, 140)),
        *prose_lines(LOREM * 4, 160),
    ]
    return make_layout_pdf(page_one)


def make_two_column_probe() -> bytes:
    """A single page where the right column starts higher than the left column ends."""
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_textbox(pymupdf.Rect(50, 100, 290, 300), "LEFTA " + LOREM, fontsize=BODY)
    page.insert_textbox(pymupdf.Rect(50, 400, 290, 600), "LEFTB " + LOREM, fontsize=BODY)
    page.insert_textbox(pymupdf.Rect(305, 100, 545, 300), "RIGHTA " + LOREM, fontsize=BODY)
    data: bytes = doc.tobytes()
    doc.close()
    return data
