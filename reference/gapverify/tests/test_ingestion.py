import pymupdf

from gapverify.ingestion import classify_heading, ingest_pdf, split_sentences

INTRO = ("Neural summarization has improved rapidly in recent years. However, no prior work has "
         "studied summarization for low-resource languages. Existing approaches fail to handle "
         "long documents, e.g. legal contracts, with consistent quality. ") * 3
REL = ("Smith et al. proposed a pointer network for summarization in 2017. Their model was "
       "evaluated on news data only. ") * 3
CONC = "We presented a new model. Future work will explore larger corpora and more languages. " * 3
REFS = "[1] Smith, J. A study of things. 2017."


def make_pdf(path, two_col=False):
    doc = pymupdf.open()
    page = doc.new_page()
    def put(rect, text, size=10):
        page.insert_textbox(rect, text, fontsize=size)
    if not two_col:
        put(pymupdf.Rect(50, 50, 550, 80), "1 Introduction", 14)
        put(pymupdf.Rect(50, 90, 550, 260), INTRO)
        put(pymupdf.Rect(50, 270, 550, 300), "2 Related Work", 14)
        put(pymupdf.Rect(50, 310, 550, 420), REL)
        put(pymupdf.Rect(50, 430, 550, 460), "3 Conclusion", 14)
        put(pymupdf.Rect(50, 470, 550, 580), CONC)
        put(pymupdf.Rect(50, 590, 550, 620), "References", 14)
        put(pymupdf.Rect(50, 630, 550, 700), REFS)
    else:
        put(pymupdf.Rect(40, 50, 290, 80), "1 Introduction", 14)
        put(pymupdf.Rect(40, 90, 290, 400), INTRO)
        put(pymupdf.Rect(40, 410, 290, 440), "2 Related Work", 14)
        put(pymupdf.Rect(40, 450, 290, 600), REL)
        put(pymupdf.Rect(310, 50, 560, 80), "3 Conclusion", 14)
        put(pymupdf.Rect(310, 90, 560, 300), CONC)
        put(pymupdf.Rect(310, 310, 560, 340), "References", 14)
        put(pymupdf.Rect(310, 350, 560, 450), REFS)
    doc.save(str(path))
    doc.close()


def test_headings():
    assert classify_heading("1 Introduction") == "introduction"
    assert classify_heading("2. Related Work") == "related_work"
    assert classify_heading("Conclusions and Future Work") == "conclusion"
    assert classify_heading("This is a normal sentence about things.") is None


def test_sentence_split_abbreviations():
    s = split_sentences("We use e.g. BERT and et al. proposed it. This works well in practice. "
                        "See Fig. 3 for details of the approach.")
    assert len(s) == 3
    assert s[0].startswith("We use e.g. BERT")


def test_single_column(tmp_path):
    p = tmp_path / "a.pdf"
    make_pdf(p)
    recs = ingest_pdf(p, "a")
    secs = {r["section"] for r in recs}
    assert {"introduction", "related_work", "conclusion"} <= secs
    assert not any("Smith, J. A study" in r["sentence"] for r in recs)  # references dropped
    gap = [r for r in recs if "no prior work" in r["sentence"]]
    assert gap and gap[0]["section"] == "introduction"


def test_two_column_reading_order(tmp_path):
    p = tmp_path / "b.pdf"
    make_pdf(p, two_col=True)
    recs = ingest_pdf(p, "b")
    secs = [r["section"] for r in recs]
    # left column (intro, related) must come before right column (conclusion)
    assert secs.index("introduction") < secs.index("related_work") < secs.index("conclusion")
    assert any("Future work will explore" in r["sentence"] for r in recs if r["section"] == "conclusion")
