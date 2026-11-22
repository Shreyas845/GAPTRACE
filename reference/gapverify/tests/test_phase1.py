"""Phase 1 prototype tests. All network access is mocked; a guard fails any real HTTP call."""
import json
import sqlite3

import pytest
import requests

from gapverify.evidence import EvidenceStore
from gapverify.prototype import phase1
from gapverify.retrieval import PooledIndex
from gapverify.s2client import S2Client
from tests.test_ingestion import make_pdf
from tests.test_retrieval import FakeResp

TODAY = "2026-11-02"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("real network call attempted in a test")
    monkeypatch.setattr(requests.Session, "request", boom)
    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr("time.sleep", lambda s: None)   # retries / politeness sleeps


def cit(pid, date=None, year=None, contexts=(), influential=False, abstract="x"):
    p = {"paperId": pid, "title": f"title {pid}", "abstract": abstract}
    if date:
        p["publicationDate"] = date
    if year:
        p["year"] = year
    return {"contexts": list(contexts), "intents": [], "isInfluential": influential, "citingPaper": p}


class S2Fake:
    """Semantic Scholar stand-in. `pages` = list of citation pages; `fail` = status code returned for everything."""
    def __init__(self, pages=None, paper=None, fail=None):
        self.pages = pages if pages is not None else [[]]
        self.paper = paper or {"paperId": "S2SRC", "publicationDate": "2020-06-01", "citationCount": 42,
                               "title": "Source"}
        self.fail = fail
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if self.fail:
            return FakeResp(self.fail)
        if url.endswith("/citations"):
            i = int(params["offset"]) // int(params["limit"]) if self.pages else 0
            body = {"data": self.pages[i] if i < len(self.pages) else []}
            if i + 1 < len(self.pages):
                body["next"] = int(params["offset"]) + int(params["limit"])
            return FakeResp(200, body)
        if "/paper/" in url:
            return FakeResp(200, self.paper)
        return FakeResp(404)


CITERS = [
    cit("CTX", "2021-03-02", contexts=["Following Smith (2020), we study summarization for low-resource "
                                       "languages and report large gains."],
        abstract="We build summarization systems for low-resource languages. Results improve a lot."),
    cit("ABS", "2022-01-01", abstract="Long documents remain hard; existing approaches fail to handle long "
                                      "documents such as legal contracts. We propose a chunked model."),
    cit("CAT", "2022-05-05", abstract="We train image classifiers on cats. Accuracy is high on test data."),
    cit("OLD", "2019-01-01", contexts=["an old context about summarization for low-resource languages"]),
    cit("FUT", "2031-01-01", abstract="A paper from the future about something else entirely here."),
    cit("Y20", year=2020, abstract="Year only, same year as the source."),
    cit("Y21", year=2021, abstract="Year only, later year than the source."),
    {"contexts": [], "citingPaper": {"paperId": None, "title": "no id"}},
]


# ---------- s2client fixes ----------
def test_citers_filtered_flagged_and_sorted_contexts_first():
    cl = S2Client(EvidenceStore(":memory:"), session=S2Fake([CITERS]), min_interval=0)
    res = cl.citing_after("SRC", "2020-06-01", today=TODAY)
    ids = [r["citing_id"] for r in res]
    assert ids[0] == "CTX"                                     # contexts first
    assert set(ids) == {"CTX", "ABS", "CAT", "FUT", "Y21"}     # OLD (before), Y20 (ambiguous), no-id dropped
    by = {r["citing_id"]: r for r in res}
    assert by["FUT"]["date"] == TODAY and by["FUT"]["date_suspect"]      # future date capped + flagged
    assert by["Y21"]["date_suspect"] and not by["CTX"]["date_suspect"]   # year-only flagged
    assert all(r["retrieved_at"] for r in res)
    st = cl.last_stats
    assert st["fetched"] == 8 and st["kept"] == 5 and st["excluded_not_after"] == 1
    assert st["excluded_ambiguous_year"] == 1 and st["excluded_no_id"] == 1 and st["date_suspect"] == 2


def test_citations_paged_1000_at_a_time_and_cached():
    pages = [[cit(f"A{i}", "2021-01-01") for i in range(1000)], [cit("LAST", "2021-01-01")]]
    sess = S2Fake(pages)
    cl = S2Client(EvidenceStore(":memory:"), session=sess, min_interval=0)
    assert len(cl.get_citations("SRC", max_items=5000)) == 1001
    assert [c[1]["limit"] for c in sess.calls] == [1000, 1000]
    n = len(sess.calls)
    cl.get_citations("SRC", max_items=5000)
    assert len(sess.calls) == n                                 # second call served from the cache


def test_retries_on_429_and_dropped_connection():
    class Flaky(S2Fake):
        def get(self, url, **kw):
            self.calls.append(url)
            if len(self.calls) == 1:
                raise requests.ConnectionError("reset")
            if len(self.calls) == 2:
                return FakeResp(429)
            return FakeResp(200, {"paperId": "S2SRC"})
    sess = Flaky()
    assert S2Client(EvidenceStore(":memory:"), session=sess, min_interval=0).get_paper("SRC")["paperId"] == "S2SRC"
    assert len(sess.calls) == 3


# ---------- pieces ----------
def test_arxiv_id_parsing():
    assert phase1.arxiv_id_of("2012.15832v2") == "2012.15832"
    assert phase1.arxiv_id_of("arXiv:1810.04805") == "1810.04805"
    assert phase1.arxiv_id_of("cs/0101001") == "cs/0101001"
    assert phase1.arxiv_id_of("paper.pdf") is None


def test_rule_based_extraction_fields_and_type_guess():
    recs = [{"sentence": "However, no prior work has studied summarization for low-resource languages.",
             "section": "introduction", "position": 0, "sentence_id": "P:0"},
            {"sentence": "Existing approaches fail to handle long documents with consistent quality.",
             "section": "introduction", "position": 1, "sentence_id": "P:1"},
            {"sentence": "We report results on three datasets in this section.", "section": "experiments",
             "position": 2, "sentence_id": "P:2"}]
    gaps = phase1.extract_gaps(recs, "P")
    assert [g["gap_id"] for g in gaps] == ["P:gap:0", "P:gap:1"]
    assert [g["gap_type_guess"] for g in gaps] == ["explicit", "implicit"]
    assert all(g["extractor"] == "rule-based baseline" and g["source_paper_id"] == "P" and g["section"] for g in gaps)


def test_no_checkpoint_means_rule_based(tmp_path):
    assert phase1.find_gap_checkpoint() is None or (phase1.find_gap_checkpoint() / "meta.json").exists()
    with pytest.raises(FileNotFoundError):
        phase1.find_gap_checkpoint(str(tmp_path))


def test_pooled_index_floor_and_context_tier():
    citers = [{"citing_id": "A", "contexts": [], "abstract": "Summarization for low-resource languages is studied "
                                                             "here in depth. It works well."},
              {"citing_id": "B", "contexts": ["Smith studied summarization for low-resource settings."],
               "abstract": ""},
              {"citing_id": "C", "contexts": [], "abstract": "We train image classifiers on cats. Accuracy is high."}]
    res = PooledIndex(citers).query("No prior work has studied summarization for low-resource languages.", k=5)
    assert res[0]["source"] == "citation_context" and res[0]["citing"]["citing_id"] == "B"   # contexts first
    assert {r["citing"]["citing_id"] for r in res} == {"A", "B"}                            # cats: below floor
    assert all(r["shared_terms"] >= 2 for r in res)
    assert PooledIndex([]).query("anything at all") == []


# ---------- end to end ----------
def _run(tmp_path, s2fake, name="r1", db=None, date=None):
    pdf = tmp_path / "2006.00001.pdf"
    if not pdf.exists():
        make_pdf(pdf)
    db = db or tmp_path / "ev.sqlite"
    store = EvidenceStore(db)
    s2 = S2Client(store, session=s2fake, min_interval=0, max_retries=2)
    res = phase1.run(str(pdf), tmp_path / "runs" / name, date=date, store=store, s2=s2, today=TODAY)
    return res, db


def test_end_to_end_local_pdf(tmp_path):
    res, db = _run(tmp_path, S2Fake([CITERS]))
    assert not res["failures"]
    assert res["paper"]["s2_id"] == "ARXIV:2006.00001" and res["paper"]["date"] == "2020-06-01"
    assert res["extractor"]["name"] == "rule-based baseline"
    gaps = res["gaps"]
    assert gaps and all(g["status"] == "Undetermined" for g in gaps)          # Phase 1 never says Open
    assert {"explicit", "implicit"} <= {g["gap_type_guess"] for g in gaps}
    c = res["counts"]
    assert c["citers_fetched"] == 8 and c["citers_kept_after_source"] == 5
    assert 0 < c["gaps_with_candidate_evidence"] <= c["gaps"]
    ev_ids = {e["evidence_id"] for e in res["evidence"]}
    own = res["own_limitations_or_future_work"]
    assert ev_ids == {i for g in gaps + own for i in g["evidence_ids"]}
    low = next(g for g in gaps if "low-resource" in g["sentence"])
    assert not low["abstract_only_evidence"]                                  # CTX citation context found
    assert res["evidence"][0]["passage_source"] == "citation_context"
    long_ = next(g for g in gaps if "long documents" in g["sentence"])
    assert long_["n_evidence"] and long_["abstract_only_evidence"]            # only ABS abstract matches
    assert all("cats" not in e["passage"] for e in res["evidence"])
    on_disk = json.loads((tmp_path / "runs" / "r1" / "phase1.json").read_text(encoding="utf-8"))
    assert on_disk["counts"] == c
    # provenance in SQLite
    con = sqlite3.connect(db)
    rows = con.execute("SELECT run_id, source, retrieved_at, step, version FROM evidence").fetchall()
    assert len(rows) == len(ev_ids) and all(r[0] == res["run_id"] and r[1] and r[2] and r[3] and r[4] == 1
                                            for r in rows)
    assert con.execute("SELECT COUNT(*) FROM gaps").fetchone()[0] == len(gaps) + len(own)
    assert con.execute("SELECT COUNT(*) FROM papers WHERE role='citer'").fetchone()[0] == 5
    assert con.execute("SELECT step FROM papers WHERE role='source'").fetchone()[0] == "phase1.ingest"


def test_rerun_appends_versions_never_overwrites(tmp_path):
    res1, db = _run(tmp_path, S2Fake([CITERS]))
    sess2 = S2Fake([CITERS])
    res2, _ = _run(tmp_path, sess2, db=db)
    assert sess2.calls == []                                                  # everything from the cache
    con = sqlite3.connect(db)
    n_gaps = len(res1["gaps"]) + len(res1["own_limitations_or_future_work"])
    assert con.execute("SELECT COUNT(*) FROM gaps").fetchone()[0] == 2 * n_gaps
    assert {v for (v,) in con.execute("SELECT DISTINCT version FROM gaps")} == {1, 2}
    assert con.execute("SELECT COUNT(*) FROM evidence").fetchone()[0] == len(res1["evidence"]) + len(res2["evidence"])
    assert not set(e["evidence_id"] for e in res1["evidence"]) & set(e["evidence_id"] for e in res2["evidence"])
    files = sorted(p.name for p in (tmp_path / "runs" / "r1").glob("phase1.*.json"))
    assert len(files) == 2                                                    # both runs kept on disk


def test_no_citers_means_undetermined_without_evidence(tmp_path):
    res, _ = _run(tmp_path, S2Fake([[]]))
    assert res["gaps"] and all(g["status"] == "Undetermined" and g["n_evidence"] == 0 and
                               g["status_reason"] == "no candidate evidence retrieved" for g in res["gaps"])
    assert res["counts"]["gaps_with_candidate_evidence"] == 0


def test_api_failure_is_reported_not_hidden(tmp_path):
    res, _ = _run(tmp_path, S2Fake(fail=503), date="2020-06-01")
    assert res["failures"] and res["failures"][0]["step"] == "fetch_citers"
    assert res["gaps"] and all(g["status"] == "Undetermined" for g in res["gaps"])
    assert res["counts"]["citers_fetched"] == 0


ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2006.00002v1</id><published>2020-06-01T00:00:00Z</published>
<title>A  Test Paper</title><arxiv:primary_category term="cs.CL"/></entry></feed>"""


def test_arxiv_id_input_downloads_then_runs(tmp_path):
    src_pdf = tmp_path / "made.pdf"
    make_pdf(src_pdf)

    class Arxiv:
        def __init__(self): self.urls = []
        def get(self, url, params=None, timeout=None):
            self.urls.append(url)
            r = FakeResp(200)
            r.text, r.content = ATOM_FEED, src_pdf.read_bytes()
            return r
    ax = Arxiv()
    store = EvidenceStore(tmp_path / "ev.sqlite")
    s2 = S2Client(store, session=S2Fake([CITERS]), min_interval=0)
    res = phase1.run("2006.00002", tmp_path / "runs" / "ax", raw_dir=tmp_path / "raw", store=store, s2=s2,
                     arxiv_session=ax, today=TODAY)
    assert not res["failures"]
    assert res["paper"]["date"] == "2020-06-01" and res["paper"]["date_source"] == "arxiv_v1_published"
    assert res["paper"]["primary_category"] == "cs.CL" and (tmp_path / "raw" / "2006.00002.pdf").exists()
    assert any(u.endswith("/pdf/2006.00002") for u in ax.urls)
