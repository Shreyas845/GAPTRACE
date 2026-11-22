from gapverify.evidence import EvidenceStore
from gapverify.ingestion import ingest_pdf
from gapverify.pipeline import process_paper, to_html
from gapverify.retrieval import HybridRetriever
from gapverify.s2client import S2Client
from tests.test_ingestion import make_pdf
from tests.test_retrieval import FakeSession


class StubExtractor:
    """Stands in for the trained SciBERT model: flags regex-style gap sentences."""
    def extract(self, recs):
        return [{**r, "gap_score": 0.9} for r in recs if "no prior work" in r["sentence"].lower()][:1]


class StubRelation:
    """Stands in for the trained relation model: citing text that 'studies' the topic -> REFUTE."""
    def predict(self, rows):
        out = []
        for r in rows:
            rel = "REFUTE" if "we study" in (r["context"] + r["citing_claim"]).lower() else "BACKGROUND"
            out.append({"relation": rel, "conf": 0.9, "probs": {rel: 0.9}})
        return out


def test_end_to_end_with_stubs(tmp_path):
    pdf = tmp_path / "SRC.pdf"
    make_pdf(pdf)
    sentences = ingest_pdf(pdf, "SRC")
    store = EvidenceStore(":memory:")
    res = process_paper("SRC", "SRC", "2019-05-01", sentences, StubExtractor(), S2Client(store, session=FakeSession(), min_interval=0),
                        HybridRetriever(), StubRelation(), store, tau=0.6)
    assert len(res) == 1
    c = res[0]
    assert c["status"] == "Closed" and c["evidence_ids"]                       # verdict carries evidence
    assert all(e["citing_paper_id"] == "C1" for e in c["evidence"])            # the relevant citing paper, not the unrelated one
    assert "Closed" in to_html(res, "t")
    assert store.get_evidence(c["claim_id"])[0]["relation"] is not None        # relation persisted in the evidence store


def test_paper_with_no_citations_is_uncertain(tmp_path):
    class NoCites(FakeSession):
        def get(self, url, **kw):
            if url.endswith("/citations"):
                from tests.test_retrieval import FakeResp
                return FakeResp(200, {"data": []})
            return super().get(url, **kw)
    pdf = tmp_path / "SRC.pdf"; make_pdf(pdf)
    store = EvidenceStore(":memory:")
    res = process_paper("SRC", "SRC", "2019-05-01", ingest_pdf(pdf, "SRC"), StubExtractor(),
                        S2Client(store, session=NoCites(), min_interval=0), HybridRetriever(), StubRelation(), store)
    assert res[0]["status"] == "Uncertain"
