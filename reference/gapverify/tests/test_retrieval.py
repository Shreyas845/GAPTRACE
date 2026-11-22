from gapverify.evidence import EvidenceStore
from gapverify.retrieval import HybridRetriever, candidate_passages, retrieve_for_claim
from gapverify.s2client import S2Client

CLAIM = "No prior work has studied summarization for low-resource languages."


class FakeResp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b = status, body or {}
    def json(self): return self._b
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self):
        self.calls = []
    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(url)
        if url.endswith("/paper/SRC"):
            return FakeResp(200, {"paperId": "SRC", "publicationDate": "2019-05-01"})
        if url.endswith("/citations"):
            return FakeResp(200, {"data": [
                {"contexts": ["We study summarization for low-resource languages, addressing the gap of Smith et al."],
                 "intents": ["background"], "isInfluential": True,
                 "citingPaper": {"paperId": "C1", "title": "Low-resource summarization", "publicationDate": "2021-03-02",
                                 "abstract": "We build summarization systems for low-resource languages. Results improve a lot."}},
                {"contexts": [], "citingPaper": {"paperId": "OLD", "title": "Earlier", "publicationDate": "2018-01-01", "abstract": "x"}},
                {"contexts": [], "citingPaper": {"paperId": "C2", "title": "Unrelated", "publicationDate": "2022-01-01",
                                                 "abstract": "We train image classifiers on cats. Accuracy is high on test data."}}]})
        return FakeResp(404)


def test_s2_filters_after_date_and_caches():
    store = EvidenceStore(":memory:"); sess = FakeSession()
    cl = S2Client(store, session=sess, min_interval=0)
    res = cl.citing_after("SRC")
    assert {r["citing_id"] for r in res} == {"C1", "C2"}   # OLD (2018) removed
    n = len(sess.calls)
    cl.citing_after("SRC")
    assert len(sess.calls) == n                           # fully served from cache


def test_retrieval_prefers_relevant_passage_and_persists():
    store = EvidenceStore(":memory:")
    cl = S2Client(store, session=FakeSession(), min_interval=0)
    citing = cl.citing_after("SRC")
    items = retrieve_for_claim("c1", CLAIM, citing, HybridRetriever(k_final=2), store)
    assert items and all("evidence_id" in i for i in items)
    best = max(items, key=lambda i: i["retrieval_score"])
    assert best["citing_paper_id"] == "C1"
    assert len(store.get_evidence("c1")) == len(items)


def test_abstract_only_flag():
    r = HybridRetriever().retrieve(CLAIM, {"abstract": "We build systems for low-resource languages. More text follows here."})
    assert r and r[0]["abstract_only"] is True
    assert candidate_passages({"contexts": ["a citation context here"], "abstract": ""})[0]["source"] == "citation_context"
