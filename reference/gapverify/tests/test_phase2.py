"""Phase 2 tests: condition drafting, condition-level status rules, aggregation, reports. NLI is mocked; no network."""
import hashlib
import json
import sqlite3

import pytest

from gapverify.evidence import EvidenceStore
from gapverify.prototype import phase1, phase2
from gapverify.s2client import S2Client
from gapverify.verdict import aggregate_conditions, condition_status, enforce_evidence
from tests.test_ingestion import make_pdf
from tests.test_phase1 import CITERS, TODAY, S2Fake, no_network  # noqa: F401  (autouse network guard)

SRC = "2020-06-01"


def it(eid, p_entail=0.0, p_restate=0.0, date="2021-01-01", cue=False, suspect=False, abstract=False):
    return {"evidence_id": eid, "date": date, "date_suspect": suspect, "abstract_only": abstract,
            "p_entail": p_entail, "p_restate": p_restate, "restates_unsolved_cue": cue}


# ---------- conditions ----------
@pytest.mark.parametrize("sentence,gtype,expect", [
    ("However, no prior work has studied summarization for low-resource languages.", "absence",
     "work has studied summarization for low-resource languages"),
    ("Cross-lingual transfer for sign languages has not been explored.", "absence",
     "cross-lingual transfer for sign languages has been explored"),
    ("Dialect robustness has received little attention.", "absence", "dialect robustness has received substantial attention"),
    ("Existing methods fail to handle long documents (Smith et al., 2020).", "existing_method_limitation",
     "newer methods can handle long documents"),
    ("To the best of our knowledge, this is the first study exploiting label smoothing.", "absence",
     "there is another study exploiting label smoothing"),
])
def test_condition_template(sentence, gtype, expect):
    c = phase2.draft_condition({"gap_id": "P:gap:1", "sentence": sentence, "gap_type": gtype})
    assert c["positive_statement"] == expect
    assert c["text"] == f"A later study shows that {expect}."
    assert c["review_status"] == "auto-drafted, unreviewed" and c["statement_type"] == "HYPOTHESIS"
    assert c["template_applied"]


def test_condition_template_that_does_not_apply_is_flagged():
    c = phase2.draft_condition({"gap_id": "g", "gap_type": "absence",
                                "sentence": "To our knowledge, the only other work on this is [35]."})
    assert not c["template_applied"]


# ---------- condition status ----------
def test_resolved_partial_and_thresholds():
    assert condition_status([it(1, 0.9)], SRC)["status"] == "Resolved"
    assert condition_status([it(1, 0.6)], SRC)["status"] == "Partially Addressed"
    v = condition_status([it(1, 0.3)], SRC)
    assert v["status"] == "Undetermined" and "thin evidence" in v["reason"]
    assert condition_status([it(1, 0.6)], SRC, {"partial_entail": 0.7})["status"] == "Undetermined"   # config


def test_no_evidence_is_undetermined_never_open():
    v = condition_status([], SRC)
    assert v["status"] == "Undetermined" and v["evidence_ids"] == []


def test_open_needs_restatement_and_unsolved_cue():
    assert condition_status([it(1, p_restate=0.95, cue=True)], SRC)["status"] == "Open"
    assert condition_status([it(1, p_restate=0.95, cue=False)], SRC)["status"] == "Undetermined"


def test_only_post_source_evidence_counts():
    v = condition_status([it(1, 0.99, date="2019-01-01")], SRC)
    assert v["status"] == "Undetermined" and v["reason"] == "no evidence dated after the source"


def test_date_suspect_lowers_confidence():
    assert condition_status([it(1, 0.9, suspect=True)], SRC)["status"] == "Partially Addressed"   # 0.9 * 0.8
    v = condition_status([it(1, 0.9, suspect=True), it(2, 0.85)], SRC)
    assert v["status"] == "Resolved" and v["evidence_ids"] == [2] and not v["date_suspect_support"]


def test_conflicting_evidence_is_undetermined():
    v = condition_status([it(1, 0.9), it(2, p_restate=0.9, cue=True)], SRC)
    assert v["status"] == "Undetermined" and "conflicting" in v["reason"] and set(v["evidence_ids"]) == {1, 2}


def test_abstract_only_support_flagged():
    assert condition_status([it(1, 0.9, abstract=True)], SRC)["abstract_only_support"]
    assert not condition_status([it(1, 0.9, abstract=False)], SRC)["abstract_only_support"]


def test_no_verdict_without_evidence_id():
    v = condition_status([it(None, 0.99)], SRC)
    assert v["status"] == "Undetermined" and "no evidence id" in v["reason"]
    assert enforce_evidence({"status": "Resolved", "evidence_ids": []})["status"] == "Undetermined"


def test_gap_aggregation():
    R = {"status": "Resolved", "evidence_ids": [1]}
    P = {"status": "Partially Addressed", "evidence_ids": [2]}
    O = {"status": "Open", "evidence_ids": [3]}
    U = {"status": "Undetermined", "evidence_ids": []}
    assert aggregate_conditions([R, R])["status"] == "Resolved"
    assert aggregate_conditions([R, U])["status"] == "Partially Addressed"
    assert aggregate_conditions([P, O])["evidence_ids"] == [2]
    assert aggregate_conditions([O, O])["status"] == "Open"
    assert aggregate_conditions([O, U])["status"] == "Undetermined"
    assert aggregate_conditions([])["status"] == "Undetermined"


# ---------- end to end ----------
class StubNLI:
    """Entails the positive condition for any passage about low-resource summarization; never restates."""
    name, revision = "stub-nli", "test"

    def __init__(self):
        self.pairs = []

    def predict(self, pairs):
        self.pairs += pairs
        out = []
        for prem, hyp in pairs:
            hit = "summarization" in prem.lower() and "low-resource" in prem.lower() and "no prior work" not in hyp.lower()
            out.append({"entailment": 0.95 if hit else 0.05, "contradiction": 0.02, "neutral": 0.03 if hit else 0.93})
        return out


class ArxivAuthors:
    """arXiv API stand-in returning an author list for the source paper."""
    def get(self, url, params=None, timeout=None):
        from tests.test_retrieval import FakeResp
        r = FakeResp(200)
        r.text = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2006.00001v1</id>'
                  '<author><name>Jane Smith</name></author><author><name>Raj Rao</name></author></entry></feed>')
        return r


def _phase1_run(tmp_path):
    pdf = tmp_path / "2006.00001.pdf"
    make_pdf(pdf)
    store = EvidenceStore(tmp_path / "ev.sqlite")
    s2 = S2Client(store, session=S2Fake([CITERS]), min_interval=0)
    res = phase1.run(str(pdf), tmp_path / "runs" / "p", store=store, s2=s2, today=TODAY)
    return res, store


def test_phase2_end_to_end(tmp_path):
    p1, store = _phase1_run(tmp_path)
    run_dir = tmp_path / "runs" / "p"
    long_gap = next(g["gap_id"] for g in p1["gaps"] if "long documents" in g["sentence"])
    (run_dir / "review.json").write_text(json.dumps(
        {"known_false_positives": [{"gap_id": long_gap, "reason": "test exclusion"}]}), encoding="utf-8")
    before = hashlib.sha256((run_dir / "phase1.json").read_bytes()).hexdigest()
    nli = StubNLI()
    r = phase2.run(run_dir, nli=nli, store=store, arxiv_session=ArxivAuthors())

    assert r["source_metadata"]["authors"] == ["Jane Smith", "Raj Rao"]
    assert r["source_metadata"]["source"] == "arxiv:2006.00001"
    assert hashlib.sha256((run_dir / "phase1.json").read_bytes()).hexdigest() == before   # phase1 untouched
    assert [g["gap_id"] for g in r["excluded_false_positives"]] == [long_gap]
    assert r["gaps"] and all(g["gap_type"] in ("absence", "existing_method_limitation") for g in r["gaps"])
    assert long_gap not in {g["gap_id"] for g in r["gaps"]}
    low = [g for g in r["gaps"] if "low-resource" in g["sentence"]]
    assert low and all(g["gap_status"]["status"] == "Resolved" and g["gap_status"]["evidence_ids"] for g in low)
    for g in low:   # resolved by the citing paper's own abstract claim, not by the context that names Smith
        by_id = {e["evidence_id"]: e for e in g["evidence"]}
        assert all(by_id[i]["passage_source"] == "abstract" and by_id[i]["closure_eligible"]
                   for i in g["gap_status"]["evidence_ids"])
        ctx = [e for e in g["evidence"] if "Smith" in e["passage"]]
        assert ctx and all(e["describes_source"] and not e["closure_eligible"] for e in ctx)
    for g in r["gaps"]:
        assert g["gap_status"]["status"] == "Undetermined" or g["gap_status"]["evidence_ids"]
        assert g["condition"]["review_status"] == "auto-drafted, unreviewed"
        for e in g["evidence"]:
            assert set(e["nli_condition"]) == {"entailment", "contradiction", "neutral"}
    assert r["own_limitations_or_future_work"] and r["nli_model"]["name"] == "stub-nli"
    assert sum(r["status_counts"].values()) == len(r["gaps"])

    md = (run_dir / "report.md").read_text(encoding="utf-8")
    for s in ("[FACT]", "[CONCLUSION]", "[HYPOTHESIS]", "## Limitations", "## Own limitations and future work (not gaps)",
              "## Excluded: known false positives", "say nothing about recall", "No accuracy has been evaluated",
              "auto-drafted, unreviewed", "untrained, rule-based"):
        assert s in md, s
    own_section = md.split("## Own limitations and future work (not gaps)")[1].split("## Limitations")[0]
    assert "Future work will explore" in own_section
    assert "Future work will explore" not in md.split("## Gaps")[1].split("## Excluded")[0]
    page = (run_dir / "report.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and "Limitations" in page and "<script" not in page

    con = sqlite3.connect(tmp_path / "ev.sqlite")
    kinds = dict(con.execute("SELECT kind, COUNT(*) FROM derived GROUP BY kind").fetchall())
    assert kinds["condition"] == len(r["gaps"]) and kinds["gap_status"] == len(r["gaps"])
    assert kinds["nli_score"] == 2 * sum(len(g["evidence"]) for g in r["gaps"])
    r2 = phase2.run(run_dir, nli=StubNLI(), store=store, arxiv_session=ArxivAuthors())                       # rerun appends, never overwrites
    assert con.execute("SELECT MAX(version) FROM derived WHERE kind='gap_status'").fetchone()[0] == 2
    assert len(list(run_dir.glob("phase2.*.json"))) == 2 and r2["run_id"] != r["run_id"]


def test_phase2_with_no_evidence_is_all_undetermined(tmp_path):
    pdf = tmp_path / "2006.00001.pdf"
    make_pdf(pdf)
    store = EvidenceStore(tmp_path / "ev.sqlite")
    s2 = S2Client(store, session=S2Fake([[]]), min_interval=0)
    phase1.run(str(pdf), tmp_path / "runs" / "e", store=store, s2=s2, today=TODAY)
    nli = StubNLI()
    r = phase2.run(tmp_path / "runs" / "e", nli=nli, store=store)
    assert r["gaps"] and all(g["gap_status"]["status"] == "Undetermined" for g in r["gaps"])
    assert nli.pairs == []                                                     # nothing to score


# ---------- source-description filter ----------
AUTH, TITLE = ["Loukas Ilias", "Spiros Mouzakitis"], "Calibration of Transformer-based Models for Stress Detection"


def scored(eid, passage, source, p_entail=0.95, p_restate=0.0, cue=False):
    e = {"evidence_id": eid, "passage": passage, "passage_source": source, "date": "2024-01-01",
         "date_suspect": False, "abstract_only": source == "abstract", "p_entail": p_entail, "p_restate": p_restate,
         "restates_unsolved_cue": cue}
    e["describes_source"] = phase2.source_mentions(passage, AUTH, TITLE)
    e["closure_eligible"], e["evidence_role"] = phase2.closure_role(e, e["describes_source"])
    return e


def test_passage_naming_source_author_cannot_resolve():
    for src in ("abstract", "citation_context"):
        e = scored(1, "Ilias et al. compared different calibration techniques for transformer models.", src)
        assert e["describes_source"] and not e["closure_eligible"]
        v = condition_status([e], SRC)
        assert v["status"] == "Undetermined" and v["evidence_ids"] == []
    assert phase2.source_mentions("As shown by Ilias (2023), calibration helps.", AUTH, TITLE)
    assert phase2.source_mentions("We extend calibration of transformer-based models for stress detection.", AUTH,
                                  TITLE)  # title named
    assert phase2.source_mentions("CLASSIC is strong.", ["Zixuan Ke"], "CLASSIC: Continual and Contrastive Learning")
    # whole-word title match only: the title "Source" must not match inside "low-resource"
    assert phase2.source_mentions("Summarization for low-resource languages.", ["A B"], "Source") == []


def test_genuine_later_paper_claim_can_resolve():
    e = scored(2, "We propose a calibrated transformer that reduces overconfidence in depression detection.", "abstract")
    assert e["closure_eligible"] and not e["describes_source"]
    assert condition_status([e], SRC)["status"] == "Resolved"


def test_sentences_citing_other_work_are_context_only():
    for p, src in [("Building on prior calibration studies [12], we report better results.", "abstract"),
                   ("Previous studies have calibrated transformer models for stress detection.", "abstract"),
                   ("We adopt temperature scaling for our classifier.", "citation_context")]:
        e = scored(3, p, src)
        assert not e["closure_eligible"], p
        assert condition_status([e], SRC)["status"] == "Undetermined"


def test_source_describing_passage_still_counts_toward_open():
    e = scored(4, "As Ilias et al. note, calibration remains unexplored for stress detection.", "citation_context",
               p_entail=0.0, p_restate=0.95, cue=True)
    assert not e["closure_eligible"]
    assert condition_status([e], SRC)["status"] == "Open"


def test_author_lookup_failure_is_recorded_not_guessed():
    class Down:
        def get(self, *a, **k):
            raise ConnectionError("offline")
    m = phase2.source_metadata({"arxiv_id": "2006.00001", "title": "T"}, arxiv_session=Down())
    assert m["authors"] == [] and "author lookup failed" in m["error"]


# ---------- score labels, blocked reasons, versioned reports (DECISIONS #43; output only, no status logic) ----------
def ev_item(eid, passage, source, p_entail, authors=AUTH, title=TITLE):
    e = scored(eid, passage, source, p_entail=p_entail)
    e["blocked_reasons"] = phase2.blocked_reasons(e)
    return e


def test_blocked_reasons_agree_with_closure_role():
    cases = [("Ilias et al. compared calibration techniques.", "abstract"),            # source description
             ("Ilias et al. compared calibration techniques.", "citation_context"),     # both reasons
             ("We adopt temperature scaling for our classifier.", "citation_context"),
             ("Building on prior studies [12], we report better results.", "abstract"),
             ("Previous studies calibrated transformer models for stress detection.", "abstract"),
             ("We propose a calibrated transformer for depression detection.", "abstract"),   # eligible
             ("We propose a calibrated transformer for depression detection.", "fulltext")]
    for passage, src in cases:
        e = ev_item(1, passage, src, 0.9)
        assert bool(e["blocked_reasons"]) == (not e["closure_eligible"]), (passage, src, e["blocked_reasons"])
    assert ev_item(1, cases[1][0], "citation_context", 0.9)["blocked_reasons"] == ["source-paper description",
                                                                                   "citation context"]
    # "X et al." in an abstract is also a citation marker, so both reasons apply; a bare surname gives one
    assert ev_item(1, cases[0][0], "abstract", 0.9)["blocked_reasons"] == ["source-paper description",
                                                                          "abstract sentence citing other work"]
    assert ev_item(1, "Ilias compared calibration techniques for transformers.", "abstract",
                   0.9)["blocked_reasons"] == ["source-paper description"]
    assert ev_item(1, cases[2][0], "citation_context", 0.9)["blocked_reasons"] == ["citation context"]
    assert ev_item(1, cases[5][0], "abstract", 0.9)["blocked_reasons"] == []


def test_entail_summary_maxima_counts_and_blocked_list():
    items = [ev_item(1, "Ilias et al. compared calibration techniques.", "citation_context", 0.95),
             ev_item(2, "We propose a calibrated transformer for depression detection.", "abstract", 0.05),
             ev_item(3, "We study calibration of language models in clinical text.", "abstract", 0.30),
             ev_item(4, "We adopt temperature scaling for our classifier.", "citation_context", 0.20)]
    s = phase2.entail_summary(items, 0.5)
    assert s["max_entail_all"] == 0.95 and s["max_entail_eligible"] == 0.30
    assert (s["n_eligible"], s["n_total"], s["n_scored"]) == (2, 4, 4)
    assert s["blocked_high_scores"] == [{"evidence_id": 1, "p_entail": 0.95,
                                         "reasons": ["source-paper description", "citation context"]}]
    only_blocked = phase2.entail_summary(items[:1] + items[3:], 0.5)
    assert only_blocked["max_entail_eligible"] is None and only_blocked["max_entail_all"] == 0.95   # None, not 0.0
    empty = phase2.entail_summary([], 0.5)
    assert empty["max_entail_all"] is None and empty["n_total"] == 0 and empty["blocked_high_scores"] == []
    unscored = [{**items[1]}]
    del unscored[0]["p_entail"]
    assert phase2.entail_summary(unscored, 0.5)["max_entail_all"] is None


def test_entail_text_never_shows_zero_for_no_eligible_passage():
    cv = {"max_entail_all": 0.9564, "max_entail_eligible": None, "n_eligible": 0, "n_total": 5,
          "blocked_high_scores": [{"evidence_id": 77, "p_entail": 0.9564,
                                   "reasons": ["source-paper description", "citation context"]}]}
    summary, blocked = phase2.entail_text(cv)
    assert "max_entail_all = 0.9564" in summary and "max_entail_eligible = none" in summary
    assert "0/5" in summary and "not a score of 0" in summary
    assert blocked == "evidence 77 (0.9564): source-paper description, citation context"
    assert phase2.entail_text({})[0] == "not recorded in the data of this run"          # older JSON still renders
    assert "n/a" in phase2.entail_text({"max_entail_all": None, "max_entail_eligible": None, "n_eligible": 0,
                                        "n_total": 0, "blocked_high_scores": []})[0]


def test_reports_cli_and_versioned_files(tmp_path):
    p1, store = _phase1_run(tmp_path)
    run_dir = tmp_path / "runs" / "p"
    r1 = phase2.run(run_dir, nli=StubNLI(), store=store, arxiv_session=ArxivAuthors())
    md = (run_dir / "report.md").read_text(encoding="utf-8")
    page = (run_dir / "report.html").read_text(encoding="utf-8")
    cli = phase2.render_cli(r1)
    for text in (md, page, cli):
        assert "max_entail_all" in text and "max_entail_eligible" in text
        assert "best_entail" not in text                                   # the single old label is gone
    for text in (md, page):
        assert "eligible/total passages" in text and "source-paper description" in text
        assert "Blocked high scores" in text
    assert "blocked: evidence" in cli and "source-paper description" in cli
    cv = next(g for g in r1["gaps"] if "low-resource" in g["sentence"])["condition_verdict"]
    assert cv["max_entail_all"] == 0.95 and cv["max_entail_eligible"] == 0.95 and (cv["n_eligible"], cv["n_total"]) == (1, 2)
    assert cv["blocked_high_scores"][0]["reasons"] == ["source-paper description", "citation context"]
    # versioned copies: identical to the latest, and a second run does not overwrite the first
    first_md = run_dir / f"report.{r1['run_id']}.md"
    first_html = run_dir / f"report.{r1['run_id']}.html"
    assert first_md.read_text(encoding="utf-8") == md and first_html.read_text(encoding="utf-8") == page
    before = first_md.read_bytes()
    r2 = phase2.run(run_dir, nli=StubNLI(), store=store, arxiv_session=ArxivAuthors())
    assert r2["run_id"] != r1["run_id"] and (run_dir / f"report.{r2['run_id']}.md").exists()
    assert first_md.read_bytes() == before                                  # the earlier report is untouched
    assert len(list(run_dir.glob("report.*-p2-*.md"))) == 2 and len(list(run_dir.glob("report.*-p2-*.html"))) == 2
    assert r2["status_counts"] == r1["status_counts"]                       # statuses unchanged by the output work
