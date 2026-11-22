import csv

import pytest

from gapverify.evaluation import (closeness_score, end_to_end, evidence_relevance_rate, load_ground_truth,
                                  robustness_check, verdict_report, write_evidence_review_sheet)
from gapverify.relations import (RELATIONS, build_triples, cue_priority, majority_baseline, make_model,
                                 months_between, targeted_sample, temporal_encoding, train, RelationClassifier)
from gapverify.verdict import aggregate, tune_tau
from tests.tinybert import make_tiny_bert


# ---------- verdict mapping ----------
def item(rel, conf, eid): return {"relation": rel, "conf": conf, "evidence_id": eid}


def test_polarity_inversion_and_priority():
    assert aggregate([item("REFUTE", 0.9, 1)])["status"] == "Closed"
    assert aggregate([item("SUPPORT", 0.9, 2)])["status"] == "Still Open"
    assert aggregate([item("EXTEND", 0.9, 3)])["status"] == "Partially Addressed"
    assert aggregate([item("QUALIFY", 0.9, 3)])["status"] == "Partially Addressed"
    # one confident REFUTE outweighs several SUPPORTs
    assert aggregate([item("SUPPORT", 0.9, 1), item("SUPPORT", 0.8, 2), item("REFUTE", 0.7, 3)])["status"] == "Closed"
    assert aggregate([item("SUPPORT", 0.9, 1), item("EXTEND", 0.7, 3)])["status"] == "Partially Addressed"


def test_uncertain_is_a_real_branch():
    assert aggregate([item("REFUTE", 0.4, 1)], tau=0.6)["status"] == "Uncertain"      # low confidence
    assert aggregate([item("BACKGROUND", 0.99, 1)])["status"] == "Uncertain"           # no engagement
    assert aggregate([])["status"] == "Uncertain"                                       # nothing found


def test_no_verdict_without_evidence_id():
    r = aggregate([{"relation": "REFUTE", "conf": 0.99, "evidence_id": None}])
    assert r["status"] == "Uncertain" and "no evidence id" in r["reason"]
    for rel in RELATIONS:
        r = aggregate([item(rel, 0.9, 7)])
        assert r["status"] == "Uncertain" or r["evidence_ids"] == [7]


def test_tune_tau_dev_only_picks_threshold_with_coverage():
    dev = [{"items": [item("REFUTE", 0.9, 1)], "true_status": "Closed"},
           {"items": [item("SUPPORT", 0.55, 2)], "true_status": "Partially Addressed"},
           {"items": [item("SUPPORT", 0.95, 3)], "true_status": "Still Open"}]
    t = tune_tau(dev, min_coverage=0.6)
    assert 0.4 <= t <= 0.95


# ---------- metrics ----------
def test_ordinal_score_penalises_far_misses_more():
    near = closeness_score(["Still Open"], ["Partially Addressed"])["closeness"]
    far = closeness_score(["Still Open"], ["Closed"])["closeness"]
    assert near == 0.5 and far == 0.0 and closeness_score(["Closed"], ["Closed"])["closeness"] == 1.0


def test_uncertain_scored_separately():
    rep = verdict_report(["Closed", "Still Open", "Closed"], ["Closed", "Uncertain", "Partially Addressed"])
    assert rep["coverage"] == pytest.approx(2 / 3) and rep["n_uncertain"] == 1
    assert rep["accuracy_on_confident"] == 0.5
    assert rep["accuracy_overall_uncertain_as_wrong"] == pytest.approx(1 / 3)


def test_end_to_end_and_ground_truth(tmp_path):
    p = tmp_path / "gt.csv"
    p.write_text("paper_id,claim_text,true_status,notes\np1,no prior work has studied X in depth,Closed,\n"
                 "p1,existing methods fail to handle long docs,Still Open,\n")
    gt = load_ground_truth(p)
    sysc = [{"paper_id": "p1", "claim_text": "However no prior work has studied X in depth", "status": "Closed", "evidence_ids": [1]},
            {"paper_id": "p1", "claim_text": "unrelated sentence entirely different words here", "status": "Closed"}]
    rep = end_to_end(gt, sysc)
    assert rep["claims_found_by_extractor"] == 1 and rep["verdicts"]["accuracy_on_confident"] == 1.0
    (tmp_path / "bad.csv").write_text("paper_id,claim_text,true_status,notes\np,c,Maybe,\n")
    with pytest.raises(ValueError):
        load_ground_truth(tmp_path / "bad.csv")


def test_evidence_review_sheet_roundtrip(tmp_path):
    claims = [{"paper_id": "p", "claim_text": "c", "status": "Closed",
               "evidence": [{"evidence_id": 1, "title": "t", "url": "u", "passage": "x"}]}]
    f = tmp_path / "rev.csv"
    write_evidence_review_sheet(claims, f)
    rows = list(csv.reader(open(f)))
    rows[1][-1] = "1"
    csv.writer(open(f, "w", newline="")).writerows(rows)
    assert evidence_relevance_rate(f) == {"reviewed": 1, "relevance_rate": 1.0}


def test_robustness_detects_a_gullible_system():
    cases = [{"claim_text": "no prior work does X", "evidence": [{"relation": "SUPPORT"}]}]
    robust = lambda claim, ev: "Still Open"
    gullible = lambda claim, ev: "Closed" if "solved" in claim else "Still Open"
    assert robustness_check(robust, cases)["unchanged_rate"] == 1.0
    assert robustness_check(gullible, cases)["unchanged_rate"] < 1.0


# ---------- relations ----------
def test_months_and_temporal_encoding_shapes():
    import torch
    assert months_between("2019-05-01", "2021-03-02") == 22.0
    assert months_between("2019", "2019") == 0.0 and months_between("", "2020-01-01") == 0.0
    pe = temporal_encoding(torch.tensor([0, 12, 24]), 32)
    assert pe.shape == (3, 32) and not torch.allclose(pe[1], pe[2])


def test_build_triples_and_targeted_sampling():
    items = [{"citing_paper_id": "C1", "passage": "We address the gap, solving it for the first time.", "passage_source": "citation_context",
              "retrieval_score": 0.9, "date": "2021-03-02", "evidence_id": 5, "abstract_only": False},
             {"citing_paper_id": "C1", "passage": "We build systems for low-resource languages.", "passage_source": "abstract",
              "retrieval_score": 0.5, "date": "2021-03-02", "evidence_id": 6, "abstract_only": True}]
    t = build_triples("c1", "P", "no prior work does X", "2019-05-01", items)
    assert len(t) == 1 and t[0]["context"].startswith("We address") and t[0]["citing_claim"].startswith("We build")
    assert cue_priority("we address the gap")[1] == "REFUTE"
    rows = [{"context": f"neutral text {i}", "citing_claim": ""} for i in range(50)] + \
           [{"context": "this remains an open problem", "citing_claim": ""} for _ in range(5)]
    picked = targeted_sample(rows, 20)
    assert sum("open problem" in r["context"] for r in picked) == 5   # cue-bearing candidates always included


def test_relation_model_trains_and_ablation_runs(tmp_path):
    import random
    base = make_tiny_bert(tmp_path / "base")
    rnd = random.Random(0)
    cues = {"REFUTE": "we address and solve it", "SUPPORT": "this still remains open",
            "QUALIFY": "only partially in some cases", "EXTEND": "we extend and build upon it", "BACKGROUND": "see the survey"}
    def rows(n):
        out = []
        for i in range(n):
            lab = RELATIONS[i % 5]
            out.append({"gap_claim": "no prior work does x", "context": cues[lab] + " " + str(rnd.randint(0, 9)),
                        "citing_claim": "text", "source_date": "2019-01-01", "citing_date": f"20{20 + i % 3}-06-01", "label": lab})
        return out
    for name, n in (("tr", 100), ("dv", 40)):
        with open(tmp_path / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows(1)[0].keys()); w.writeheader(); w.writerows(rows(n))
    for temporal in (True, False):   # the ablation: both variants must train and save
        out = tmp_path / f"rel_{temporal}"
        hist = train(tmp_path / "tr.csv", tmp_path / "dv.csv", base, out, temporal=temporal, epochs=2, bs=16, lr=5e-3, max_len=64)
        assert len(hist) == 2 and (out / "model.pt").exists()
        clf = RelationClassifier(out, encoder_name=base)
        pred = clf.predict(rows(3))
        assert len(pred) == 3 and abs(sum(pred[0]["probs"].values()) - 1) < 1e-5
    from gapverify.relations import load_rows
    assert "macro_f1" in majority_baseline(load_rows(tmp_path / "tr.csv"), load_rows(tmp_path / "dv.csv"))


def test_temporal_flag_changes_outputs(tmp_path):
    import torch
    base = make_tiny_bert(tmp_path / "base")
    m = make_model(base, True).eval()
    ids = torch.randint(5, 20, (2, 8)); mask = torch.ones_like(ids)
    with torch.no_grad():
        a = m(ids, mask, months=torch.tensor([0.0, 0.0]))
        b = m(ids, mask, months=torch.tensor([30.0, 30.0]))
    assert not torch.allclose(a, b)    # the date gap actually reaches the classifier
