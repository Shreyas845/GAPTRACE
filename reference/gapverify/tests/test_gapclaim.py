import csv
import random

from gapverify.gapclaim import GapClaimClassifier, baseline, best_threshold, evaluate, prf, train
from tests.tinybert import make_tiny_bert

POS = ["no prior work has studied {} in depth", "existing methods fail to handle {} documents",
       "{} remains an open problem in this field"]
NEG = ["we train the model on {} data for ten epochs", "the results on {} are shown in table two",
       "our model uses {} layers and a hidden size of 768"]
WORDS = ["legal", "medical", "news", "code", "speech", "image", "graph", "table"]


def write(path, n, seed):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        y = i % 2
        tmpl = rnd.choice(POS if y else NEG)
        rows.append({"paper_id": f"p{i}", "sentence": tmpl.format(rnd.choice(WORDS)) + " .", "section": "introduction", "label": y})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


def test_prf_and_threshold():
    m = prf([1, 1, 0, 0], [1, 0, 0, 0])
    assert m["precision"] == 1.0 and m["recall"] == 0.5 and m["confusion_matrix"] == [[2, 0], [1, 1]]
    import numpy as np
    t = best_threshold([1, 1, 0, 0], np.array([0.9, 0.8, 0.2, 0.1]))
    assert 0.05 <= t <= 0.95


def test_baseline_learns(tmp_path):
    write(tmp_path / "tr.csv", 200, 1); write(tmp_path / "dv.csv", 60, 2)
    assert baseline(tmp_path / "tr.csv", tmp_path / "dv.csv")["f1"] > 0.9


def test_train_smoke_and_inference(tmp_path):
    """Smoke test with a tiny random BERT: verifies the whole train/save/load/threshold/predict path runs."""
    base = make_tiny_bert(tmp_path / "base")
    write(tmp_path / "tr.csv", 64, 1); write(tmp_path / "dv.csv", 32, 2); write(tmp_path / "te.csv", 32, 3)
    hist = train(tmp_path / "tr.csv", tmp_path / "dv.csv", base, tmp_path / "out", epochs=3, bs=16, lr=5e-3)
    assert len(hist) == 3
    clf = GapClaimClassifier(tmp_path / "out")
    recs = [{"sentence": "no prior work has studied legal in depth ."}, {"sentence": "we train for ten epochs ."}]
    assert len(clf.score(recs)) == 2
    assert set(evaluate(tmp_path / "out", tmp_path / "te.csv")) >= {"precision", "recall", "f1"}
