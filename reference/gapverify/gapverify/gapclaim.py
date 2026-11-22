"""Trained component #1: gap-claim classifier (sentence-level, binary).

Train (GPU/Colab):
  python -m gapverify.gapclaim train --train data/labeled/train.csv --dev data/labeled/dev.csv \
      --model allenai/scibert_scivocab_uncased --out runs/gapclaim --epochs 4
Baseline (CPU, instant):
  python -m gapverify.gapclaim baseline --train ... --dev ...
Final test (ONCE, after all tuning is finished):
  python -m gapverify.gapclaim evaluate --model-dir runs/gapclaim --csv data/labeled/test.csv

CSV columns: sentence, section (optional), label (0/1).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np


def load_csv(path, use_section: bool = False):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = [(f"[{r.get('section', '')}] " if use_section else "") + r["sentence"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    return texts, labels


def prf(y_true, y_pred) -> dict:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {"precision": float(p), "recall": float(r), "f1": float(f), "confusion_matrix": cm, "n": len(y_true)}


def baseline(train_csv, dev_csv, use_section=False) -> dict:
    """TF-IDF + logistic regression. A real model must beat this to be worth reporting."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    xt, yt = load_csv(train_csv, use_section)
    xd, yd = load_csv(dev_csv, use_section)
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))
    pipe.fit(xt, yt)
    return prf(yd, pipe.predict(xd).tolist())


def set_seed(seed: int):
    import torch

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode(tok, texts, max_len):
    return tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")


def predict_proba(model, tok, texts, device, max_len=128, bs=32) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = {k: v.to(device) for k, v in _encode(tok, texts[i:i + bs], max_len).items()}
            out.append(torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def best_threshold(y_true, probs, min_recall: float = 0.0) -> float:
    """Pick the threshold with best F1 on DEV (optionally subject to a recall floor)."""
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        m = prf(y_true, (probs >= t).astype(int).tolist())
        if m["recall"] >= min_recall and m["f1"] > best_f:
            best_t, best_f = float(t), m["f1"]
    return best_t


def train(train_csv, dev_csv, model_name, out_dir, epochs=4, lr=2e-5, bs=16, max_len=128, seed=13,
          use_section=False, min_recall=0.0):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xt, yt = load_csv(train_csv, use_section)
    xd, yd = load_csv(dev_csv, use_section)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    pos = max(1, sum(yt)); neg = max(1, len(yt) - sum(yt))
    weights = torch.tensor([len(yt) / (2 * neg), len(yt) / (2 * pos)], dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * max(1, (len(xt) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    best_f1, history = -1.0, []
    for ep in range(epochs):
        model.train()
        idx = list(range(len(xt))); random.shuffle(idx)
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            enc = {k: v.to(device) for k, v in _encode(tok, [xt[j] for j in b], max_len).items()}
            loss = loss_fn(model(**enc).logits, torch.tensor([yt[j] for j in b], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        probs = predict_proba(model, tok, xd, device, max_len)
        m = prf(yd, (probs >= 0.5).astype(int).tolist())
        history.append({"epoch": ep + 1, **{k: m[k] for k in ("precision", "recall", "f1")}})
        print(history[-1])
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            model.save_pretrained(out); tok.save_pretrained(out)
            thr = best_threshold(yd, probs, min_recall)
            (out / "meta.json").write_text(json.dumps({"threshold": thr, "use_section": use_section,
                                                       "max_len": max_len, "dev": m, "base_model": model_name,
                                                       "seed": seed}, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    return history


class GapClaimClassifier:
    """Inference wrapper: score sentences, flag those above the dev-tuned threshold."""

    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        meta = json.loads((Path(model_dir) / "meta.json").read_text())
        self.threshold, self.use_section, self.max_len = meta["threshold"], meta["use_section"], meta["max_len"]

    def score(self, records: list[dict]) -> list[float]:
        texts = [(f"[{r.get('section', '')}] " if self.use_section else "") + r["sentence"] for r in records]
        return predict_proba(self.model, self.tok, texts, self.device, self.max_len).tolist()

    def extract(self, records: list[dict]) -> list[dict]:
        probs = self.score(records)
        return [{**r, "gap_score": p} for r, p in zip(records, probs) if p >= self.threshold]


def evaluate(model_dir, csv_path) -> dict:
    clf = GapClaimClassifier(model_dir)
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    probs = np.array(clf.score(rows))
    return prf([int(r["label"]) for r in rows], (probs >= clf.threshold).astype(int).tolist())


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", required=True); t.add_argument("--dev", required=True)
    t.add_argument("--model", default="allenai/scibert_scivocab_uncased"); t.add_argument("--out", default="runs/gapclaim")
    t.add_argument("--epochs", type=int, default=4); t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--bs", type=int, default=16); t.add_argument("--use-section", action="store_true")
    t.add_argument("--min-recall", type=float, default=0.0)
    b = sub.add_parser("baseline"); b.add_argument("--train", required=True); b.add_argument("--dev", required=True)
    b.add_argument("--use-section", action="store_true")
    e = sub.add_parser("evaluate"); e.add_argument("--model-dir", required=True); e.add_argument("--csv", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.train, a.dev, a.model, a.out, a.epochs, a.lr, a.bs, use_section=a.use_section, min_recall=a.min_recall)
    elif a.cmd == "baseline":
        print(json.dumps(baseline(a.train, a.dev, a.use_section), indent=2))
    else:
        print(json.dumps(evaluate(a.model_dir, a.csv), indent=2))


if __name__ == "__main__":
    main()
