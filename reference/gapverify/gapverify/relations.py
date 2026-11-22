"""Trained component #2 (centerpiece): relation classifier on (gap_claim, citation context, citing claim)
with optional sin/cos temporal encoding of the date gap between source and citing paper.

Build triples:  python -m gapverify.relations build --evidence data/evidence.sqlite --claims data/claims.csv --out data/labeled/rel_candidates.csv
Sample/review:  python -m gapverify.relations sample ...   (targeted: rare classes are ~1% of random citations)
Train (GPU):    python -m gapverify.relations train --train data/labeled/rel_train.csv --dev data/labeled/rel_dev.csv --temporal
Ablation:       run train twice, with and without --temporal, report both.
CSV columns: triple_id, paper_id, gap_claim, context, citing_claim, source_date, citing_date, label
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from datetime import date
from pathlib import Path

import numpy as np

RELATIONS = ["SUPPORT", "EXTEND", "QUALIFY", "REFUTE", "BACKGROUND"]
R2I = {r: i for i, r in enumerate(RELATIONS)}

# Cue words used ONLY to prioritise which candidates humans should review (not as labels).
CUES = {
    "REFUTE": r"\b(we (address|solve|overcome|fill|tackle|resolve)|first to|for the first time|to fill (this|the) gap|"
              r"unlike (previous|prior)|has been (solved|addressed)|recent work (has )?(shown|addressed)|we show that .{0,40}can)\b",
    "SUPPORT": r"\b(still (remains|an open)|remains (an )?(open|unsolved|unexplored|challenging)|"
               r"has (yet|not yet) to|little (progress|work)|as noted by|as pointed out by)\b",
    "QUALIFY": r"\b(only (partially|in)|limited to|however|but only|restricted to|in (some|certain) (cases|settings))\b",
    "EXTEND": r"\b(extend|generali[sz]e|build (on|upon)|following|inspired by|in addition to)\b",
}
_CUE_RE = {k: re.compile(v, re.I) for k, v in CUES.items()}


def cue_priority(text: str) -> tuple[float, str | None]:
    """Priority for human review: rare classes (REFUTE/SUPPORT/QUALIFY) first."""
    weights = {"REFUTE": 3.0, "SUPPORT": 2.0, "QUALIFY": 1.5, "EXTEND": 0.5}
    best, tag = 0.0, None
    for k, rx in _CUE_RE.items():
        if rx.search(text) and weights[k] > best:
            best, tag = weights[k], k
    return best, tag


def months_between(d1: str, d2: str) -> float:
    def p(s):
        parts = s.strip()[:10].split("-")
        y = int(parts[0]); m = int(parts[1]) if len(parts) > 1 else 1
        return y * 12 + m - 1
    try:
        return float(max(0, p(d2) - p(d1)))
    except Exception:  # missing/bad dates -> no temporal signal
        return 0.0


def build_triples(claim_id: str, paper_id: str, gap_claim: str, source_date: str, items: list[dict]) -> list[dict]:
    """One triple per citing paper: context = best citation-context passage, citing_claim = best other passage."""
    by_paper: dict[str, list[dict]] = {}
    for it in items:
        by_paper.setdefault(it["citing_paper_id"], []).append(it)
    rows = []
    for pid, its in by_paper.items():
        its = sorted(its, key=lambda x: -x["retrieval_score"])
        ctx = next((i for i in its if i["passage_source"] == "citation_context"), None)
        other = next((i for i in its if i["passage_source"] != "citation_context"), None)
        context = ctx["passage"] if ctx else ""
        citing_claim = other["passage"] if other else context
        if not context and not citing_claim:
            continue
        rows.append({"triple_id": f"{claim_id}|{pid}", "claim_id": claim_id, "paper_id": paper_id,
                     "citing_paper_id": pid, "gap_claim": gap_claim, "context": context,
                     "citing_claim": citing_claim, "source_date": source_date,
                     "citing_date": its[0].get("date", ""), "evidence_id": its[0].get("evidence_id", ""),
                     "abstract_only": int(all(i.get("abstract_only", False) for i in its))})
    return rows


def targeted_sample(rows: list[dict], n: int, seed: int = 13, random_frac: float = 0.3) -> list[dict]:
    """Mix: cue-bearing candidates (to find rare classes) + a random slice (to keep the distribution honest)."""
    rng = random.Random(seed)
    scored = [(cue_priority(r["context"] + " " + r["citing_claim"])[0], r) for r in rows]
    cue = [r for s, r in scored if s > 0]
    rest = [r for s, r in scored if s == 0]
    rng.shuffle(cue); rng.shuffle(rest)
    cue.sort(key=lambda r: -cue_priority(r["context"] + " " + r["citing_claim"])[0])
    n_rand = int(n * random_frac)
    return (cue[: n - n_rand] + rest[:n_rand])[:n]


# ---------------- model ----------------

def temporal_encoding(months, dim: int):
    """Transformer-style sin/cos encoding of the date gap (in months). months: (B,) tensor -> (B, dim)."""
    import torch

    pos = months.float().unsqueeze(1)
    i = torch.arange(0, dim, 2, dtype=torch.float, device=months.device)
    div = torch.exp(-math.log(10000.0) * i / dim)
    pe = torch.zeros(len(months), dim, device=months.device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : dim // 2]
    return pe


def make_model(encoder_name: str, use_temporal: bool):
    import torch
    from transformers import AutoModel

    class RelationModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(encoder_name)
            h = self.encoder.config.hidden_size
            self.use_temporal = use_temporal
            self.gate = torch.nn.Parameter(torch.tensor(0.1))   # learnable scale; temporal signal can't swamp the pretrained embeddings
            self.drop = torch.nn.Dropout(0.1)
            self.head = torch.nn.Linear(h, len(RELATIONS))

        def forward(self, input_ids, attention_mask, token_type_ids=None, months=None):
            emb = self.encoder.get_input_embeddings()(input_ids)
            if self.use_temporal and months is not None:
                emb = emb + self.gate * temporal_encoding(months, emb.size(-1)).unsqueeze(1)
            kw = {"inputs_embeds": emb, "attention_mask": attention_mask}
            if token_type_ids is not None:
                kw["token_type_ids"] = token_type_ids
            h = self.encoder(**kw).last_hidden_state[:, 0]
            return self.head(self.drop(h))

    return RelationModel()


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def encode(tok, rows, max_len=256):
    a = [r["gap_claim"] for r in rows]
    b = [(r.get("context", "") + " [SEP] " + r.get("citing_claim", "")).strip() for r in rows]
    enc = tok(a, b, truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
    import torch
    enc["months"] = torch.tensor([months_between(r.get("source_date", ""), r.get("citing_date", "")) for r in rows])
    return enc


def macro_f1(y_true, y_pred) -> dict:
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(RELATIONS))), zero_division=0)
    return {"macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(RELATIONS))), zero_division=0)),
            "per_class": {RELATIONS[i]: {"p": float(p[i]), "r": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                          for i in range(len(RELATIONS))}}


def majority_baseline(train_rows, eval_rows) -> dict:
    from collections import Counter

    maj = Counter(r["label"] for r in train_rows).most_common(1)[0][0]
    return macro_f1([R2I[r["label"]] for r in eval_rows], [R2I[maj]] * len(eval_rows))


def _predict(model, tok, rows, device, bs=16, max_len=256):
    import torch

    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            enc = {k: v.to(device) for k, v in encode(tok, rows[i:i + bs], max_len).items()}
            out.append(torch.softmax(model(**enc), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(RELATIONS)))


def train(train_csv, dev_csv, encoder_name, out_dir, temporal=True, epochs=5, lr=2e-5, bs=16, max_len=256, seed=13):
    import torch
    from transformers import AutoTokenizer

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, dv = load_rows(train_csv), load_rows(dev_csv)
    tok = AutoTokenizer.from_pretrained(encoder_name)
    model = make_model(encoder_name, temporal).to(device)
    ytr = [R2I[r["label"]] for r in tr]
    counts = np.bincount(ytr, minlength=len(RELATIONS)).astype(float)
    w = torch.tensor(np.where(counts > 0, len(ytr) / (len(RELATIONS) * np.maximum(counts, 1)), 0.0), dtype=torch.float, device=device)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * max(1, (len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    best, hist = -1.0, []
    for ep in range(epochs):
        model.train(); idx = list(range(len(tr))); random.shuffle(idx)
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            enc = {k: v.to(device) for k, v in encode(tok, [tr[j] for j in b], max_len).items()}
            loss = lossf(model(**enc), torch.tensor([ytr[j] for j in b], device=device))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        probs = _predict(model, tok, dv, device, bs, max_len)
        m = macro_f1([R2I[r["label"]] for r in dv], probs.argmax(1).tolist())
        hist.append({"epoch": ep + 1, "dev_macro_f1": m["macro_f1"]}); print(hist[-1])
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            torch.save(model.state_dict(), out / "model.pt")
            tok.save_pretrained(out)
            (out / "meta.json").write_text(json.dumps({"encoder": encoder_name, "temporal": temporal, "max_len": max_len,
                                                       "dev": m, "majority_baseline_dev": majority_baseline(tr, dv),
                                                       "seed": seed}, indent=2))
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    return hist


class RelationClassifier:
    """Inference wrapper. predict(rows) -> [{relation, conf, probs}]"""

    def __init__(self, model_dir, encoder_name: str | None = None):
        import torch
        from transformers import AutoTokenizer

        meta = json.loads((Path(model_dir) / "meta.json").read_text())
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_len = meta["max_len"]
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = make_model(encoder_name or meta["encoder"], meta["temporal"]).to(self.device)
        self.model.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location=self.device))

    def predict(self, rows: list[dict]) -> list[dict]:
        probs = _predict(self.model, self.tok, rows, self.device, max_len=self.max_len)
        return [{"relation": RELATIONS[int(p.argmax())], "conf": float(p.max()),
                 "probs": {r: float(x) for r, x in zip(RELATIONS, p)}} for p in probs]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", required=True); t.add_argument("--dev", required=True)
    t.add_argument("--encoder", default="allenai/scibert_scivocab_uncased"); t.add_argument("--out", default="runs/relation")
    t.add_argument("--temporal", action="store_true"); t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--lr", type=float, default=2e-5); t.add_argument("--bs", type=int, default=16)
    s = sub.add_parser("sample"); s.add_argument("candidates"); s.add_argument("out"); s.add_argument("--n", type=int, default=500)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.train, a.dev, a.encoder, a.out, a.temporal, a.epochs, a.lr, a.bs)
    else:
        rows = load_rows(a.candidates)
        picked = targeted_sample(rows, a.n)
        for r in picked:
            r["label"] = ""
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(picked[0].keys())); w.writeheader(); w.writerows(picked)
        print(f"{len(picked)} triples to label -> {a.out}  (fill the 'label' column with one of {RELATIONS})")


if __name__ == "__main__":
    main()
