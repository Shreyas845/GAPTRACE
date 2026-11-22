"""Labeling tools: bootstrap labels, stratified sampling, human review CLI, paper-level splits, kappa.

Workflow:
  1. python -m gapverify.labeling bootstrap data/processed/sentences.jsonl data/labeled/candidates.csv
  2. python -m gapverify.labeling sample data/labeled/candidates.csv data/labeled/review.csv --n 900
  3. python -m gapverify.labeling review data/labeled/review.csv --annotator alice
  4. python -m gapverify.labeling split data/labeled/review.csv data/labeled
  5. python -m gapverify.labeling kappa review_alice.csv review_bob.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

GAP_PATTERNS = [
    r"\bno (prior|previous|existing|other)\b.{0,40}\b(work|study|studies|research|approach(es)?|method|system)s?\b",
    r"\b(has|have|had) (not|never|yet to) been\b.{0,30}\b(explored|studied|addressed|investigated|examined|considered|solved)",
    r"\b(remains?|is|are|still)\b.{0,15}\b(unexplored|understudied|unclear|unknown|unsolved|an open (problem|question|challenge))\b",
    r"\bto (the best of )?our knowledge\b.{0,60}\b(no|not|none|first)\b",
    r"\b(fail|fails|failed|unable|struggle|struggles) to\b.{0,40}\b(handle|address|capture|model|generali[sz]e|scale)",
    r"\b(little|limited|scarce)\b.{0,20}\b(attention|work|research|effort|study|studies)\b.{0,30}\b(has been|been|exists?|devoted)",
    r"\b(few|no)\b (studies|works|papers|approaches|attempts)\b",
    r"\black(s|ing)? (of )?(a |an )?(systematic|comprehensive|principled|robust|effective)",
    r"\b(neglect(s|ed)?|overlook(s|ed)?|ignore[sd]?)\b",
    r"\bremains? (largely |mostly |still )?(challenging|difficult|an open)\b",
]
_GAP_RE = [re.compile(p, re.I) for p in GAP_PATTERNS]
# Guess per pattern (same order as GAP_PATTERNS): "explicit" = states an absence of work/knowledge outright;
# "implicit" = states a limitation or difficulty that implies a gap. A heuristic, not a label (DECISIONS #18).
GAP_TYPE_GUESS = ["explicit", "explicit", "explicit", "explicit", "implicit",
                  "explicit", "explicit", "implicit", "implicit", "implicit"]
HIGH_DENSITY_SECTIONS = {"introduction", "related_work", "conclusion", "abstract"}


def heuristic_label(sentence: str) -> tuple[int, str]:
    """Cheap regex bootstrap. Recall-oriented: humans correct it. Returns (label, matched pattern)."""
    for pat in _GAP_RE:
        if pat.search(sentence):
            return 1, pat.pattern[:40]
    return 0, ""


def heuristic_match(sentence: str) -> dict | None:
    """First matching cue: {pattern_index, cue (matched text), gap_type_guess}, or None."""
    for i, pat in enumerate(_GAP_RE):
        m = pat.search(sentence)
        if m:
            return {"pattern_index": i, "cue": m.group(0), "gap_type_guess": GAP_TYPE_GUESS[i]}
    return None


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_csv(rows: list[dict], path, fields: list[str] | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bootstrap(records: list[dict], guideline: str = "", use_llm: bool = False, max_llm: int | None = None):
    """Add a proposed label to each record (LLM if enabled and available, else regex)."""
    from .llm import llm_available, llm_gap_label

    use_llm = use_llm and llm_available()
    out = []
    n_llm = 0
    for r in records:
        r = dict(r)
        label, note = heuristic_label(r["sentence"])
        r.update(proposed_label=label, proposed_by="regex", gap_type="explicit" if label else "none")
        if use_llm and (r["section"] in HIGH_DENSITY_SECTIONS or label) and (max_llm is None or n_llm < max_llm):
            try:
                res = llm_gap_label(r["sentence"], guideline)
                r.update(proposed_label=res["label"], proposed_by="llm", gap_type=res["type"])
                n_llm += 1
            except Exception:
                pass
        r["human_label"] = ""
        out.append(r)
    return out


def stratified_sample(rows: list[dict], n: int, seed: int = 13, neg_ratio: float = 1.0) -> list[dict]:
    """All proposed positives (up to n/2) + negatives oversampling high-density sections.

    Purpose: avoid a review set that is 99% easy negatives, which makes classifiers predict 'no' always.
    """
    rng = random.Random(seed)
    pos = [r for r in rows if int(r["proposed_label"]) == 1]
    neg = [r for r in rows if int(r["proposed_label"]) == 0]
    rng.shuffle(pos)
    pos = pos[: int(n / (1 + neg_ratio)) if neg_ratio else n]
    n_neg = n - len(pos)
    hard = [r for r in neg if r["section"] in HIGH_DENSITY_SECTIONS]
    easy = [r for r in neg if r["section"] not in HIGH_DENSITY_SECTIONS]
    rng.shuffle(hard)
    rng.shuffle(easy)
    take_hard = hard[: int(n_neg * 0.75)]
    take_easy = easy[: n_neg - len(take_hard)]
    out = pos + take_hard + take_easy
    rng.shuffle(out)
    return out


def split_by_paper(rows: list[dict], ratios=(0.7, 0.15, 0.15), seed: int = 13) -> dict[str, list[dict]]:
    """Deterministic paper-level split (no sentence from one paper appears in two splits)."""
    papers = sorted({r["paper_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(papers)
    n = len(papers)
    n_train = max(1, round(ratios[0] * n))
    n_dev = max(1, round(ratios[1] * n)) if n > 2 else 0
    assign = {}
    for i, p in enumerate(papers):
        assign[p] = "train" if i < n_train else ("dev" if i < n_train + n_dev else "test")
    if n >= 3 and not any(v == "test" for v in assign.values()):
        assign[papers[-1]] = "test"
    out = {"train": [], "dev": [], "test": []}
    for r in rows:
        out[assign[r["paper_id"]]].append(r)
    return out


def cohen_kappa(a: list, b: list) -> float:
    assert len(a) == len(b) and a, "label lists must be equal length and non-empty"
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(a) | set(b))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def review(csv_path: str, annotator: str):
    """Terminal review: y = gap-claim, n = not, s = skip, q = save & quit. Saves after every answer."""
    rows = read_csv(csv_path)
    key = f"label_{annotator}"
    for r in rows:
        r.setdefault(key, "")
    todo = [r for r in rows if not r[key]]
    print(f"{len(todo)} sentences left. y=gap-claim n=not s=skip q=quit")
    for i, r in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] ({r['section']}) proposed={r['proposed_label']}")
        print(r["sentence"])
        while True:
            a = input("> ").strip().lower()
            if a in {"y", "n", "s", "q"}:
                break
        if a == "q":
            break
        if a != "s":
            r[key] = "1" if a == "y" else "0"
            write_csv(rows, csv_path, fields=list(rows[0].keys()))
    write_csv(rows, csv_path, fields=list(rows[0].keys()))


def finalize(rows: list[dict], annotator: str) -> list[dict]:
    key = f"label_{annotator}"
    return [{**r, "label": int(r[key])} for r in rows if r.get(key, "") != ""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bootstrap"); b.add_argument("sentences"); b.add_argument("out")
    b.add_argument("--guideline", default="docs/guideline.md"); b.add_argument("--llm", action="store_true")
    b.add_argument("--max-llm", type=int, default=None)
    s = sub.add_parser("sample"); s.add_argument("candidates"); s.add_argument("out"); s.add_argument("--n", type=int, default=900)
    r = sub.add_parser("review"); r.add_argument("csv"); r.add_argument("--annotator", required=True)
    sp = sub.add_parser("split"); sp.add_argument("labeled_csv"); sp.add_argument("out_dir"); sp.add_argument("--annotator", required=True)
    k = sub.add_parser("kappa"); k.add_argument("csv"); k.add_argument("a1"); k.add_argument("a2")
    a = ap.parse_args(argv)

    if a.cmd == "bootstrap":
        g = Path(a.guideline).read_text() if Path(a.guideline).exists() else ""
        rows = bootstrap(read_jsonl(a.sentences), g, a.llm, a.max_llm)
        write_csv(rows, a.out)
        print(f"{len(rows)} sentences, {sum(int(x['proposed_label']) for x in rows)} proposed positives -> {a.out}")
    elif a.cmd == "sample":
        rows = stratified_sample(read_csv(a.candidates), a.n)
        write_csv(rows, a.out)
        print(f"sampled {len(rows)} for review -> {a.out}")
    elif a.cmd == "review":
        review(a.csv, a.annotator)
    elif a.cmd == "split":
        rows = finalize(read_csv(a.labeled_csv), a.annotator)
        sp_ = split_by_paper(rows)
        for name, part in sp_.items():
            write_csv(part, Path(a.out_dir) / f"{name}.csv", fields=list(rows[0].keys()))
            print(name, len(part), "pos:", sum(x["label"] for x in part))
    elif a.cmd == "kappa":
        rows = read_csv(a.csv)
        both = [r for r in rows if r.get(f"label_{a.a1}") and r.get(f"label_{a.a2}")]
        print(f"n={len(both)} kappa={cohen_kappa([r[f'label_{a.a1}'] for r in both], [r[f'label_{a.a2}'] for r in both]):.3f}")


if __name__ == "__main__":
    main()
