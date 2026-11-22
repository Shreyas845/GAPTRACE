"""Phase 2 prototype: closure conditions -> off-the-shelf NLI scoring -> condition-level status -> report.

  python -m gapverify.prototype.phase2 --run runs/<name>/ [--config thresholds.json] [--db data/evidence.sqlite]

Reads runs/<name>/phase1.json (never modifies it) and an optional runs/<name>/review.json listing known false
positives. Writes runs/<name>/phase2.json (+ phase2.<run_id>.json), report.md and report.html, and appends every
condition, NLI score and status to the evidence store. No training: the NLI model is used as downloaded.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

from .. import corpus
from ..evidence import EvidenceStore
from ..verdict import DEFAULT_THRESHOLDS, aggregate_conditions, condition_status
from . import gapcues

DEFAULT_CONFIG = {**DEFAULT_THRESHOLDS,
                  "nli_models": ["cross-encoder/nli-deberta-v3-small", "cross-encoder/nli-MiniLM2-L6-H768"],
                  "nli_max_len": 256}
TEMPLATE = "A later study shows that {}"
UNREVIEWED = "auto-drafted, unreviewed"
LABELS = {"FACT": "quoted from a source", "CONCLUSION": "derived by our rules", "HYPOTHESIS": "unverified guess"}


# ---------- NLI ----------
class HFNLI:
    """Off-the-shelf NLI cross-encoder from Hugging Face (no training). Tries each model name in order."""

    def __init__(self, names: list[str], max_len: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        errors = []
        for name in names:
            try:
                self.tok = AutoTokenizer.from_pretrained(name)
                self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
                self.name = name
                break
            except Exception as e:  # try the next small MNLI model
                errors.append(f"{name}: {type(e).__name__}: {e}")
        else:
            raise RuntimeError("no NLI model could be loaded: " + " | ".join(errors))
        self.revision = getattr(self.model.config, "_commit_hash", None) or self._cached_revision(self.name)
        self.labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.max_len, self.torch = max_len, torch

    @staticmethod
    def _cached_revision(name: str) -> str | None:
        """Commit hash of the downloaded snapshot (provenance), from the local Hugging Face cache."""
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            ref = Path(HF_HUB_CACHE) / f"models--{name.replace('/', '--')}" / "refs" / "main"
            return ref.read_text().strip() if ref.exists() else None
        except Exception:
            return None

    def predict(self, pairs: list[tuple[str, str]], bs: int = 16) -> list[dict]:
        """pairs = [(premise, hypothesis)] -> [{entailment, contradiction, neutral}]."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), bs):
                b = pairs[i:i + bs]
                enc = self.tok([p for p, _ in b], [h for _, h in b], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt")
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).tolist()
                out += [{self.labels[j]: round(float(p), 6) for j, p in enumerate(row)} for row in probs]
        return out


# ---------- closure conditions ----------
_CITE = re.compile(r"\s*\((?:[^()]*?\b(?:19|20)\d{2}[a-z]?)\)|\s*\[[\d,\s–\-]+\]")
_LEAD = re.compile(r"^(?:\(\d+\)\s*|however,?\s+|in summary,?\s+|nowadays,?\s+|in this way,?\s+|moreover,?\s+|"
                   r"furthermore,?\s+|thus,?\s+|as such,?\s+|here,?\s+|in addition,?\s+|also,?\s+)+", re.I)
_SELF = re.compile(r"^(?:this paper makes the following contributions:\s*)?(?:\(\d+\)\s*)?(?:we|it|this (?:paper|work|study))"
                   r"\s+(?:propose|proposes|introduce|introduces|present|presents)\s+", re.I)
_ADJ = r"(?:existing|prior|previous|most|current|conventional|traditional|earlier|state-of-the-art)"
_PRIOR_ADJ = rf"\b{_ADJ}(?:\s+{_ADJ})*\b"
# cosmetic rewrites, applied before comparing: on their own they do not count as "template applied"
COSMETIC = [(re.compile(p, re.I), r) for p, r in [
    (r",?\s*\bto\s+(?:the\s+best\s+of\s+)?our\s+knowledge\b,?", " "),
    (r"\bis\s+something\s+that\s+", ""),
    (r"\s+before(?=\s*[.,;]|\s*$)", ""),
]]
FLIPS: list[tuple[str, str]] = [
    # novelty claims ("this is the first study X-ing Y", "we are the first to X")
    (r"\bthis\s+is\s+the\s+first\s+(study|work|paper|attempt|dataset|method|model|approach)\b", r"there is another \1"),
    (r"\bwe\s+are\s+the\s+first\s+to\b", "another study has managed to"),
    # absence
    (r"\b(has|have|had)\s+(?:not|never)\s+(?:yet\s+)?been\b", r"\1 been"),
    (r"\b(?:is|has)\s+yet\s+to\s+be\b", "has been"),
    (r"\bare\s+yet\s+to\s+be\b", "have been"),
    (r"\bno\s+(?:prior|previous|existing|other|earlier|published)\s+(?:[\w\-]+\s+){0,2}?(?:works?|stud(?:y|ies)|"
     r"research|approach(?:es)?|methods?|systems?|attempts?|papers?|efforts?)\b", "work"),
    (r"\bremains?\s+(?:largely\s+|mostly\s+|still\s+|relatively\s+|so\s+far\s+)?(?:unexplored|underexplored|"
     r"understudied)\b", "has been explored"),
    (r"\bremains?\s+(?:largely\s+|mostly\s+|still\s+|relatively\s+|so\s+far\s+)?(?:unclear|unknown|poorly\s+understood)\b",
     "has been clarified"),
    (r"\bremains?\s+(?:largely\s+|still\s+)?(?:an\s+open\s+(?:question|problem|challenge|issue)|open|unanswered|"
     r"unsolved)\b", "has been resolved"),
    (r"\bit\s+(?:is|remains)\s+(?:still\s+|currently\s+|largely\s+)?(?:unclear|unknown)\b", "it has been established"),
    (r"\b(?:little|limited|less|scant|scarce)\s+(attention|work|research|effort)\s+(has|have)\s+been\b",
     r"substantial \1 \2 been"),
    (r"\b(received|receive|receives|attracted)\s+(?:relatively\s+)?(?:little|limited|less|scant)\s+attention\b",
     r"\1 substantial attention"),
    (r"\b(?:only\s+(?:a\s+)?|very\s+|relatively\s+)?few\s+((?:prior\s+|previous\s+|existing\s+)?)(works|studies|papers|"
     r"attempts|efforts)\b", r"many \1\2"),
    (r"\bthere\s+is\s+(?:still\s+)?(?:a\s+|the\s+)?lack\s+of\b", "there are now"),
    (r"\b(?:a\s+|the\s+)?(?:general\s+)?lack\s+of\b", "the availability of"),
    # existing-method limitation
    (r"\b(?:limitations?|shortcomings?|drawbacks?)\s+of\s+", "solutions to the limitations of "),
    (r"\bfail(?:s|ed)?\s+to\b", "can"),
    (r"\bcan\s*not\b|\bcan't\b", "can"),
    (r"\bignor(?:es|ed)\b|\boverlook(?:s|ed)\b|\bneglect(?:s|ed)\b", "accounts for"),
    (r"\bignore\b|\boverlook\b|\bneglect\b", "account for"),
    (r"\bassum(?:e|es|ed)\b", "does not need to assume"),
    (r"\bstruggl(?:e|es|ed)\s+(?:with|to)\b", "handles"),
    (r"\b(?:are|is|remain|remains)\s+limited\s+to\b", "goes beyond"),
    (r"\b(are|is)\s+unable\s+to\b", r"\1 able to"),
]
_FLIPS = [(re.compile(p, re.I), r) for p, r in FLIPS]


def _clean(s: str) -> str:
    s = _CITE.sub("", s)
    s = _LEAD.sub("", s.strip())
    m = re.match(r"^(?:while|although|though)\s+(.+?),\s+(?:we|it|this)\b", s, re.I)
    if m:                                   # "While X, we believe Y" -> the gap is X
        s = m.group(1)
    return " ".join(s.split()).rstrip(" .;:,")


def _restated(sentence: str) -> str:
    """The gap as the source states it, minus citations, discourse markers and 'we propose' framing."""
    return _SELF.sub("", _clean(sentence))


def positive_statement(gap: dict) -> tuple[str, bool]:
    """(gap restated as a positive statement, whether any non-cosmetic template rule applied)."""
    s = _restated(gap["sentence"])
    for pat, rep in COSMETIC:
        s = pat.sub(rep, s)
    s = " ".join(s.split()).strip(" ,;")
    out = s
    for pat, rep in _FLIPS:
        out = pat.sub(rep, out)
    if gap.get("gap_type") == gapcues.EXISTING:
        out = re.sub(_PRIOR_ADJ, "newer", out, count=1, flags=re.I)
    out = re.sub(r"^(.*?),\s*which\s+((?:has|have)\s+been\s+.*)$", r"\1 \2", out)   # "X, which has been Y"
    out = re.sub(r",\s*which\s+(?:is|are)\s+(?:our|the)\s+[^,]*$", "", out)        # drop ", which is our goal"
    out = " ".join(out.split()).strip(" ,;")
    if out and out[0].isupper() and not (len(out) > 1 and out[1].isupper()):
        out = out[0].lower() + out[1:]
    return out, out.lower() != s.lower()


def draft_condition(gap: dict) -> dict:
    pos, applied = positive_statement(gap)
    return {"condition_id": f"{gap['gap_id']}:c1", "gap_id": gap["gap_id"], "text": TEMPLATE.format(pos) + ".",
            "positive_statement": pos, "restated_gap": _restated(gap["sentence"]), "template": TEMPLATE,
            "template_applied": applied, "review_status": UNREVIEWED, "statement_type": "HYPOTHESIS"}


# ---------- which passages may count as closure evidence (DECISIONS #37-#38) ----------
_CITATION = re.compile(r"\[\s*\d+(?:\s*[,–\-]\s*\d+)*\s*\]|\([^()]{0,100}?\b(?:19|20)\d{2}[a-z]?\s*\)|\bet\s+al\b")
_OTHER_WORK = re.compile(r"^\s*(?:previous|prior|existing|recent|earlier|past|many|several|some|other)\s+"
                         r"(?:[\w\-]+\s+){0,2}?(?:works?|stud(?:y|ies)|research|methods|approaches|papers|researchers|"
                         r"authors)\b", re.I)


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def source_mentions(passage: str, authors: list[str], title: str) -> list[str]:
    """Why a passage describes the source paper: it names the first author's surname (alone or as 'X et al.'),
    the title, or the system name before the title's colon (e.g. 'CLASSIC'). [] if none."""
    why = []
    if authors and authors[0].split():
        sur = authors[0].split()[-1]
        if re.search(rf"\b{re.escape(sur)}\b", passage):
            why.append(f"names the source's first author ({sur})")
    nt = _norm(title or "")
    if len(nt.split()) >= 3 and f" {nt} " in f" {_norm(passage)} ":    # whole words only; 1-2 word titles are
        why.append("names the source's title")                            # too ambiguous (system name rule below)
    short = title.split(":")[0].strip() if title and ":" in title else ""
    if short and " " not in short and len(short) >= 4 and re.search(rf"\b{re.escape(short)}\b", passage):
        why.append(f"names the source's system ({short})")
    return why


def closure_role(e: dict, describes: list[str]) -> tuple[bool, str]:
    """(closure_eligible, explanation). Only the citing paper's own claim counts: an abstract sentence that neither
    describes the source nor cites / describes other work. Citation contexts cite the source by construction."""
    if describes:
        return False, "describes the source paper: " + "; ".join(describes)
    if e["passage_source"] == "citation_context":
        return False, "citation context: a sentence that cites other work (the source)"
    if _CITATION.search(e["passage"]):
        return False, "abstract sentence that cites other work"
    if _OTHER_WORK.search(e["passage"]):
        return False, "abstract sentence that describes other work"
    if e["passage_source"] != "abstract":
        return False, f"not an abstract sentence ({e['passage_source']})"
    return True, "the citing paper's own claim (abstract sentence)"


# ---------- output-only helpers (DECISIONS #43): they read existing fields and never change a status ----------
def blocked_reasons(e: dict) -> list[str]:
    """Short display labels for every rule that keeps a passage out of closure evidence; [] means eligible.
    Mirrors closure_role() (a test asserts: eligible <=> no reasons); closure_role() stays the one that decides."""
    out = []
    if e.get("describes_source"):
        out.append("source-paper description")
    if e["passage_source"] == "citation_context":
        out.append("citation context")
    elif e["passage_source"] == "abstract":
        if _CITATION.search(e["passage"]):
            out.append("abstract sentence citing other work")
        if _OTHER_WORK.search(e["passage"]):
            out.append("abstract sentence describing other work")
    else:
        out.append(f"not an abstract sentence ({e['passage_source']})")
    return out


def entail_summary(items: list[dict], high: float) -> dict:
    """Raw NLI entailment maxima for one condition. 'all' = every scored passage; 'eligible' = closure-eligible
    passages only (None when there are none, which is NOT a score of 0). Values are raw probabilities, before the
    date_suspect penalty that condition_status applies. `high` only picks which blocked passages get listed."""
    scored = [e for e in items if "p_entail" in e]
    eligible = [e for e in scored if e["closure_eligible"]]
    blocked = sorted((e for e in scored if not e["closure_eligible"] and e["p_entail"] >= high),
                     key=lambda e: -e["p_entail"])
    return {"max_entail_all": max((e["p_entail"] for e in scored), default=None),
            "max_entail_eligible": max((e["p_entail"] for e in eligible), default=None),
            "n_eligible": sum(bool(e["closure_eligible"]) for e in items), "n_total": len(items),
            "n_scored": len(scored),
            "blocked_high_scores": [{"evidence_id": e["evidence_id"], "p_entail": e["p_entail"],
                                     "reasons": e["blocked_reasons"]} for e in blocked]}


def entail_text(cv: dict) -> tuple[str, str | None]:
    """(summary sentence, blocked-high-score sentence or None) for reports; tolerates older JSON without the fields."""
    if "max_entail_all" not in cv:
        return "not recorded in the data of this run", None
    if cv["max_entail_all"] is None:
        why = "no passages were retrieved" if not cv["n_total"] else "the condition template did not apply"
        return f"max_entail_all = n/a; max_entail_eligible = n/a ({why})", None
    elig = ("none (no eligible passage; this is not a score of 0)" if cv["max_entail_eligible"] is None
            else f"{cv['max_entail_eligible']:.4f}")
    summary = (f"max_entail_all = {cv['max_entail_all']:.4f}; max_entail_eligible = {elig}; "
               f"eligible/total passages = {cv['n_eligible']}/{cv['n_total']}")
    blocked = "; ".join(f"evidence {b['evidence_id']} ({b['p_entail']:.4f}): {', '.join(b['reasons'])}"
                        for b in cv["blocked_high_scores"]) or None
    return summary, blocked


def _unsolved_cue(passage: str) -> bool:
    m = gapcues.match(passage, "introduction")
    return bool(m and m["gap_type"] in gapcues.PRIOR_WORK_TYPES)


# ---------- run ----------
def source_metadata(paper: dict, arxiv_session=None) -> dict:
    """Source authors from arXiv metadata (never from memory). Records the failure instead of guessing."""
    meta = {"title": paper.get("title", ""), "authors": list(paper.get("authors") or []), "source": None,
            "retrieved_at": None, "error": None}
    if meta["authors"]:
        meta["source"] = "phase1 paper metadata"
        return meta
    aid = paper.get("arxiv_id")
    if not aid:
        meta["error"] = "no arXiv id, so no author list; only the title is used"
        return meta
    try:
        meta["authors"] = corpus.fetch_authors(aid, session=arxiv_session)
        meta["source"], meta["retrieved_at"] = f"arxiv:{aid}", time.time()
        if not meta["authors"]:
            meta["error"] = f"arXiv returned no authors for {aid}"
    except Exception as e:
        meta["error"] = f"author lookup failed: {type(e).__name__}: {e}"
    return meta


def run(run_dir: str | Path, nli=None, db: str | Path = "data/evidence.sqlite", config: dict | None = None,
        store: EvidenceStore | None = None, arxiv_session=None) -> dict:
    run_dir = Path(run_dir)
    p1 = json.loads((run_dir / "phase1.json").read_text(encoding="utf-8"))
    review = {}
    if (run_dir / "review.json").exists():
        review = json.loads((run_dir / "review.json").read_text(encoding="utf-8"))
    excluded = {x["gap_id"]: x["reason"] for x in review.get("known_false_positives", [])}
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    th = {k: cfg[k] for k in DEFAULT_THRESHOLDS}
    store = store or EvidenceStore(db)
    nli = nli or HFNLI(cfg["nli_models"], cfg["nli_max_len"])
    model = {"name": getattr(nli, "name", type(nli).__name__), "revision": getattr(nli, "revision", None),
             "tuned_for_this_task": False}
    run_id = f"{run_dir.name}-p2-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    store.start_run(run_id, "gapverify.prototype.phase2", {"run_dir": str(run_dir), "phase1_run_id": p1["run_id"],
                                                           "config": cfg, "nli_model": model})
    src_date = (p1.get("paper") or {}).get("date") or ""
    ev_by_gap: dict[str, list[dict]] = {}
    for e in p1.get("evidence", []):
        ev_by_gap.setdefault(e["gap_id"], []).append(e)
    prov = {"run_id": run_id, "source": f"phase1:{p1['run_id']}"}
    smeta = source_metadata(p1.get("paper") or {}, arxiv_session)
    store.append_derived("source_metadata", (p1.get("paper") or {}).get("paper_id", ""), smeta, run_id=run_id,
                         source=smeta["source"] or "unavailable", step="phase2.source_metadata")

    gaps_out, excluded_out = [], []
    for g in p1.get("gaps", []):
        if g.get("gap_type") not in gapcues.PRIOR_WORK_TYPES:
            continue
        if g["gap_id"] in excluded:
            excluded_out.append({**g, "excluded_reason": excluded[g["gap_id"]]})
            continue
        cond = draft_condition(g)
        store.append_derived("condition", cond["condition_id"], cond, step="phase2.draft_condition:template_v1",
                             **prov)
        items = [dict(e) for e in ev_by_gap.get(g["gap_id"], [])]
        for e in items:
            e["describes_source"] = source_mentions(e["passage"], smeta["authors"], smeta["title"])
            e["closure_eligible"], e["evidence_role"] = closure_role(e, e["describes_source"])
            e["blocked_reasons"] = blocked_reasons(e)
        if items and cond["template_applied"]:
            pairs = [(e["passage"], cond["positive_statement"]) for e in items] + \
                    [(e["passage"], cond["restated_gap"]) for e in items]
            scores = nli.predict(pairs)
            for e, s_pos, s_gap in zip(items, scores[:len(items)], scores[len(items):]):
                e.update(nli_condition=s_pos, nli_restate=s_gap, p_entail=s_pos["entailment"],
                         p_restate=s_gap["entailment"], restates_unsolved_cue=_unsolved_cue(e["passage"]))
                for kind, s in (("positive", s_pos), ("restate", s_gap)):
                    store.append_derived("nli_score", f"{e['evidence_id']}|{cond['condition_id']}|{kind}",
                                         {"evidence_id": e["evidence_id"], "condition_id": cond["condition_id"],
                                          "hypothesis_kind": kind, "probs": s, "model": model},
                                         source=f"{prov['source']}#evidence:{e['evidence_id']}", run_id=run_id,
                                         step=f"phase2.nli:{model['name']}", commit=False)
            cv = condition_status(items, src_date, th)
        else:
            cv = {"status": "Undetermined", "evidence_ids": [], "n_items": len(items), "n_post_source": 0,
                  "best_entail": None, "best_restate": None, "abstract_only_support": False,
                  "date_suspect_support": False,
                  "reason": "no evidence retrieved" if not items else "condition template did not apply; not scored"}
        cv["condition_id"] = cond["condition_id"]
        cv.update(entail_summary(items, cfg["partial_entail"]))      # output-only fields; the status is already set
        gv = aggregate_conditions([cv])
        store.append_derived("condition_status", cond["condition_id"], cv, step="phase2.condition_status:rules_v1",
                             **prov)
        store.append_derived("gap_status", g["gap_id"], gv, step="phase2.gap_status:aggregate_v1", **prov)
        gaps_out.append({**{k: g[k] for k in ("gap_id", "sentence", "section", "gap_type", "gap_type_guess",
                                              "matched_cue", "source_paper_id")},
                         "condition": cond, "condition_verdict": cv, "gap_status": gv, "evidence": items})
    store.commit()
    own = [{k: g[k] for k in ("gap_id", "sentence", "section", "gap_type", "matched_cue")}
           for g in p1.get("own_limitations_or_future_work", [])]
    result = {"run_id": run_id, "created_at": dt.datetime.now().isoformat(timespec="seconds"),
              "phase1_run_id": p1["run_id"], "paper": p1.get("paper"), "citers": p1.get("citers", {}),
              "extractor": p1.get("extractor"), "config": cfg, "nli_model": model, "source_metadata": smeta,
              "gaps": gaps_out,
              "excluded_false_positives": excluded_out, "own_limitations_or_future_work": own,
              "status_counts": dict(Counter(x["gap_status"]["status"] for x in gaps_out)),
              "review": review or None}
    txt = json.dumps(result, indent=2, ensure_ascii=False)
    (run_dir / "phase2.json").write_text(txt, encoding="utf-8")
    (run_dir / f"phase2.{run_id}.json").write_text(txt, encoding="utf-8")
    md, page = render_markdown(result), render_html(result)
    (run_dir / "report.md").write_text(md, encoding="utf-8")            # latest
    (run_dir / "report.html").write_text(page, encoding="utf-8")
    (run_dir / f"report.{run_id}.md").write_text(md, encoding="utf-8")  # every run kept, never overwritten
    (run_dir / f"report.{run_id}.html").write_text(page, encoding="utf-8")
    return result


# ---------- reports ----------
LIMITATIONS = [
    "Gap extraction is an untrained, rule-based baseline (typed regex cues); no trained gap-claim classifier was used.",
    "Closure conditions are auto-drafted from one template and have not been reviewed by a person.",
    "The NLI model is used off the shelf; it was not trained or tuned for this task or for scientific text.",
    "The papers were chosen because the cues fire on them, so these results say nothing about recall.",
    "No accuracy has been evaluated: no ground truth was used, and no status here has been checked against one.",
    "Evidence is limited to Semantic Scholar citation contexts and abstract sentences, not full text.",
    "Statuses come from fixed thresholds that were set by hand, not tuned on any data.",
    "Resolved / Partially Addressed may only rest on a citing paper's own abstract claim; citation contexts and "
    "passages that name the source's first author, title or system are shown as context only. Detection of such "
    "passages is a name/title match, so it can miss paraphrases and can wrongly flag a different paper by the same "
    "author.",
]


def _ev_line(e: dict) -> tuple[str, str]:
    flags = [e["passage_source"].replace("_", " ")]
    if e.get("abstract_only"):
        flags.append("ABSTRACT-ONLY")
    if e.get("date_suspect"):
        flags.append("DATE SUSPECT (confidence lowered)")
    meta = f"evidence {e['evidence_id']} · citing paper {e['citing_paper_id']} · \"{e['title']}\" · {e['date']} · " \
           + ", ".join(flags)
    if "p_entail" in e:
        nli = (f"NLI vs condition: entail {e['nli_condition']['entailment']:.2f} / contradict "
               f"{e['nli_condition']['contradiction']:.2f} / neutral {e['nli_condition']['neutral']:.2f}; "
               f"restates gap: entail {e['p_restate']:.2f}; unsolved cue in passage: "
               f"{'yes' if e['restates_unsolved_cue'] else 'no'}")
    else:
        nli = "not scored"
    if "evidence_role" in e:
        why = f" [{'; '.join(e['blocked_reasons'])}]" if e.get("blocked_reasons") else ""
        nli = ("Closure-eligible: " if e["closure_eligible"] else f"Context only, not closure evidence{why}: ") \
              + e["evidence_role"] + ". " + nli
    return meta, nli


SCORE_LEGEND = ("max_entail_all = highest NLI entailment probability of the closure condition over every retrieved "
                "passage; max_entail_eligible = the same over closure-eligible passages only (\"none\" when no passage "
                "is eligible, which is not a score of 0). Both are raw probabilities, before the date_suspect penalty "
                "that the status rules apply. \"Blocked high scores\" lists blocked passages with entailment at or "
                "above the lowest status threshold in the config (partial_entail).")


def render_markdown(r: dict) -> str:
    p = r.get("paper") or {}
    L = [f"# Phase 2 report: {p.get('title', '')}", "",
         "Labels: " + "; ".join(f"**[{k}]** {v}" for k, v in LABELS.items()) + ".", "",
         "## Summary", "",
         f"- **[FACT]** Source paper: \"{p.get('title', '')}\", arXiv {p.get('arxiv_id')}, first posted {p.get('date')}"
         f" (arXiv metadata).",
         f"- **[FACT]** Source authors ({(r.get('source_metadata') or {}).get('source') or 'unavailable'}): "
         + (", ".join((r.get("source_metadata") or {}).get("authors") or []) or
            f"not available ({(r.get('source_metadata') or {}).get('error')})") + ".",
         f"- **[CONCLUSION]** {len(r['gaps'])} prior-work gap(s) analysed. Status counts: "
         + (", ".join(f"{k}: {v}" for k, v in sorted(r["status_counts"].items())) or "none") + ".",
         f"- **[CONCLUSION]** Later citing papers kept: {r['citers'].get('kept', 0)} of {r['citers'].get('fetched', 0)}"
         f" fetched from Semantic Scholar.",
         f"- **[CONCLUSION]** Extractor: {(r.get('extractor') or {}).get('name')}. NLI model: {r['nli_model']['name']}"
         f" (revision {r['nli_model']['revision']}), not tuned for this task.",
         f"- **[CONCLUSION]** Score labels: {SCORE_LEGEND}", ""]
    L += ["## Gaps", ""]
    if not r["gaps"]:
        L += ["- **[CONCLUSION]** No prior-work gaps to analyse.", ""]
    for g in r["gaps"]:
        c, cv, gv = g["condition"], g["condition_verdict"], g["gap_status"]
        L += [f"### {g['gap_id']}: {gv['status']}", "",
              f"- **[FACT]** Gap sentence (section `{g['section']}`): > \"{g['sentence']}\"",
              f"- **[HYPOTHESIS]** Type: `{g['gap_type']}` (rule-based cue \"{g['matched_cue']}\"); that this sentence "
              f"is a gap claim is itself unverified.",
              f"- **[HYPOTHESIS]** Closure condition ({c['review_status']}): \"{c['text']}\""
              + ("" if c["template_applied"] else " (template did not apply)"),
              f"- **[CONCLUSION]** Condition status: **{cv['status']}**. {cv['reason']}. Evidence ids: "
              f"{cv['evidence_ids'] or 'none'}."
              + (" Supporting evidence is abstract-only." if cv.get("abstract_only_support") else "")
              + (" Some supporting evidence has a suspect date." if cv.get("date_suspect_support") else "")]
        summary, blocked = entail_text(cv)
        L.append(f"- **[CONCLUSION]** NLI scores: {summary}.")
        if blocked:
            L.append(f"- **[CONCLUSION]** Blocked high scores (entailment >= {r['config']['partial_entail']}) and why: "
                     f"{blocked}.")
        L += [f"- **[CONCLUSION]** Gap status: **{gv['status']}** ({gv['reason']}).", ""]
        if g["evidence"]:
            L.append("Evidence passages:")
            for e in g["evidence"]:
                meta, nli = _ev_line(e)
                L += [f"- **[FACT]** \"{e['passage']}\"", f"  - {meta}", f"  - **[CONCLUSION]** {nli}"]
        else:
            L.append("- **[CONCLUSION]** No evidence passages were retrieved for this gap.")
        L.append("")
    if r["excluded_false_positives"]:
        L += ["## Excluded: known false positives", ""]
        for g in r["excluded_false_positives"]:
            L += [f"- **[FACT]** {g['gap_id']}: \"{g['sentence']}\"",
                  f"  - **[CONCLUSION]** Excluded after manual review: {g['excluded_reason']}"]
        L.append("")
    L += ["## Own limitations and future work (not gaps)", "",
          "These are the paper's statements about its own work. They are not claims about prior work and are not "
          "counted or verified as gaps.", ""]
    for o in r["own_limitations_or_future_work"] or []:
        L.append(f"- **[FACT]** ({o['section']}) \"{o['sentence']}\"")
    if not r["own_limitations_or_future_work"]:
        L.append("- **[CONCLUSION]** None found by the cues.")
    L += ["", "## Limitations", ""] + [f"- **[CONCLUSION]** {x}" for x in LIMITATIONS]
    L += ["", "## Provenance", "",
          f"- Phase 1 run: `{r['phase1_run_id']}`; Phase 2 run: `{r['run_id']}`; created {r['created_at']}.",
          "- Thresholds: " + ", ".join(f"{k}={r['config'][k]}" for k in DEFAULT_THRESHOLDS) + ".",
          "- Every condition, NLI score and status is appended to the SQLite evidence store (table `derived`).", ""]
    return "\n".join(L)


def render_html(r: dict) -> str:
    e_ = html.escape
    p = r.get("paper") or {}

    def lab(k):
        return f'<span class="lab {k.lower()}" title="{e_(LABELS[k])}">{k}</span>'

    def li(k, body):
        return f"<li>{lab(k)} {body}</li>"

    B = [f"<h1>Phase 2 report: {e_(p.get('title', ''))}</h1>",
         "<p class='legend'>" + " ".join(f"{lab(k)} {e_(v)}" for k, v in LABELS.items()) + "</p>",
         "<h2>Summary</h2><ul>",
         li("FACT", f"Source paper: “{e_(p.get('title', ''))}”, arXiv {e_(str(p.get('arxiv_id')))}, first posted "
                    f"{e_(str(p.get('date')))}."),
         li("FACT", "Source authors (" + e_((r.get("source_metadata") or {}).get("source") or "unavailable") + "): "
            + e_(", ".join((r.get("source_metadata") or {}).get("authors") or []) or "not available") + "."),
         li("CONCLUSION", f"{len(r['gaps'])} prior-work gap(s) analysed. Status counts: "
            + e_(", ".join(f"{k}: {v}" for k, v in sorted(r["status_counts"].items())) or "none") + "."),
         li("CONCLUSION", f"Later citing papers kept: {r['citers'].get('kept', 0)} of "
                          f"{r['citers'].get('fetched', 0)} fetched from Semantic Scholar."),
         li("CONCLUSION", f"NLI model: {e_(r['nli_model']['name'])}, not tuned for this task."),
         li("CONCLUSION", "Score labels: " + e_(SCORE_LEGEND)), "</ul>",
         "<h2>Gaps</h2>"]
    for g in r["gaps"]:
        c, cv, gv = g["condition"], g["condition_verdict"], g["gap_status"]
        B += [f"<section class='gap'><h3>{e_(g['gap_id'])} <span class='st'>{e_(gv['status'])}</span></h3><ul>",
              li("FACT", f"Gap sentence ({e_(g['section'])}): <blockquote>{e_(g['sentence'])}</blockquote>"),
              li("HYPOTHESIS", f"Type <code>{e_(g['gap_type'])}</code> (cue “{e_(str(g['matched_cue']))}”)."),
              li("HYPOTHESIS", f"Closure condition ({e_(c['review_status'])}): “{e_(c['text'])}”"),
              li("CONCLUSION", f"Condition status <b>{e_(cv['status'])}</b>: {e_(cv['reason'])}. Evidence ids: "
                               f"{e_(str(cv['evidence_ids'] or 'none'))}."
                 + (" Supporting evidence is abstract-only." if cv.get("abstract_only_support") else ""))]
        summary, blocked = entail_text(cv)
        B.append(li("CONCLUSION", "NLI scores: " + e_(summary) + "."))
        if blocked:
            B.append(li("CONCLUSION", f"Blocked high scores (entailment &ge; {e_(str(r['config']['partial_entail']))}) "
                                      f"and why: " + e_(blocked) + "."))
        B += [li("CONCLUSION", f"Gap status <b>{e_(gv['status'])}</b>."), "</ul>"]
        if g["evidence"]:
            B.append("<ol class='ev'>")
            for e in g["evidence"]:
                meta, nli = _ev_line(e)
                B.append(f"<li>{lab('FACT')} “{e_(e['passage'])}”<div class='meta'>{e_(meta)}</div>"
                         f"<div class='meta'>{lab('CONCLUSION')} {e_(nli)}</div></li>")
            B.append("</ol>")
        B.append("</section>")
    if r["excluded_false_positives"]:
        B.append("<h2>Excluded: known false positives</h2><ul>")
        for g in r["excluded_false_positives"]:
            B.append(li("FACT", f"{e_(g['gap_id'])}: “{e_(g['sentence'])}”") +
                     li("CONCLUSION", "Excluded after manual review: " + e_(g["excluded_reason"])))
        B.append("</ul>")
    B.append("<h2>Own limitations and future work (not gaps)</h2><ul>")
    B += [li("FACT", f"({e_(o['section'])}) “{e_(o['sentence'])}”") for o in r["own_limitations_or_future_work"]] \
        or [li("CONCLUSION", "None found by the cues.")]
    B.append("</ul><h2>Limitations</h2><ul>" + "".join(li("CONCLUSION", e_(x)) for x in LIMITATIONS) + "</ul>")
    B.append(f"<p class='meta'>Phase 1 run {e_(r['phase1_run_id'])} · Phase 2 run {e_(r['run_id'])}</p>")
    css = ("body{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 16px;color:#1d1d1f;"
           "background:#fff}blockquote{margin:.3rem 0;padding:.3rem .8rem;border-left:3px solid #999;background:#f6f6f6}"
           ".lab{font:600 11px/1 monospace;padding:2px 5px;border-radius:3px;color:#fff}.fact{background:#2e7d32}"
           ".conclusion{background:#1565c0}.hypothesis{background:#b26a00}.meta{color:#555;font-size:13px}"
           ".st{font-size:14px;padding:2px 8px;border:1px solid #888;border-radius:10px}.gap{border-top:1px solid #ddd}"
           "@media (prefers-color-scheme: dark){body{background:#161618;color:#e8e8ea}blockquote{background:#222}"
           ".meta{color:#aaa}}")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>Phase 2 report</title><style>{css}</style></head>"
            f"<body>{''.join(B)}</body></html>")


def render_cli(r: dict) -> str:
    """Console summary of a Phase 2 result: one block per gap with both score maxima and the blocked reasons."""
    L = [f"run {r['run_id']} (NLI {r['nli_model']['name']})",
         f"gaps: {len(r['gaps'])}  status counts: {r['status_counts']}  excluded: {len(r['excluded_false_positives'])}"
         f"  own items: {len(r['own_limitations_or_future_work'])}",
         "scores are raw NLI entailment probabilities for the condition; max_entail_eligible=none means no passage "
         "was eligible (not a score of 0)"]
    for g in r["gaps"]:
        cv = g["condition_verdict"]
        L += [f"  {g['gap_id']}  {g['gap_status']['status']}", f"      condition: {g['condition']['text']}"]
        if cv.get("max_entail_all") is None:
            L.append(f"      max_entail_all=n/a  max_entail_eligible=n/a  eligible/total={cv['n_eligible']}/{cv['n_total']}"
                     f"  ({'no passages retrieved' if not cv['n_total'] else 'condition not scored'})")
            continue
        elig = "none" if cv["max_entail_eligible"] is None else f"{cv['max_entail_eligible']:.4f}"
        L.append(f"      max_entail_all={cv['max_entail_all']:.4f}  max_entail_eligible={elig}  "
                 f"eligible/total={cv['n_eligible']}/{cv['n_total']}")
        for b in cv["blocked_high_scores"]:
            L.append(f"      blocked: evidence {b['evidence_id']} entail={b['p_entail']:.4f} -> {'; '.join(b['reasons'])}")
    return "\n".join(L)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description="GapTrace Phase 2 prototype (no training)")
    ap.add_argument("--run", required=True, help="Phase 1 run dir, e.g. runs/<name>/")
    ap.add_argument("--db", default="data/evidence.sqlite")
    ap.add_argument("--config", default=None, help="JSON file overriding thresholds / NLI model list")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else None
    r = run(a.run, db=a.db, config=cfg)
    print(render_cli(r))
    print(f"-> {Path(a.run) / 'report.md'} (latest) and {Path(a.run) / ('report.' + r['run_id'] + '.md')} (kept)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
