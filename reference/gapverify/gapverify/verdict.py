"""Relation -> status mapping and aggregation across citing papers.

The gap-claim is an ABSENCE claim, so polarity is inverted relative to ClaimFlow's default framing:
  REFUTE (later paper contradicts the absence = did X)  -> Closed
  SUPPORT (later paper reaffirms the gap)               -> Still Open
  EXTEND / QUALIFY                                      -> Partially Addressed
  BACKGROUND (no direct engagement)                     -> not evidence (counts toward Uncertain)
Uncertain is a real branch: it is assigned when no item reaches the confidence threshold `tau`, or no item
engages with the claim. It is not a default bucket.
"""
from __future__ import annotations

from .evaluation import closeness_score

RELATION_TO_STATUS = {"REFUTE": "Closed", "SUPPORT": "Still Open", "EXTEND": "Partially Addressed",
                      "QUALIFY": "Partially Addressed", "BACKGROUND": "Uncertain"}


def aggregate(items: list[dict], tau: float = 0.6, closed_min_votes: int = 1) -> dict:
    """items: [{evidence_id, relation, conf, ...}] for ONE gap-claim. Returns {status, evidence_ids, reason}.

    Priority: Closed > Partially Addressed > Still Open (one confident engaging paper that did the thing is
    enough to say the gap is not open any more). `closed_min_votes` can be raised to be stricter.
    """
    confident = [i for i in items if i.get("relation") and i.get("conf", 0) >= tau]
    engaging = [i for i in confident if RELATION_TO_STATUS[i["relation"]] != "Uncertain"]
    if not items:
        return {"status": "Uncertain", "evidence_ids": [], "reason": "no citing papers / evidence found"}
    if not engaging:
        return {"status": "Uncertain", "evidence_ids": [], "reason": f"no confident engaging evidence (tau={tau})",
                "n_items": len(items)}
    buckets: dict[str, list[dict]] = {}
    for i in engaging:
        buckets.setdefault(RELATION_TO_STATUS[i["relation"]], []).append(i)
    if len(buckets.get("Closed", [])) >= closed_min_votes:
        status = "Closed"
    elif buckets.get("Partially Addressed"):
        status = "Partially Addressed"
    elif buckets.get("Still Open"):
        status = "Still Open"
    else:  # Closed had fewer than closed_min_votes and nothing else
        status = "Partially Addressed"
        buckets[status] = buckets.pop("Closed")
    ids = [i["evidence_id"] for i in sorted(buckets[status], key=lambda x: -x["conf"]) if i.get("evidence_id") not in (None, "")]
    if not ids:  # HARD RULE: no verdict without a cited evidence id
        return {"status": "Uncertain", "evidence_ids": [], "reason": "verdict rejected: no evidence id attached",
                "n_items": len(items)}
    return {"status": status, "evidence_ids": ids, "reason": "ok", "n_items": len(items)}


def tune_tau(dev_claims: list[dict], grid=None, min_coverage: float = 0.5) -> float:
    """Choose tau on DEV only: best closeness among confident predictions, subject to coverage >= min_coverage.
    dev_claims: [{items: [...], true_status}]."""
    grid = grid or [round(0.4 + 0.05 * i, 2) for i in range(12)]
    best_t, best_s = grid[0], -1.0
    for t in grid:
        preds = [aggregate(c["items"], t)["status"] for c in dev_claims]
        conf = [(c["true_status"], p) for c, p in zip(dev_claims, preds) if p != "Uncertain"]
        if len(conf) / max(1, len(dev_claims)) < min_coverage or not conf:
            continue
        s = closeness_score([a for a, _ in conf], [b for _, b in conf])["closeness"]
        if s > best_s:
            best_t, best_s = t, s
    return best_t


# ---------- GapTrace condition-level verification (correction 3; used by prototype/phase2.py) ----------
# Statuses: Open / Partially Addressed / Resolved / Undetermined. Relation or NLI labels are evidence features;
# the status comes from the explicit rules below. No evidence => Undetermined, never Open.
STATUSES = ("Open", "Partially Addressed", "Resolved", "Undetermined")
DEFAULT_THRESHOLDS = {"resolved_entail": 0.80, "partial_entail": 0.50, "open_restate": 0.80,
                      "date_suspect_penalty": 0.80, "min_items": 1}


def enforce_evidence(v: dict) -> dict:
    """HARD RULE (same as aggregate()): a non-Undetermined status without an evidence id becomes Undetermined."""
    ids = [i for i in v.get("evidence_ids", []) if i not in (None, "")]
    if v["status"] != "Undetermined" and not ids:
        return {**v, "status": "Undetermined", "evidence_ids": [], "reason": "verdict rejected: no evidence id attached"}
    return {**v, "evidence_ids": ids}


def condition_status(items: list[dict], source_date: str, th: dict | None = None) -> dict:
    """Status of ONE closure condition from scored evidence.

    items: [{evidence_id, date, date_suspect, abstract_only, p_entail (passage => condition), p_restate (passage =>
    gap still stated), restates_unsolved_cue (passage itself carries an absence/limitation cue)}].
    Confidence = probability x date_suspect_penalty when the citer's date is suspect. Only passages dated strictly
    after the source count. Resolved >= resolved_entail; Partially Addressed >= partial_entail; Open only if a passage
    restates the gap (p_restate >= open_restate) AND carries an unsolved cue; conflicting Resolved + Open evidence or
    anything weaker => Undetermined.
    Resolved / Partially Addressed may only rest on items with `closure_eligible` (the citing paper's own claim, not a
    sentence that cites or describes other work, incl. the source; default True when absent). Any post-source item
    can support Open.
    """
    th = {**DEFAULT_THRESHOLDS, **(th or {})}
    post = [i for i in items if i.get("date") and i["date"] > source_date]
    base = {"n_items": len(items), "n_post_source": len(post)}
    if len(post) < th["min_items"]:
        return {**base, "status": "Undetermined", "evidence_ids": [], "best_entail": None, "best_restate": None,
                "reason": "no evidence dated after the source" if items else "no evidence retrieved"}

    def conf(i, key):
        return i[key] * (th["date_suspect_penalty"] if i.get("date_suspect") else 1.0)

    for i in post:
        i["conf_entail"], i["conf_restate"] = conf(i, "p_entail"), conf(i, "p_restate")
    closure = [i for i in post if i.get("closure_eligible", True)]
    best_e = max((i["conf_entail"] for i in closure), default=0.0)
    best_r = max(i["conf_restate"] for i in post)
    res = [i for i in closure if i["conf_entail"] >= th["resolved_entail"]]
    part = [i for i in closure if i["conf_entail"] >= th["partial_entail"]]
    opn = [i for i in post if i["conf_restate"] >= th["open_restate"] and i.get("restates_unsolved_cue")]
    base.update(best_entail=round(best_e, 4), best_restate=round(best_r, 4), n_closure_eligible=len(closure),
                best_entail_ineligible=round(max((i["conf_entail"] for i in post if i not in closure), default=0.0), 4))

    def ids(xs, key):
        return [i["evidence_id"] for i in sorted(xs, key=lambda x: -x[key])]

    if res and opn:
        v = {"status": "Undetermined", "evidence_ids": ids(res, "conf_entail") + ids(opn, "conf_restate"),
             "reason": "conflicting evidence: entailment of the condition and a restatement of the gap"}
    elif res:
        v = {"status": "Resolved", "evidence_ids": ids(res, "conf_entail"),
             "reason": f"confident entailment of the condition (>= {th['resolved_entail']})"}
    elif part:
        v = {"status": "Partially Addressed", "evidence_ids": ids(part, "conf_entail"),
             "reason": f"weaker entailment of the condition ({th['partial_entail']}-{th['resolved_entail']})"}
    elif opn:
        v = {"status": "Open", "evidence_ids": ids(opn, "conf_restate"),
             "reason": "a later passage restates the gap as unsolved"}
    elif not closure:
        v = {"status": "Undetermined", "evidence_ids": [],
             "reason": "no closure-eligible evidence: every passage cites or describes other work (or the source)"}
    else:
        v = {"status": "Undetermined", "evidence_ids": [],
             "reason": f"thin evidence: best closure-eligible entailment {best_e:.2f} < {th['partial_entail']}, "
                       f"no restatement"}
    out = enforce_evidence({**base, **v})
    used = [i for i in post if i["evidence_id"] in out["evidence_ids"]]
    out["abstract_only_support"] = bool(used) and all(i.get("abstract_only") for i in used)
    out["date_suspect_support"] = any(i.get("date_suspect") for i in used)
    return out


def aggregate_conditions(verdicts: list[dict]) -> dict:
    """Gap status from its condition statuses: all Resolved => Resolved; any Resolved/Partially Addressed =>
    Partially Addressed; all Open => Open; otherwise Undetermined."""
    st = [v["status"] for v in verdicts]
    if not verdicts or all(s == "Undetermined" for s in st):
        status, use = "Undetermined", []
    elif all(s == "Resolved" for s in st):
        status, use = "Resolved", verdicts
    elif any(s in ("Resolved", "Partially Addressed") for s in st):
        status, use = "Partially Addressed", [v for v in verdicts if v["status"] in ("Resolved", "Partially Addressed")]
    elif all(s == "Open" for s in st):
        status, use = "Open", verdicts
    else:
        status, use = "Undetermined", []
    ids = [i for v in use for i in v["evidence_ids"]]
    return enforce_evidence({"status": status, "evidence_ids": ids, "reason": f"from condition statuses {st}"})
