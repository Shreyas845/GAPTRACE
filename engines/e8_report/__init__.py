"""E8 report (Addendum 6 B3, D-172): deterministic and templated; no free generation.

Sections: idea, landscape (E3), gap verdicts with verified quotes (E5), alignment (E6),
feasibility (E7), limits and unverified items. Every line is a template over stored
records; quotes appear verbatim with their offsets. Export (Markdown and PDF) is refused
when any record behind the report is a stub or a mock, any cited quote is unverified, or
the wording linter finds a banned word in generated text (CLAUDE.md 5.2 rule 12).
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contracts import (
    BaseContract,
    ClaimAssessment,
    ClosureCondition,
    ConditionAssessment,
    EvidenceRecord,
    FeasibilityProfile,
    GapObject,
    GapVerdict,
    IdeaProfile,
    PaperRecord,
    Report,
)
from core.provenance import report_id
from engines.common import EngineContext

ENGINE = "e8_report"
VERSION = "1.0.0"
BANNED_WORDS = re.compile(r"\b(novel|novelty|proven|first)\b", re.I)
OPEN_GAP = re.compile(r"\bopen gap", re.I)
CLOSEST_NOTE = "ordered by similarity only; similarity is not evidence of anticipation"


@dataclass(frozen=True)
class ReportResult:
    report: Report
    export_allowed: bool
    message: str


@dataclass
class ReportInputs:
    records: Sequence[BaseContract]
    idea: IdeaProfile
    landscape: Mapping[str, Any]
    papers: Mapping[str, PaperRecord]
    gaps: Sequence[GapObject]
    conditions: Sequence[ClosureCondition]
    verdicts: Sequence[GapVerdict]
    assessments: Sequence[ConditionAssessment]
    evidence: Mapping[str, EvidenceRecord]
    incomplete_gaps: Mapping[str, str]
    claims: Sequence[ClaimAssessment]
    e6_details: Sequence[Mapping[str, Any]]
    feasibility: Sequence[FeasibilityProfile]
    e7_details: Sequence[Mapping[str, Any]]
    evaluation_basis: Mapping[str, Any] = field(default_factory=dict)
    run_info: Mapping[str, Any] = field(default_factory=dict)
    # Scope guards (docs/PROPOSAL_SCOPE_GUARDS.md): {"min_closeness", "min_relevance"}, or
    # None (the default) for the unguarded report.
    guards: Mapping[str, float] | None = None


OUT_OF_SCOPE = "Idea appears outside this snapshot's domain"


def _scope(inp: ReportInputs) -> dict[str, Any] | None:
    """Guard (a): out of scope when no claim's closest-paper score (E6 `closest_score`)
    reaches `min_closeness`. A claim without a score counts as below it."""
    if inp.guards is None:
        return None
    scores = [d.get("closest_score") for d in inp.e6_details]
    known = [x for x in scores if isinstance(x, (int, float))]
    best = max(known) if known else None
    out = best is None or best < inp.guards["min_closeness"]
    closest = {p for c in inp.claims for p in c.closest_work_ids}
    return {"out_of_scope": out, "best_closeness": best,
            "min_closeness": inp.guards["min_closeness"], "closest_papers": closest}


def _dropped_facts(inp: ReportInputs) -> dict[str, dict[str, Any]]:
    """Guard (b), and (a)'s feasibility rule: a paper-quote FACT is hidden when its source
    passage scores below `min_relevance` against every claim, or, when the idea is out of
    scope, when its paper is not among the claims' closest work. Keyed by item ID."""
    scope = _scope(inp)
    if scope is None or not inp.e7_details:
        return {}
    d = inp.e7_details[0]
    sources, rel = d.get("sources", {}), d.get("fact_relevance", {})
    thr = inp.guards["min_relevance"] if inp.guards else 0.0
    out: dict[str, dict[str, Any]] = {}
    for it in d.get("items", []):
        src = it.get("source")
        if it["label"] != "FACT" or src not in sources:
            continue
        score = rel.get(src)
        reasons = []
        if score is None or score < thr:
            reasons.append(f"source passage relevance {score if score is not None else 'n/a'}"
                           f" < {thr}")
        if scope["out_of_scope"] and sources[src]["paper_id"] not in scope["closest_papers"]:
            reasons.append("idea out of scope and the source paper is not closest work")
        if reasons:
            out[it["id"]] = {"item_id": it["id"], "dimension": it["dimension"], "source": src,
                             "paper_id": sources[src]["paper_id"], "relevance": score,
                             "reasons": reasons}
    return out


class _Writer:
    """Collects generated lines (linted) apart from quoted text (paper quotes, the user's
    idea), and every evidence ID the report cites."""

    def __init__(self) -> None:
        self.generated: list[str] = []
        self.cited: list[str] = []

    def say(self, text: str) -> str:
        self.generated.append(text)
        return text

    def quote(self, e: EvidenceRecord, papers: Mapping[str, PaperRecord]) -> dict[str, Any]:
        self.cited.append(e.evidence_id)
        title = papers[e.paper_id].title if e.paper_id in papers else e.paper_id
        return {"evidence_id": e.evidence_id, "paper_id": e.paper_id, "paper_title": title,
                "chunk_id": e.chunk_id, "quote": e.quote, "char_start": e.char_start,
                "char_end": e.char_end, "quote_verified": e.quote_verified,
                "abstract_only": e.abstract_only}


def lint_wording(lines: Sequence[str]) -> list[str]:
    """Banned words in generated text; "open gap" only on a line about an OPEN verdict."""
    out = [f"banned word {m.group(0)!r} in: {t}" for t in lines
           for m in BANNED_WORDS.finditer(t)]
    out += [f"'open gap' outside an OPEN verdict in: {t}" for t in lines
            if OPEN_GAP.search(t) and "status OPEN" not in t]
    return out


def _gap_section(inp: ReportInputs, w: _Writer) -> list[dict[str, Any]]:
    verdict_by_gap = {v.gap_id: v for v in inp.verdicts}
    by_condition = {a.condition_id: a for a in inp.assessments
                    if a.condition_id in {c.condition_id for c in inp.conditions}}
    items = []
    for gap in inp.gaps:
        v = verdict_by_gap.get(gap.gap_id)
        source = next((inp.papers[p] for p in gap.source_paper_ids if p in inp.papers), None)
        item: dict[str, Any] = {
            "gap_id": gap.gap_id, "statement": gap.statement,
            "source_paper": {"paper_id": source.paper_id, "title": source.title}
            if source else None, "t0": gap.t0,
            "source_quotes": [w.quote(inp.evidence[e], inp.papers) for e in gap.evidence_ids
                              if e in inp.evidence]}
        if v is None:
            reason = inp.incomplete_gaps.get(gap.gap_id, "no verdict recorded")
            item.update(status=None, incomplete=True, summary=w.say(
                f"Gap {gap.gap_id}: incomplete, no verdict ({reason[:160]})."))
            items.append(item)
            continue
        conds = []
        for c in (c for c in inp.conditions if c.gap_id == gap.gap_id):
            a = by_condition.get(c.condition_id)
            conds.append({
                "condition_id": c.condition_id, "text": c.text,
                "state": a.state if a else None, "adequacy": a.adequacy if a else None,
                "evidence_strength": a.evidence_strength if a else None,
                "reason_codes": a.reason_codes if a else [],
                "support": [w.quote(inp.evidence[e], inp.papers)
                            for e in (a.support_ids if a else []) if e in inp.evidence],
                "counter_ids": a.counter_ids if a else [],
                "summary": w.say(f"Condition {c.condition_id}: {a.state if a else 'not assessed'}"
                                 + (f" ({a.adequacy}, {a.evidence_strength}); reasons "
                                    f"{', '.join(a.reason_codes) or 'none'}." if a else "."))})
        item.update(status=v.status, invalid_at_source=v.invalid_at_source, as_of=v.as_of,
                    rule_version=v.rule_version, search_rounds=v.search_rounds,
                    coverage_notes=v.coverage_notes, conditions=conds,
                    summary=w.say(f"Gap {gap.gap_id}: status {v.status} as of {v.as_of} "
                                  f"(rules {v.rule_version}, {v.search_rounds} widening "
                                  "round(s))" + (", invalid at source" if v.invalid_at_source
                                                 else "") + "."))
        items.append(item)
    return items


def _alignment_section(inp: ReportInputs, w: _Writer) -> list[dict[str, Any]]:
    details = {d.get("claim_id"): d for d in inp.e6_details}
    claim_text = {c.claim_id: c.text for c in inp.idea.claims}
    items = []
    for c in inp.claims:
        d = details.get(c.claim_id, {})
        label = d.get("label") or str(c.anticipation)
        quotes = [w.quote(inp.evidence[q["evidence_id"]], inp.papers)
                  for q in d.get("evidence", []) if q["evidence_id"] in inp.evidence]
        alignment = d.get("alignment", {})
        items.append({
            "claim_id": c.claim_id, "claim": claim_text.get(c.claim_id, ""),
            "anticipation": label, "reason_codes": d.get("reason_codes", []),
            "anticipating_papers": [{"paper_id": p, "title": inp.papers[p].title
                                     if p in inp.papers else p}
                                    for p in c.anticipating_paper_ids],
            "evidence": quotes, "gap_alignment": c.gap_alignment,
            "aligned_condition_ids": c.aligned_condition_ids, "gap_outcome": c.gap_outcome,
            "alignment_reasons": alignment.get("reason_codes", []),
            "aligned_gap_ids": alignment.get("gap_ids", []),
            "closest_work": [{"paper_id": p, "title": inp.papers[p].title
                              if p in inp.papers else p} for p in c.closest_work_ids],
            "closest_work_note": CLOSEST_NOTE, "search_scope": c.search_scope,
            "rules_version": d.get("rules_version"),
            "summary": w.say(
                f"Claim {c.claim_id}: anticipation {label}"
                + (f" ({', '.join(d.get('reason_codes', []))})" if d.get("reason_codes") else "")
                + f"; gap alignment {c.gap_alignment}; gap outcome {c.gap_outcome}.")})
    return items


def _feasibility_section(inp: ReportInputs, w: _Writer) -> list[dict[str, Any]]:
    if not inp.e7_details:
        return []
    d = inp.e7_details[0]
    sources = d.get("sources", {})
    measurements = d.get("measurements", {})
    dropped = _dropped_facts(inp)
    kept_paper_facts = sum(1 for it in d.get("items", []) if it["label"] == "FACT"
                           and it.get("source") in sources and it["id"] not in dropped)
    none_relevant = bool(dropped) and kept_paper_facts == 0
    out = []
    for dim, rating in d.get("ratings", {}).items():
        rows = []
        for it in (i for i in d.get("items", []) if i["dimension"] == dim):
            if it["id"] in dropped:
                continue
            row: dict[str, Any] = {"id": it["id"], "label": it["label"],
                                   "text": w.say(it["text"]), "origin": it.get("origin"),
                                   "proposed_label": it.get("proposed_label"),
                                   "reason": it.get("reason"),
                                   "depends_on": list(it.get("depends_on") or [])}
            src = it.get("source")
            if it["label"] == "FACT" and src in sources:
                eid = sources[src]["evidence_id"]
                if eid in inp.evidence:
                    row["source_quote"] = w.quote(inp.evidence[eid], inp.papers)
            elif it["label"] == "FACT" and src in measurements:
                row["measurement"] = {"key": src, **measurements[src]}
            rows.append(row)
        hidden = sum(1 for x in dropped.values() if x["dimension"] == dim)
        note = (f" (Rated before {hidden} fact(s) were hidden by the scope guards"
                + ("; no relevant evidence in this corpus" if none_relevant else "")
                + "; see Limits.)" if hidden else "")
        out.append({"dimension": dim, "rating": rating["rating"],
                    "rationale": w.say(rating["rationale"] + note), "items": rows})
    return out


def _limits_section(inp: ReportInputs, w: _Writer) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for gid, reason in inp.incomplete_gaps.items():
        items.append({"kind": "incomplete_gap", "gap_id": gid,
                      "text": w.say(f"Gap {gid} has no verdict: {reason[:200]}.")})
    for v in inp.verdicts:
        if v.status == "UNDETERMINED":
            items.append({"kind": "undetermined_gap", "gap_id": v.gap_id, "text": w.say(
                f"Gap {v.gap_id} is UNDETERMINED: the evidence or coverage was not enough "
                "for a decision.")})
    for d in inp.e6_details:
        if d.get("label") == "UNDETERMINED":
            items.append({"kind": "undetermined_claim", "claim_id": d.get("claim_id"),
                          "text": w.say(f"Claim {d.get('claim_id')}: anticipation UNDETERMINED "
                                        f"({', '.join(d.get('reason_codes', []))}).")})
    for d in inp.e7_details:
        demoted = [i for i in d.get("items", []) if i.get("reason")]
        if demoted:
            items.append({"kind": "demoted_items", "count": len(demoted), "text": w.say(
                f"{len(demoted)} feasibility item(s) were proposed as facts or conclusions "
                "without a checkable source and are shown as hypotheses.")})
    scope = _scope(inp)
    if scope is not None:
        best = scope["best_closeness"]
        items.append({"kind": "scope_check", "out_of_scope": scope["out_of_scope"],
                      "best_closeness": best, "min_closeness": scope["min_closeness"],
                      "text": w.say(
            f"Scope check: the best closest-paper score over all claims is "
            f"{'n/a' if best is None else round(best, 2)} (cross-encoder; threshold "
            f"{scope['min_closeness']}); "
            + ("the idea appears outside this snapshot's domain." if scope["out_of_scope"]
               else "at least one claim has related work in the snapshot."))})
        for x in _dropped_facts(inp).values():
            items.append({"kind": "dropped_fact", **x, "text": w.say(
                f"Feasibility FACT {x['item_id']} ({x['dimension']}) was hidden: "
                f"{'; '.join(x['reasons'])} (source {x['source']}, paper {x['paper_id']}).")})
    basis = dict(inp.evaluation_basis)
    if basis.get("unmeasured"):
        items.append({"kind": "evaluation_basis", **basis, "text": w.say(str(basis["text"]))})
    elif basis:
        items.append({"kind": "evaluation_basis", **basis, "text": w.say(
            f"Evaluation basis (dev gold set): {basis.get('rows', '?')} gap rows, "
            f"{basis.get('human_verified', '?')} HUMAN_VERIFIED, {basis.get('ai_drafted', '?')} "
            f"AI_DRAFTED, {basis.get('confidence_1', '?')} with labeler confidence 1; "
            f"{basis.get('ideas', '?')} dev ideas. Counts only; no claim of statistical "
            "significance.")})
    items.append({"kind": "method", "text": w.say(
        "Statuses and labels come only from versioned deterministic rules; language models "
        "and NLI supply features. Search covers only the stated snapshot, pools and dates.")})
    return items


def build_report(ctx: EngineContext, inp: ReportInputs) -> ReportResult:
    w = _Writer()
    idea_items = [{"idea_id": inp.idea.idea_id, "text": inp.idea.text,
                   "claims": [{"claim_id": c.claim_id, "text": c.text, "facets": c.facets}
                              for c in inp.idea.claims],
                   "target_problems": inp.idea.target_problems,
                   "domain_labels": [d.model_dump() for d in inp.idea.domain_labels],
                   "ambiguity_flags": inp.idea.ambiguity_flags}]
    sections = [
        {"title": "Idea", "items": idea_items},
        {"title": "Landscape", "items": [dict(inp.landscape)]},
        {"title": "Gap verdicts", "items": _gap_section(inp, w)},
        {"title": "Alignment", "items": _alignment_section(inp, w)},
        {"title": "Feasibility", "items": _feasibility_section(inp, w)},
        {"title": "Limits and unverified items", "items": _limits_section(inp, w)},
    ]
    citation_checks = [{"evidence_id": e, "quote_verified": inp.evidence[e].quote_verified}
                       for e in dict.fromkeys(w.cited) if e in inp.evidence]
    violations = lint_wording(w.generated)

    problems = []
    stubs = sorted({r.producer for r in inp.records if "-stub" in (r.producer or "")})
    if stubs:
        problems.append(f"stub output(s) behind this report: {', '.join(stubs)}")
    mock_count = sum(r.is_mock for r in inp.records)
    if mock_count:
        problems.append(f"{mock_count} of the {len(inp.records)} records behind this report are "
                        "mock outputs (is_mock=true); mock outputs are excluded from reports "
                        "and evaluation")
    unverified = [c["evidence_id"] for c in citation_checks if not c["quote_verified"]]
    if unverified:
        problems.append(f"{len(unverified)} cited quote(s) are not verified")
    if violations:
        problems.append(f"{len(violations)} wording violation(s)")
    allowed = not problems
    message = "Export allowed." if allowed else "Export refused: " + "; ".join(problems) + "."
    run_info = dict(inp.run_info)
    notices = [str(run_info.pop("banner"))] if run_info.get("banner") else []
    if run_info.get("label"):
        notices.append(str(run_info.pop("label")))
    scope = _scope(inp)
    if scope is not None and scope["out_of_scope"]:
        notices.append(OUT_OF_SCOPE)
    if notices:
        run_info["notices"] = notices
        bad = lint_wording(notices)
        if bad:
            violations = [*violations, *bad]
            allowed = False
            message = "Export refused: " + f"{len(bad)} wording violation(s) in the header."
    sections.append({"title": "Export", "items": [{"allowed": allowed, "message": message,
                                                   "run": run_info}]})
    report = Report(report_id=report_id(ctx.run_id), sections=sections,
                    citation_checks=citation_checks, wording_violations=violations,
                    export_paths=[], **ctx.prov(ENGINE, VERSION))
    return ReportResult(report, allowed, message)


# Rendering: the same templates for Markdown and for the HTML that becomes the PDF.

def _q(x: Mapping[str, Any]) -> str:
    name = (f"{x['paper_title']} ({x['paper_id']})" if x["paper_title"] != x["paper_id"]
            else f"paper {x['paper_id']}")
    where = f"{name}, chars {x['char_start']}-{x['char_end']}"
    flags = ", verified" if x["quote_verified"] else ", NOT VERIFIED"
    flags += ", abstract only" if x.get("abstract_only") else ""
    return f"> \"{' '.join(str(x['quote']).split())}\"\n>\n> {where}{flags}"


def render_markdown(report: Report) -> str:
    s = {sec["title"]: sec["items"] for sec in report.sections}
    out = [f"# GapTrace report {report.report_id}", ""]
    run = (s.get("Export") or [{}])[0].get("run", {})
    for notice in run.get("notices", []):
        out += [f"**{notice}**", ""]
    if run:
        out += [f"Run {run.get('run_id')}; as of {run.get('as_of')}; snapshot "
                f"{run.get('snapshot_id')}; profile {run.get('profile')}.", ""]
    for idea in s.get("Idea", []):
        out += ["## 1. Idea", "", "The idea as submitted:", "", f"> {idea['text']}", "",
                "Claims (from E1):", ""]
        out += [f"- **{c['claim_id']}**: {c['text']}" + (f" (facets: {', '.join(c['facets'])})"
                                                          if c["facets"] else "")
                for c in idea["claims"]]
        out.append("")
    out += ["## 2. Landscape", ""]
    for land in s.get("Landscape", []):
        for key, value in land.items():
            if key == "coverage" and isinstance(value, Mapping):
                # Every paper with a role in this run (competitors, gap sources and closure
                # candidates from the gap pools), not the snapshot's membership.
                value = {"papers matched in this run (all roles)": value.get("papers"),
                         **{k: v for k, v in value.items() if k != "papers"}}
            elif key == "snapshot" and isinstance(value, Mapping) and "papers" in value:
                value = {"papers in snapshot": value["papers"],
                         **{k: v for k, v in value.items() if k != "papers"}}
            out.append(f"- {key}: {value}")
    out += ["", "## 3. Gap verdicts", ""]
    for g in s.get("Gap verdicts", []):
        out += [f"### Gap {g['gap_id']}", "", g["summary"], "",
                f"Gap statement: {g['statement']}", ""]
        if g.get("source_paper"):
            out += [f"Source: {g['source_paper']['title']} ({g['source_paper']['paper_id']}), "
                    f"t0 {g.get('t0')}", ""]
        for x in g.get("source_quotes", []):
            out += [_q(x), ""]
        for c in g.get("conditions", []):
            out += [f"- {c['summary']} {c['text']}"]
            for x in c["support"]:
                out += ["", _q(x)]
            out.append("")
        if g.get("coverage_notes"):
            out += [f"Coverage: `{g['coverage_notes'][:600]}`", ""]
    out += ["## 4. Alignment", ""]
    for c in s.get("Alignment", []):
        out += [f"### Claim {c['claim_id']}", "", c["summary"], ""]
        for x in c["evidence"]:
            out += [_q(x), ""]
        if c["closest_work"]:
            out += [f"Closest work ({c['closest_work_note']}): "
                    + "; ".join(p["title"] for p in c["closest_work"]), ""]
        out += [f"Search scope: {c['search_scope']}", ""]
    out += ["## 5. Feasibility (advisory)", "",
            "Each dimension is described separately; there is no overall score. FACT items "
            "cite a verified quote or a measurement; HYPOTHESIS items are not findings.", ""]
    for d in s.get("Feasibility", []):
        out += [f"### {d['dimension']}: {d['rating']}", "", d["rationale"], ""]
        for it in d["items"]:
            tag = "Hypothesis (not a finding)" if it["label"] == "HYPOTHESIS" else it["label"]
            extra = f" [proposed as {it['proposed_label']}: {it['reason']}]" if it["reason"] else ""
            extra += f" [computed by rule from {', '.join(it['depends_on'])}]" \
                if it.get("origin") == "rule" else ""
            out.append(f"- **{tag}**: {it['text']}{extra}")
            if it.get("source_quote"):
                out += ["", _q(it["source_quote"]), ""]
            if it.get("measurement"):
                m = it["measurement"]
                out.append(f"  - measured {m['key']} = {m['value']} {m.get('unit', '')} "
                           f"({m.get('how')}, {m.get('measured_at')})")
        out.append("")
    out += ["## 6. Limits and unverified items", ""]
    out += [f"- {x['text']}" for x in s.get("Limits and unverified items", [])]
    export = (s.get("Export") or [{}])[0]
    out += ["", f"Citation checks: {len(report.citation_checks)} quotes, "
            f"{sum(not c['quote_verified'] for c in report.citation_checks)} unverified. "
            f"{export.get('message', '')}", ""]
    return "\n".join(out)


def render_html(markdown: str) -> str:
    """A small Markdown subset (headings, bullets, quotes, bold) as HTML for the PDF."""
    body: list[str] = []
    for line in markdown.splitlines():
        text = html.escape(line)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
        if line.startswith("### "):
            body.append(f"<h3>{text[4:]}</h3>")
        elif line.startswith("## "):
            body.append(f"<h2>{text[3:]}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{text[2:]}</h1>")
        elif line.startswith("> "):
            body.append(f"<blockquote>{text[5:]}</blockquote>")
        elif line.startswith(("- ", "  - ")):
            body.append(f"<p style='margin-left:{12 if line.startswith('- ') else 24}px'>"
                        f"&bull; {text.lstrip('- ')}</p>")
        elif line.strip() and line.strip() != ">":
            body.append(f"<p>{text}</p>")
    return "<html><body style='font-family:sans-serif;font-size:10pt'>" + "".join(body) + \
        "</body></html>"


def write_pdf(html_text: str, path: Path) -> None:
    import pymupdf

    story = pymupdf.Story(html=html_text)
    writer = pymupdf.DocumentWriter(str(path))
    page = pymupdf.paper_rect("a4")
    area = page + (36, 36, -36, -36)
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(area)
        story.draw(device)
        writer.end_page()
    writer.close()


def export(result: ReportResult, out_dir: Path) -> list[str]:
    """Write report.md and report.pdf; refuses (returns []) when the checks failed."""
    if not result.export_allowed:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(result.report)
    md_path, pdf_path = out_dir / "report.md", out_dir / "report.pdf"
    md_path.write_text(markdown, encoding="utf-8")
    write_pdf(render_html(markdown), pdf_path)
    return [str(md_path), str(pdf_path)]

