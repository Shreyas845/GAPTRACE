// Frozen vocabulary (CLAUDE.md 2.3) and plain words for rule reason codes. Display only:
// labels come from the API exactly as the deterministic rules assigned them.

export const GAP_STATUS = {
  OPEN: { cls: "open", icon: "ring", word: "Open" },
  PARTIALLY_ADDRESSED: { cls: "partial", icon: "half", word: "Partially addressed" },
  CLOSED: { cls: "closed", icon: "disc", word: "Closed" },
  UNDETERMINED: { cls: "undet", icon: "question", word: "Undetermined" },
  // UI label only, never a verdict (CLAUDE.md 2.3): the gap has no stored verdict in this run.
  NOT_YET_VERIFIED: { cls: "plain", icon: "warn", word: "Not yet verified" },
};

/** The label a gap is shown with: its rule-assigned status, or NOT_YET_VERIFIED (UI only). */
export const gapStatus = (g) => g.status || "NOT_YET_VERIFIED";

export const CONDITION_STATE = {
  UNMET: { cls: "open", icon: "ring" },
  PARTLY_MET: { cls: "partial", icon: "half" },
  MET: { cls: "closed", icon: "disc" },
  UNDETERMINED: { cls: "undet", icon: "question" },
};

export const ANTICIPATION = {
  ANTICIPATED: { cls: "anticipated", icon: "square" },
  PARTIALLY_ANTICIPATED: { cls: "part-ant", icon: "halfsquare" },
  NONE_FOUND_IN_SCOPE: { cls: "none-found", icon: "emptysquare" },
  UNDETERMINED: { cls: "undet", icon: "question" },
};

export const ALIGNMENT = { DIRECT: "Direct", ENABLING: "Enabling", NONE_FOUND: "None found" };
export const OUTCOME = {
  GROUNDED: "Grounded in an open or partly addressed gap",
  TARGETS_ADDRESSED_PROBLEM: "Targets a problem later work closed",
  UNANCHORED: "Not anchored to a verified gap",
};

export const FEASIBILITY_RATING = {
  SUPPORTED_BY_FACTS: "Supported by facts",
  HYPOTHESIS_ONLY: "Hypotheses only",
  NOT_ASSESSED: "Not assessed",
};

const PLAIN = {
  no_supporting_evidence: "No passage supported this condition.",
  strength_not_applicable: "No evidence, so evidence strength does not apply.",
  strength_claimed: "The paper only claims it; it does not demonstrate it.",
  strength_proposed: "The paper only proposes it.",
  scope_mismatch: "The passage covers a different scope than the condition asks for.",
  second_opinion_partial: "A second reading judged the match partial.",
  second_opinion_missing: "No second reading was available, so the stronger label is withheld.",
  second_opinion_disagreement: "A second reading disagreed with the match.",
  entailment_below_met: "The passage does not entail the condition strongly enough to meet it.",
  entailment_below_partly: "The best passage does not entail the condition strongly enough.",
  entailment_below_anticipated: "The quote does not entail the claim strongly enough to anticipate it.",
  nli_only_no_extracted_evidence: "Passages looked related, but no verifiable quote was extracted.",
  overlap_partial: "Earlier work covers part of this claim, not all of it.",
  no_aligned_gap: "No verified gap aligns with this claim.",
  facets_missing: "Some parts of the claim are not covered.",
  extraction_failed: "Evidence extraction failed for this item.",
  samples_disagree: "Repeated readings disagreed.",
  only_self_describing_evidence: "The only evidence is the source paper describing itself.",
  source_quote_not_found: "The gap's quote was not found in its source paper.",
  conditions_not_formed: "Closure conditions could not be formed.",
  conditions_undetermined: "Some conditions are undetermined.",
  aligned_gap_undetermined: "The aligned gap is itself undetermined.",
  aligned_gap_incomplete: "The aligned gap's verification is incomplete.",
  coverage_candidates: "Too few candidate papers were searched.",
  coverage_full_text: "Too few full-text papers were searched.",
  no_qualifying_quote: "No quote qualified.",
};

export function plainReason(code) {
  const m = /^coverage_passages:[^:]+:(\d+)<(\d+)$/.exec(code);
  if (m) return `Only ${m[1]} passage${m[1] === "1" ? "" : "s"} found; ${m[2]} are needed to decide.`;
  return PLAIN[code] || code.replaceAll("_", " ");
}

const ICONS = {
  ring: '<circle cx="8" cy="8" r="5.5" fill="none" stroke="currentColor" stroke-width="2"/>',
  half: '<circle cx="8" cy="8" r="5.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 2.5a5.5 5.5 0 0 1 0 11z" fill="currentColor"/>',
  disc: '<circle cx="8" cy="8" r="6.5" fill="currentColor"/>',
  question: '<circle cx="8" cy="8" r="5.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="2.2 1.8"/><path d="M6.4 6.4a1.7 1.7 0 1 1 2.3 1.6c-.5.2-.7.5-.7 1v.3" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="8" cy="11.1" r=".8" fill="currentColor"/>',
  square: '<rect x="2.5" y="2.5" width="11" height="11" rx="2" fill="currentColor"/>',
  halfsquare: '<rect x="3" y="3" width="10" height="10" rx="2" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 3h3a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H8z" fill="currentColor"/>',
  emptysquare: '<rect x="3" y="3" width="10" height="10" rx="2" fill="none" stroke="currentColor" stroke-width="2"/>',
  check: '<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  warn: '<path d="M8 2l6.5 11.5h-13z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M8 6.5v3.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="11.6" r=".8" fill="currentColor"/>',
  struck: '<circle cx="8" cy="8" r="5.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M3.5 12.5l9-9" stroke="currentColor" stroke-width="2"/>',
  lens: '<circle cx="7" cy="7" r="4.3" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10.2 10.2l3.6 3.6" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>',
  info: '<circle cx="8" cy="8" r="6.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M8 7.2v4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><circle cx="8" cy="4.9" r=".95" fill="currentColor"/>',
  close: '<path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
  chev: '<path d="M6 3.5L10.5 8 6 12.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  replay: '<path d="M3 8a5 5 0 1 0 1.6-3.7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M3.2 2.2v2.6h2.6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
  arrow: '<path d="M3 8h9.5M9 4.5L12.5 8 9 11.5" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>',
  download: '<path d="M8 2.5v8M4.8 7.6L8 10.8l3.2-3.2M3 13.5h10" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
};

export function icon(name, cls = "ico") {
  return `<svg class="${cls}" viewBox="0 0 16 16" aria-hidden="true">${ICONS[name] || ""}</svg>`;
}

/** A status badge: icon + exact vocabulary word, so meaning never rests on colour. */
export function badge(label, table, extra = "") {
  const v = table[label] || { cls: "undet", icon: "question" };
  return `<span class="badge b-${v.cls} ${extra}">${icon(v.icon)}<span>${esc(label)}</span></span>`;
}

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

/** D-163: an UNDETERMINED claim is stored as NONE_FOUND_IN_SCOPE with a scope starting
 * "UNDETERMINED:"; the UI shows the first-class label. */
export function shownLabel(a) {
  return a.anticipation === "NONE_FOUND_IN_SCOPE" && (a.search_scope || "").startsWith("UNDETERMINED:")
    ? "UNDETERMINED" : a.anticipation;
}

/** Truncate at a word boundary with an ellipsis (display only; the full text stays in the title). */
export function clip(text, n) {
  const s = String(text ?? "").replace(/\s+/g, " ").trim();
  if (s.length <= n) return s;
  const cut = s.slice(0, n - 1);
  const at = cut.lastIndexOf(" ");
  return (at > n * 0.6 ? cut.slice(0, at) : cut).replace(/[\s,;:.\-]+$/, "") + "…";
}
