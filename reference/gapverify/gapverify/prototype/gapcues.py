"""Typed gap-claim cues for the Phase 1 prototype only (the labeling bootstrap in labeling.py is unchanged).

Types (checked in this priority order; the first matching type wins):
  absence                        - says prior work / knowledge is missing ("no prior work", "has not been explored")
  existing_method_limitation     - a prior-work subject ("existing methods", "Smith et al.") + a limitation verb
                                   (fail / ignore / overlook / assume / struggle / limited / cannot). Only counted in
                                   LIMITATION_SECTIONS; method/experiment text never counts.
  own_limitation_or_future_work  - the paper's own limitations or future work. NOT a claim about prior work: reported
                                   separately and never counted as a gap.
Each match also returns `query_text` (the sentence with all cue spans removed) and `key_phrase` (the words the
claim is about), used by the evidence matcher. See docs/DECISIONS.md #28-#31.
"""
from __future__ import annotations

import re

from ..retrieval import content_terms, norm_term

ABSENCE = "absence"
EXISTING = "existing_method_limitation"
OWN = "own_limitation_or_future_work"
PRIOR_WORK_TYPES = (ABSENCE, EXISTING)
GAP_TYPE_GUESS = {ABSENCE: "explicit", EXISTING: "implicit", OWN: "not_applicable"}

# ingestion folds "Limitations", "Future work" and "Discussion and conclusion" into `conclusion`; a standalone
# "Discussion" heading is tagged `other` by ingestion and is therefore excluded (conservative).
LIMITATION_SECTIONS = {"introduction", "related_work", "discussion", "limitations", "conclusion"}

_W = r"(?:[\w\-]+\s+)"   # one word + space
_PAST = (r"(?:explored|studied|investigated|addressed|examined|considered|analy[sz]ed|evaluated|tested|attempted|"
         r"tackled|done|reported|quantified|understood)")
_PRIOR_SUBJ = (r"(?:\b(?:existing|prior|previous|most|current|conventional|traditional|earlier|state-of-the-art)\s+"
               + _W + r"{0,3}?(?:methods?|models?|approach(?:es)?|systems?|works?|studies|techniques|frameworks?|"
               r"architectures?|LMs|PLMs|LLMs|transformers|metrics|benchmarks|datasets|algorithms|solutions)\b"
               r"|\bet al\.?(?:\s*\(\d{4}[a-z]?\))?)")
_LIMIT_VERB = (r"\b(?:fail(?:s|ed)?|ignor(?:e|es|ed)|overlook(?:s|ed)?|neglect(?:s|ed)?|assum(?:e|es|ed)|"
               r"struggl(?:e|es|ed)|(?:are|is|remain|remains)\s+limited|limited\s+to|cannot|can\s*not|"
               r"(?:are|is)\s+unable)\b")

CUES: list[tuple[str, str, re.Pattern]] = [(t, name, re.compile(p, re.I)) for t, name, p in [
    (ABSENCE, "no_prior_work",
     r"\bno\s+(?:prior|previous|existing|other|earlier|published)\s+" + _W + r"{0,2}?(?:works?|stud(?:y|ies)|"
     r"research|approach(?:es)?|methods?|systems?|attempts?|papers?|efforts?|datasets?|benchmarks?)\b"),
    (ABSENCE, "to_our_knowledge", r"\bto\s+(?:the\s+best\s+of\s+)?our\s+knowledge\b"),
    (ABSENCE, "has_not_been_done",
     r"\b(?:has|have|had)\s+(?:not|never)\s+(?:yet\s+)?been\s+(?:\w+\s+)?" + _PAST + r"\b"),
    (ABSENCE, "yet_to_be_done", r"\b(?:has|have|is|are)\s+yet\s+to\s+be\s+" + _PAST + r"\b"),
    (ABSENCE, "remains_open",
     r"\bremains?\s+(?:largely\s+|mostly\s+|still\s+|relatively\s+|so\s+far\s+)?(?:unexplored|underexplored|"
     r"understudied|unclear|unknown|unanswered|unsolved|an\s+open\s+(?:question|problem|challenge|issue)|"
     r"open|poorly\s+understood)\b"),
    (ABSENCE, "it_is_unclear", r"\bit\s+(?:is|remains)\s+(?:still\s+|currently\s+|largely\s+)?(?:unclear|unknown)\b"),
    (ABSENCE, "little_attention",
     r"\b(?:little|limited|less|scant|scarce)\s+(?:attention|work|research|effort)\s+(?:has|have)\s+been\b"
     r"|\b(?:received|receive|receives|attracted)\s+(?:relatively\s+)?(?:little|limited|less|scant)\s+attention\b"),
    (ABSENCE, "few_studies",
     r"(?<![Aa]\s)\b(?:very\s+|relatively\s+)?few\s+(?:prior\s+|previous\s+|existing\s+)?(?:works|studies|papers|"
     r"attempts|efforts)\b|\bonly\s+a\s+few\s+(?:\w+\s+)?(?:works|studies|papers|attempts|efforts)\b"),
    (ABSENCE, "lack_of", r"\black\s+of\b"),
    (EXISTING, "prior_subject_limitation_verb", _PRIOR_SUBJ + r"[^.;:]{0,80}?" + _LIMIT_VERB),
    (EXISTING, "limitation_of_prior_work",
     r"\b(?:limitations?|shortcomings?|drawbacks?)\s+of\s+(?:the\s+)?(?:existing|prior|previous|current|most|"
     r"conventional|traditional|earlier)\b"),
    (OWN, "we_leave_for_future_work", r"\bwe\s+leave\b[^.]{0,120}?\bfor\s+future\s+(?:work|research|study)\b"),
    (OWN, "future_work", r"\bfuture\s+(?:work|research|directions?|studies)\b"),
    (OWN, "limitation", r"\blimitations?\b(?!\s+of\s+(?:the\s+)?(?:existing|prior|previous|current|most|"
                        r"conventional|traditional|earlier)\b)"),
]]

# Generic research words that never count as evidence overlap on their own (DECISIONS #30). Normalised with
# retrieval.norm_term, so plurals are covered.
GENERIC_RESEARCH_WORDS = sorted({
    "explore", "explored", "exploring", "exploration", "study", "studied", "studies", "studying", "work", "worked",
    "model", "modeling", "modelling", "method", "methodology", "approach", "technique", "paper", "propose",
    "proposed", "research", "researcher", "task", "result", "prior", "previous", "existing", "recent", "recently",
    "current", "new", "novel", "use", "used", "using", "usage", "based", "performance", "perform", "performed",
    "problem", "data", "dataset", "show", "shown", "showed", "knowledge", "best", "first", "way", "example",
    "case", "various", "different", "set", "setting", "system", "framework", "analysis", "analyze", "investigate",
    "investigated", "address", "addressed", "examine", "examined", "consider", "considered", "evaluate",
    "evaluated", "evaluation", "attempt", "effort", "language", "lm", "llm", "plm", "nlp", "neural", "text",
    "state", "art", "well", "able", "important", "significant", "large", "small", "learning", "deep", "machine",
    "train", "trained", "training", "test", "tested", "improve", "improved", "improvement", "effective",
    "effectively", "achieve", "achieved", "obtain", "obtained", "demonstrate", "demonstrated", "present",
    "presented", "introduce", "introduced", "make", "making", "given", "general", "specific", "field",
    "area", "domain", "aspect", "question", "issue", "challenge", "open", "unexplored", "unclear", "attention",
    "little", "lack", "limited", "limitation", "fail", "failed", "remain", "remains", "something", "thing",
})


def _clause_after(sentence: str, end: int) -> str:
    rest = re.split(r"[;:!?]|\.\s|,\s+(?:but|while|whereas|although|which|so)\b", sentence[end:], maxsplit=1)[0]
    return " ".join(rest.split()[:12])


def _clause_before(sentence: str, start: int) -> str:
    return re.split(r"[;:!?]|\.\s|,", sentence[:start])[-1]


def _has_content(s: str) -> bool:
    stop = {norm_term(w) for w in GENERIC_RESEARCH_WORDS}
    return any(norm_term(t) not in stop for t in content_terms(s))


def match(sentence: str, section: str) -> dict | None:
    """First matching typed cue, or None. {gap_type, gap_type_guess, cue_name, cue, query_text, key_phrase}."""
    for gtype, name, pat in CUES:
        m = pat.search(sentence)
        if not m:
            continue
        if gtype == EXISTING and section not in LIMITATION_SECTIONS:
            continue                                   # method/experiment text never counts
        query_text = sentence
        for _t, _n, p in CUES:
            query_text = p.sub(" ", query_text)
        key = _clause_after(sentence, m.end())
        if not _has_content(key):
            key = _clause_before(sentence, m.start())
        if not _has_content(key):
            key = query_text
        return {"gap_type": gtype, "gap_type_guess": GAP_TYPE_GUESS[gtype], "cue_name": name, "cue": m.group(0),
                "query_text": " ".join(query_text.split()), "key_phrase": key.strip()}
    return None
