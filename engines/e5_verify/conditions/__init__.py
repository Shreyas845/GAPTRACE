"""Closure conditions (Phase 4A, Part B; Addendum 4 D4 and D5).

1. An LLM drafts 1-4 atomic conditions (DRAFT) that keep the gap's specific qualifiers.
2. Deterministic checks decide REJECTED (empty, more than 40 words, token Jaccard >= 0.8
   with the gap sentence, duplicate of an earlier sibling); the rest are VALIDATED.
3. A critic from a different provider than the generator adds advisory notes only.
4. If nothing validates, one regeneration is allowed with the rejection reasons and the
   critic's notes as feedback. If still nothing validates, the outcome is
   `conditions_not_formed` (the E5 status rule will make the gap UNDETERMINED; no status is
   assigned here).
5. VALIDATED conditions are FROZEN: timestamped, content-hashed (condition_id is a hash of
   gap_id, normalised text and version) and stored append-only. A frozen condition is never
   edited; `revise_condition` makes a new version with a new ID.

LLM outputs are features: whether a condition is REJECTED or FROZEN is decided here, by
deterministic, versioned rules (CLAUDE.md 2.1 rule 11).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from contracts import ClosureCondition, GapObject
from contracts.enums import ConditionReview
from contracts.ids import condition_id
from core.llm import CallBudgetExhausted, LLMClient, LLMValidationError, NoProviderAvailable
from core.llm.prompts import load_prompt
from engines.common import (  # re-exported: the guard is shared with E2
    ConditionsNotFrozen,
    EngineContext,
    assert_frozen_for_retrieval,
)

ENGINE = "e5_verify"
VERSION = "0.4.0"
RULE_VERSION = "conditions-3"  # + qualifier-aware duplicates (D-134), grounding (D-150)
GENERATOR_PROMPT = ("e5_conditions", "v1")
CRITIC_PROMPT = ("e5_condition_critic", "v1")
MAX_CONDITIONS = 4
MAX_WORDS = 40
COPY_JACCARD = 0.8
MAX_ATTEMPTS = 2  # one regeneration
_WORD = re.compile(r"[a-z0-9]+")
_QUALIFIER = re.compile(r"\b(?:\d+(?:\.\d+)?[A-Za-z]*(?:-[a-z]+)?|[A-Z][A-Za-z0-9]*[A-Z0-9]"
                        r"[A-Za-z0-9\-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")


class ConditionDraft(BaseModel):
    text: str
    scope: str | None = None
    setting: str | None = None
    metric: str | None = None
    comparison: str | None = None
    required: bool = True
    or_group: str | None = None


class ConditionDrafts(BaseModel):
    conditions: list[ConditionDraft] = Field(min_length=1, max_length=MAX_CONDITIONS)


class CriticNote(BaseModel):
    index: int
    checkable: bool
    keeps_qualifiers: bool
    note: str


class CriticNotes(BaseModel):
    notes: list[CriticNote] = Field(default_factory=list, max_length=12)


@dataclass
class Review:
    attempt: int
    index: int
    draft: ConditionDraft
    state: str  # VALIDATED or REJECTED
    reasons: list[str] = field(default_factory=list)
    critic: CriticNote | None = None


@dataclass
class ConditionSet:
    gap_id: str
    outcome: str  # frozen | conditions_not_formed
    frozen: list[ClosureCondition]
    rejected: list[ClosureCondition]
    reviews: list[Review]
    attempts: int
    generator: str | None
    critic: str | None
    content_hash: str
    frozen_at: datetime | None
    failures: list[str] = field(default_factory=list)
    prompt_versions: dict[str, str] = field(default_factory=dict)

    @property
    def records(self) -> list[ClosureCondition]:
        return [*self.frozen, *self.rejected]


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


_STOP = frozenset("a an the one any some of to and or in on for with by from at as is are be "
                  "its it this that their than then into using use used reports report shows "
                  "show compares compare compared later published study paper".split())


def content_tokens(text: str) -> set[str]:
    return {t for t in _tokens(text) if t not in _STOP}


def is_duplicate(text: str, sibling: str) -> bool:
    """A duplicate asks for nothing its earlier sibling does not: its content words are a
    subset of the sibling's. Conditions that differ in a qualifier ("33B" vs "65B", "MLP" vs
    "LayerNorm") ask for different results and are kept (D-134)."""
    mine = content_tokens(text)
    return bool(mine) and mine <= content_tokens(sibling)


_NUMBER = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?:[A-Za-z%]+|-bits?\b)?")
_NAME = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Za-z0-9]*(?:[A-Z][A-Za-z0-9]*|\d[A-Za-z0-9]*)"
                   r"(?:-[A-Za-z0-9]+)*")


def condition_qualifiers(text: str) -> list[str]:
    """Numbers with units or sizes (8k, 65B, 48GB, 3-bit) and dataset or model names
    (acronyms, CamelCase, letter-digit mixes: MMLU, LayerNorm, GSM8K), lower-cased, in text
    order."""
    found = sorted([(m.start(), m.group(0)) for m in _NUMBER.finditer(text)]
                   + [(m.start(), m.group(0)) for m in _NAME.finditer(text)])
    return list(dict.fromkeys(q.lower() for _, q in found))


def ungrounded_qualifiers(condition: str, grounding_text: str) -> list[str]:
    """V11: the condition's qualifiers that appear neither in the gap quote nor in the
    source paper's text (case-insensitive, whole tokens)."""
    haystack = grounding_text.lower()
    return [q for q in condition_qualifiers(condition)
            if not re.search(rf"(?<![a-z0-9]){re.escape(q)}(?![a-z0-9])", haystack)]


def validate_drafts(drafts: Sequence[ConditionDraft], gap_statement: str,
                    attempt: int = 1, *, grounding_text: str | None = None) -> list[Review]:
    """D5's deterministic checks plus V11 grounding, in order; a draft that passes all of
    them is VALIDATED. Grounding applies when the quote and source text are given."""
    reviews: list[Review] = []
    for i, draft in enumerate(drafts):
        text = " ".join(draft.text.split())
        words = len(text.split())
        reasons: list[str] = []
        if not text:
            reasons.append("empty")
        elif words > MAX_WORDS:
            reasons.append(f"too_long:{words}_words")
        elif (score := jaccard(text, gap_statement)) >= COPY_JACCARD:
            reasons.append(f"copies_gap:jaccard={score:.2f}")
        elif grounding_text is not None and (
                missing := ungrounded_qualifiers(text, grounding_text)):
            reasons.append(f"ungrounded_qualifier:{','.join(missing)}")
        else:
            sibling = next((r.index for r in reviews if r.state == "VALIDATED"
                            and is_duplicate(text, r.draft.text)), None)
            if sibling is not None:
                reasons.append(f"duplicate_of:{sibling}")
        reviews.append(Review(attempt, i, draft.model_copy(update={"text": text}),
                              "REJECTED" if reasons else "VALIDATED", reasons))
    return reviews


def qualifier_coverage(gap_statement: str,
                       condition_texts: Sequence[str]) -> tuple[list[str], list[str]]:
    """(qualifiers of the gap found in some condition, qualifiers found in none). Advisory:
    numbers with units (65B, 16-bit), acronyms and CamelCase names (MLP, LayerNorm)."""
    qualifiers = list(dict.fromkeys(q.lower() for q in _QUALIFIER.findall(gap_statement)))
    joined = " ".join(condition_texts).lower()
    covered = [q for q in qualifiers if re.search(rf"(?<![a-z0-9]){re.escape(q)}(?![a-z0-9])",
                                                  joined)]
    return covered, [q for q in qualifiers if q not in covered]


def _feedback(reviews: Sequence[Review]) -> str:
    lines = ["", "Your previous conditions were not accepted. Fix these problems:"]
    for r in reviews:
        problems = list(r.reasons)
        if r.critic is not None and r.critic.note.strip().lower() != "ok":
            problems.append(f"reviewer: {r.critic.note}")
        if problems:
            lines.append(f"- condition {r.index} ({r.draft.text[:80]!r}): {'; '.join(problems)}")
    return "\n".join(lines) + "\n"


def _condition(ctx: EngineContext, gap: GapObject, draft: ConditionDraft, state: str,
               frozen_at: datetime | None, version: int | str) -> ClosureCondition:
    numeric = version if isinstance(version, int) else (
        int(version[1:].split("-", 1)[0]) if version.startswith("v") else 1)
    return ClosureCondition(
        condition_id=condition_id(gap.gap_id, draft.text, version), gap_id=gap.gap_id,
        text=draft.text, scope=draft.scope, setting=draft.setting, metric=draft.metric,
        comparison=draft.comparison, or_group=draft.or_group, required=draft.required,
        review_state=ConditionReview(state), frozen_at=frozen_at, version=numeric,
        **ctx.prov(ENGINE, VERSION))


def content_hash(conditions: Sequence[ClosureCondition]) -> str:
    payload = sorted((c.condition_id, " ".join(c.text.split()), c.version) for c in conditions)
    return hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()


def form_conditions(ctx: EngineContext, gap: GapObject, gap_quote: str, source_title: str,
                    llm: LLMClient, *, now: datetime, source_text: str | None = None,
                    version: int = 1) -> ConditionSet:
    """`source_text` turns on V11 grounding (quote + source text); `version` numbers a new
    condition set for the gap (old frozen versions stay stored)."""
    generator_prompt = load_prompt(*GENERATOR_PROMPT)
    critic_prompt = load_prompt(*CRITIC_PROMPT)
    reviews: list[Review] = []
    failures: list[str] = []
    generator = critic = None
    feedback = ""
    attempts = 0
    validated: list[Review] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        attempts = attempt
        content = generator_prompt.render(source_title=source_title, gap_statement=gap.statement,
                                          gap_quote=gap_quote, feedback=feedback)
        try:
            drafted = llm.structured([{"role": "user", "content": content}], ConditionDrafts,
                                     schema_version="e5-conditions-v1", temperature=0.0,
                                     role="bulk", sensitivity="public", prompt=generator_prompt)
        except (NoProviderAvailable, LLMValidationError, CallBudgetExhausted) as exc:
            failures.append(f"generator attempt {attempt}: {type(exc).__name__}: {exc}"[:300])
            if isinstance(exc, CallBudgetExhausted):
                break
            continue
        generator = f"{drafted.provider}/{drafted.model}"
        round_reviews = validate_drafts(
            drafted.value.conditions, gap.statement, attempt,
            grounding_text=None if source_text is None else f"{gap_quote} {source_text}")
        critic_content = critic_prompt.render(
            source_title=source_title, gap_statement=gap.statement,
            conditions_json=json.dumps([{"index": r.index, "text": r.draft.text}
                                        for r in round_reviews], ensure_ascii=False))
        try:
            notes = llm.structured([{"role": "user", "content": critic_content}], CriticNotes,
                                   schema_version="e5-critic-v1", temperature=0.0,
                                   role="second_opinion", sensitivity="public",
                                   exclude=[drafted.provider], prompt=critic_prompt)
            critic = f"{notes.provider}/{notes.model}"
            by_index = {n.index: n for n in notes.value.notes}
            for r in round_reviews:
                r.critic = by_index.get(r.index)
        except (NoProviderAvailable, LLMValidationError, CallBudgetExhausted) as exc:
            failures.append(f"critic attempt {attempt}: {type(exc).__name__}: {exc}"[:300])
        reviews += round_reviews
        validated = [r for r in round_reviews if r.state == "VALIDATED"]
        if validated:
            break
        feedback = _feedback(round_reviews)
    frozen = [_condition(ctx, gap, r.draft, ConditionReview.FROZEN.value, now, version)
              for r in validated]
    rejected = [_condition(ctx, gap, r.draft, ConditionReview.REJECTED.value, None,
                           f"v{version}-rejected-{r.attempt}" if version > 1
                           else f"rejected-{r.attempt}")
                for r in reviews if r.state == "REJECTED" and r.draft.text]
    return ConditionSet(
        gap_id=gap.gap_id, outcome="frozen" if frozen else "conditions_not_formed",
        frozen=frozen, rejected=list({c.condition_id: c for c in rejected}.values()),
        reviews=reviews, attempts=attempts, generator=generator, critic=critic,
        content_hash=content_hash(frozen), frozen_at=now if frozen else None,
        failures=failures,
        prompt_versions={p.name: f"{p.version}+{p.sha256[:12]}"
                         for p in (generator_prompt, critic_prompt)})


def revise_condition(ctx: EngineContext, frozen: ClosureCondition, new_text: str, *,
                     now: datetime) -> ClosureCondition:
    """A change to a frozen condition: a new version with a new ID; the original stays."""
    version = frozen.version + 1
    text = " ".join(new_text.split())
    return frozen.model_copy(update={
        "condition_id": condition_id(frozen.gap_id, text, version), "text": text,
        "version": version, "frozen_at": now, **ctx.prov(ENGINE, VERSION)})


__all__ = ["ConditionDraft", "ConditionDrafts", "ConditionSet", "ConditionsNotFrozen",
           "CriticNote", "CriticNotes", "Review", "assert_frozen_for_retrieval",
           "condition_qualifiers", "content_hash", "form_conditions", "qualifier_coverage",
           "revise_condition", "ungrounded_qualifiers", "validate_drafts"]


def frozen_records(sets: Sequence[ConditionSet]) -> list[dict[str, Any]]:
    return [{"gap_id": s.gap_id, "condition_id": c.condition_id, "text": c.text,
             "frozen_at": c.frozen_at.isoformat() if c.frozen_at else None,
             "version": c.version} for s in sets for c in s.frozen]
