"""Optional LLM zero-shot bootstrap labeler. Used ONLY to propose labels that humans then correct.

Set ANTHROPIC_API_KEY and GAPVERIFY_LLM_MODEL (a model id from your Anthropic account) to enable.
Without them, labeling falls back to the regex heuristic in labeling.py.
"""
from __future__ import annotations

import json
import os
import re

import requests

GAP_PROMPT = """You label sentences from scientific papers.
A GAP-CLAIM asserts that something has not been done, does not work, or remains unsolved
(e.g. "no prior work addresses X", "existing methods fail to handle Y", "remains an open problem").
Not gap-claims: plain future-work plans, descriptions of own results, neutral background.
Guideline:
{guideline}
Sentence: {sentence}
Answer with JSON only: {{"label": 0 or 1, "type": "explicit"|"implicit"|"none"}}"""

REL_PROMPT = """A paper A claimed this research gap: "{gap}"
A later paper B says: "{context}"
B's own claim: "{claim}"
Classify how B relates to the gap claim: SUPPORT (B says the gap still holds), EXTEND, QUALIFY (narrows it),
REFUTE (B does what A said was not done), or BACKGROUND (no direct engagement).
Answer JSON only: {{"relation": "..."}}"""


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("GAPVERIFY_LLM_MODEL"))


def _call(prompt: str, max_tokens: int = 100) -> str:
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json={"model": os.environ["GAPVERIFY_LLM_MODEL"], "max_tokens": max_tokens,
              "messages": [{"role": "user", "content": prompt}]}, timeout=60)
    r.raise_for_status()
    return r.json()["content"][0]["text"]


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def llm_gap_label(sentence: str, guideline: str = "") -> dict:
    out = _json(_call(GAP_PROMPT.format(guideline=guideline, sentence=sentence)))
    return {"label": int(out.get("label", 0)), "type": out.get("type", "none")}


def llm_relation_label(gap: str, context: str, claim: str) -> str:
    out = _json(_call(REL_PROMPT.format(gap=gap, context=context, claim=claim)))
    return str(out.get("relation", "BACKGROUND")).upper()
