"""Rule-based E1 baseline: one claim per sentence, keyword queries, keyword domain.

It is the fallback when no LLM answers and the comparison baseline for eval-e1. Spans are
exact sentence offsets in the idea text, so every baseline claim is verifiable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from engines.e2_corpus.index import bm25_tokens

MAX_CLAIMS = 8
MAX_QUERIES = 6
QUERY_TERMS = 6

DOMAIN_KEYWORDS = {
    "nlp": {"retrieval", "retrieved", "rag", "language", "reader", "tokens", "passage",
            "passages", "question", "answering", "llm", "llms", "transformer", "lora",
            "fine", "tuning", "finetuning", "quantize", "quantized", "adapter", "adapters",
            "context", "bit"},
    "scm": {"supply", "chain", "inventory", "demand", "forecasting", "forecast", "forecasts",
            "logistics", "routing", "supplier", "retail", "retailers", "promotions", "stock",
            "replenishment", "warehouse", "delivery", "trucks", "sales", "grocery", "vehicle"},
}
_SENTENCE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
_EVALUATION = re.compile(r"\b(test|evaluate|measure|compare|benchmark|dataset|baseline|"
                         r"against|mmlu|glue)\b", re.I)
_MECHANISM = re.compile(r"\b(my idea|i will (build|train|use|add|model|quantize|learn)|"
                        r"instead of|we propose|it will)\b", re.I)
_PROBLEM = re.compile(r"\b(problem|cannot|expensive|costly|too|limited|need|do(es)? not work|"
                      r"usually)\b", re.I)


@dataclass(frozen=True)
class SentenceClaim:
    text: str
    start: int
    end: int
    claim_type: str
    facets: list[str]


def sentences(text: str) -> list[tuple[int, int]]:
    spans = []
    for match in _SENTENCE.finditer(text):
        start, end = match.start(), match.end()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
    return spans


def claim_type(sentence: str, position: int) -> str:
    if _EVALUATION.search(sentence):
        return "evaluation_setting"
    if _MECHANISM.search(sentence):
        return "mechanism"
    if position == 0 or _PROBLEM.search(sentence):
        return "problem"
    return "contribution"


def sentence_claims(text: str) -> list[SentenceClaim]:
    out = []
    for i, (start, end) in enumerate(sentences(text)[:MAX_CLAIMS]):
        sentence = text[start:end]
        out.append(SentenceClaim(sentence, start, end, claim_type(sentence, i),
                                 bm25_tokens(sentence)[:4]))
    return out


def keyword_queries(text: str) -> list[str]:
    queries: list[str] = []
    for start, end in sentences(text):
        terms = list(dict.fromkeys(bm25_tokens(text[start:end])))[:QUERY_TERMS]
        query = " ".join(terms)
        if len(terms) >= 2 and query not in queries:
            queries.append(query)
    return queries[:MAX_QUERIES]


def keyword_domain(text: str) -> tuple[str, float]:
    tokens = set(bm25_tokens(text))
    hits = {label: len(tokens & words) for label, words in DOMAIN_KEYWORDS.items()}
    total = sum(hits.values())
    if not total:
        return "other", 0.0
    label = max(hits, key=lambda k: (hits[k], k))
    return label, round(hits[label] / total, 2)
