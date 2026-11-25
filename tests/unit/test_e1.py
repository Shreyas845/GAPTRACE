"""E1 idea formalization (Addendum 3 Part C)."""

import json
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from core.config import PROFILES, ProviderConfig
from core.llm import LLMCache, LLMClient, QuotaScheduler
from engines.common import EngineContext
from engines.e1_idea import baseline_formalize, formalize_idea
from tests.fakes.openai_server import FakeClock, FakeOpenAIServer, chat_response

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
IDEA = (FIXTURES / "idea_rag.txt").read_text(encoding="utf-8").strip()
CTX = EngineContext(run_id="R-E1TEST", as_of=date(2026, 12, 1), is_mock=False,
                    profile=PROFILES["fast"], corpus_snapshot_id="S-test")


def llm_reply(claims: list[dict[str, Any]]) -> str:
    return json.dumps({
        "domain": "nlp", "domain_confidence": 0.9, "claims": claims,
        "target_problems": ["reader cost"], "search_queries": ["passage compression reader"],
        "constraints": {"data": None, "compute": "single 8 GB GPU", "expertise": None},
        "ambiguity_flags": ["benchmark not named"]})


GOOD_CLAIMS = [
    {"text": "Compress passages", "claim_type": "mechanism", "facets": ["compression"],
     "span": "compress each retrieved passage into a short summary"},
    {"text": "Accuracy stays close", "claim_type": "contribution", "facets": [],
     "span": "I expect accuracy to stay close to the uncompressed reader"},
    {"text": "Cheaper RAG", "claim_type": "problem", "facets": [],
     "span": "make retrieval-augmented question answering cheaper"},
]
INVENTED = {"text": "Uses a 70B model", "claim_type": "mechanism", "facets": [],
            "span": "using a 70B teacher model for distillation"}


def client(tmp_path: Path, *servers: tuple[str, str]) -> LLMClient:
    providers = [ProviderConfig(name=n, base_url=u, model="m", keys=[SecretStr("k")])
                 for n, u in servers]
    return LLMClient(providers, cache=LLMCache(tmp_path / "c"),
                     scheduler=QuotaScheduler(clock=FakeClock()), sleep=lambda s: None)


def test_baseline_makes_one_claim_per_sentence_with_exact_spans() -> None:
    result = baseline_formalize(CTX, IDEA)
    profile = result.profile
    assert result.method == "rule_baseline" and 3 <= len(profile.claims) <= 8
    spans = (profile.constraints or {})["e1"]["claim_spans"]
    for claim in profile.claims:
        start, end = spans[claim.claim_id]
        assert IDEA[start:end] == claim.text
    assert profile.domain_labels[0].label == "nlp"
    assert 1 <= len(result.queries) <= 6 and all(q.strip() for q in result.queries)


def test_llm_claims_are_kept_only_when_their_span_is_in_the_idea(tmp_path: Path) -> None:
    with FakeOpenAIServer(lambda k, b: (200, chat_response(llm_reply(
            [*GOOD_CLAIMS, INVENTED])))) as groq:
        result = formalize_idea(CTX, IDEA, client(tmp_path, ("groq", groq.base_url)))
    assert result.method == "llm" and result.dropped_claims == 1
    profile = result.profile
    assert len(profile.claims) == 3
    e1 = (profile.constraints or {})["e1"]
    for claim in profile.claims:
        start, end = e1["claim_spans"][claim.claim_id]
        assert IDEA[start:end] in IDEA and end > start
    assert set(e1["claim_types"].values()) == {"mechanism", "contribution", "problem"}
    assert result.queries == ["passage compression reader"]
    assert e1["prompt"].startswith("e1_formalize/v1@")
    assert (profile.constraints or {})["compute"] == "single 8 GB GPU"


def test_idea_text_is_never_sent_to_google_ai_studio(tmp_path: Path) -> None:
    def ok(key: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, chat_response(llm_reply(GOOD_CLAIMS))

    with FakeOpenAIServer(ok) as google, FakeOpenAIServer(ok) as groq:
        result = formalize_idea(CTX, IDEA, client(tmp_path, ("google_ai_studio", google.base_url),
                                                  ("groq", groq.base_url)))
    assert result.method == "llm" and google.requests == [] and groq.requests


def test_invalid_llm_output_falls_back_to_the_baseline(tmp_path: Path) -> None:
    with FakeOpenAIServer(lambda k, b: (200, chat_response("not json"))) as groq:
        result = formalize_idea(CTX, IDEA, client(tmp_path, ("groq", groq.base_url)))
    assert result.method == "rule_baseline" and "validation" in (result.llm_failure or "")
    assert len(groq.requests) == 2  # one retry, then dropped


def test_no_llm_uses_the_baseline() -> None:
    result = formalize_idea(CTX, IDEA, None)
    assert result.method == "rule_baseline" and result.llm_failure == "no LLM configured"
