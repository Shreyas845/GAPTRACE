"""B6 privacy, end to end: every LLM prompt of a whole run that contains the idea's text
(or an E1 claim) is sent as private, and private calls can only reach Groq or a local
model (never Google AI Studio or OpenRouter). Mock run; no network."""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from contracts import RunContext
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, config_hash, get_settings
from core.llm import provider_order
from core.provenance import producer_name, stamp
from orchestration.deps import build_mock_deps
from orchestration.graph import build_graph

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
ALL = ["groq", "cerebras", "google_ai_studio", "openrouter", "ollama"]


class Spy:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[str, str, str | None]] = []

    def structured(self, messages: Any, schema: Any, **kw: Any) -> Any:
        self.calls.append((messages[-1]["content"], kw.get("sensitivity", "public"),
                           kw.get("role")))
        return self.inner.structured(messages, schema, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def test_every_prompt_with_idea_text_is_private_and_never_reaches_google_or_openrouter() -> None:
    settings = get_settings()
    deps = build_mock_deps(settings, PROFILES["fast"], FIXTURES / "papers")
    spy = Spy(deps.llm)
    deps = replace(deps, llm=spy)  # type: ignore[arg-type]
    idea = (FIXTURES / "idea_rag.txt").read_text(encoding="utf-8")
    run = RunContext(as_of_date=date(2026, 12, 1), corpus_snapshot_id=deps.retriever.snapshot_id,
                     config_hash=config_hash(settings),
                     **stamp(run_id=new_run_id(), is_mock=True, producer=producer_name("t", "0")))
    final = build_graph(deps).invoke({"run": run, "idea_text": idea, "records": [run]},
                                     config={"recursion_limit": 50})
    claims = [c.text for c in final["idea"].claims]
    first_sentence = idea.split(".")[0]
    carrying = [(s, r) for content, s, r in spy.calls
                if first_sentence in content or any(c in content for c in claims)]
    names = {r for _s, r in carrying}
    assert carrying and len(spy.calls) > len(carrying)  # public gap prompts exist too
    assert all(s == "private" for s, _r in carrying), carrying
    for role in names | {"bulk"}:
        order = provider_order(role or "bulk", "private", available=ALL)
        assert "google_ai_studio" not in order and "openrouter" not in order
        assert set(order) == {"groq", "ollama"}
