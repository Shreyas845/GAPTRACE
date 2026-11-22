"""E1 idea formalization (stub). The LLM call goes through core.llm; in Phase 1 the
client runs on its mock provider. The real prompt and validation arrive in Phase 3."""

from pydantic import BaseModel, Field

from contracts import IdeaProfile
from core.llm import LLMClient
from core.provenance import claim_id, idea_id
from engines.common import EngineContext

ENGINE = "e1_idea"
VERSION = "0.1.0-stub"
PROMPT_VERSION = "e1-formalize-0.1-stub"
SCHEMA_VERSION = "e1-idea-draft-0.1"

SYSTEM_PROMPT = ("Turn the research idea into contribution claims with technical facets, "
                 "target problems, domain labels with confidence, and ambiguity flags.")


class ClaimDraft(BaseModel):
    text: str
    facets: list[str] = Field(default_factory=list)


class DomainLabelDraft(BaseModel):
    label: str
    confidence: float


class IdeaDraft(BaseModel):
    claims: list[ClaimDraft]
    target_problems: list[str]
    domain_labels: list[DomainLabelDraft]
    ambiguity_flags: list[str] = Field(default_factory=list)


def formalize_idea(ctx: EngineContext, text: str, llm: LLMClient) -> IdeaProfile:
    result = llm.structured(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        IdeaDraft, schema_version=SCHEMA_VERSION, temperature=ctx.profile.extraction_temperature)
    draft = result.value
    iid = idea_id(text)
    return IdeaProfile(
        idea_id=iid, text=text, constraints=None,
        claims=[{"claim_id": claim_id(iid, c.text), "text": c.text, "facets": c.facets}
                for c in draft.claims],
        target_problems=draft.target_problems,
        domain_labels=[d.model_dump() for d in draft.domain_labels],
        ambiguity_flags=draft.ambiguity_flags,
        **ctx.prov(ENGINE, VERSION) | {"is_mock": ctx.is_mock or result.is_mock})
