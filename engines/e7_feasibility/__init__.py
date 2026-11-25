"""E7 feasibility (stub, advisory only). Real LLM-based ratings arrive in Phase 5."""

from contracts import FeasibilityProfile, IdeaProfile
from engines.common import EngineContext

ENGINE = "e7_feasibility"
VERSION = "0.1.0-stub"
DIMENSIONS = ("data", "compute", "infrastructure", "expertise", "complexity", "experiments")


def assess_feasibility(ctx: EngineContext, idea: IdeaProfile) -> list[FeasibilityProfile]:
    return [FeasibilityProfile(
        claim_id=claim.claim_id,
        ratings={d: {"rating": "not_assessed",
                     "rationale": "Phase 1 stub: no feasibility assessment was performed."}
                 for d in DIMENSIONS},
        evidence_ids=[], **ctx.prov(ENGINE, VERSION, stub=True)) for claim in idea.claims]
