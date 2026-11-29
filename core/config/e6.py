"""E6 and E7 settings (Addendum 6 B1, B2): fixed before any dev idea is run, never tuned on
dev ideas; changing one is a DECISIONS entry."""

from pydantic import BaseModel, ConfigDict


class E6Thresholds(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_candidate_papers: int = 5      # NONE_FOUND_IN_SCOPE needs this many dated candidates
    min_full_text_papers: int = 2      # ... of which this many with full text
    passages_per_claim: int = 12       # passages sent to the anticipation call per claim
    max_items: int = 12                # items the call may return
    # e6-rules-2 (D-183): ANTICIPATED needs the quote's NLI entailment at E5's frozen
    # met_entailment (not fitted to any dev idea) and a second opinion of "full".
    anticipated_entailment: float = 0.80
    max_second_opinions: int = 2       # second-opinion calls per claim (best candidates)


class E7Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_rounds: int = 2                # LLM rounds per idea (the capped loop)
    max_items: int = 25                # items per round
    max_quotes: int = 20               # verified quotes offered as sources
    target_vram_gb: float = 8.0        # RTX A2000 8 GB laptop (Addendum 6 B2)
    target_ram_gb: float = 32.0
