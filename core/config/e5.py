"""E5 thresholds (Addendum 5 V1): fixed before evaluation; their hash is stored with every
verdict. Changing one is a DECISIONS entry."""

from pydantic import BaseModel, ConfigDict


class E5Thresholds(BaseModel):
    model_config = ConfigDict(frozen=True)

    met_entailment: float = 0.80          # V3
    partly_entailment: float = 0.50       # V3
    contradiction: float = 0.80           # V6: stance "contradicts" at or above this
    min_full_text_papers: int = 15        # V4 (fast profile)
    min_passages_per_condition: int = 8   # V4
    min_discovery_sources: int = 2        # V4
    b1_closed: float = 0.80               # baseline B1
    b1_partial: float = 0.50              # baseline B1
    b1_suspect_factor: float = 0.8        # baseline B1
