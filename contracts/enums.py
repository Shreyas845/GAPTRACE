"""Frozen vocabularies. See docs/PLAN.md section 2.3 and docs/DECISIONS.md D-015..D-025.

Exact spellings only; do not add, rename or remove a value without a
docs/DECISIONS.md entry and a contracts schema_version bump.
"""

from enum import Enum


class GapStatus(str, Enum):
    OPEN = "OPEN"
    PARTIALLY_ADDRESSED = "PARTIALLY_ADDRESSED"
    CLOSED = "CLOSED"
    UNDETERMINED = "UNDETERMINED"


class ConditionState(str, Enum):
    UNMET = "UNMET"
    PARTLY_MET = "PARTLY_MET"
    MET = "MET"
    UNDETERMINED = "UNDETERMINED"


class ConditionReview(str, Enum):
    DRAFT = "DRAFT"
    VALIDATED = "VALIDATED"
    REJECTED = "REJECTED"
    FROZEN = "FROZEN"


class EvidenceStrength(str, Enum):
    DEMONSTRATED = "DEMONSTRATED"
    CLAIMED = "CLAIMED"
    PROPOSED = "PROPOSED"


class EvidenceAdequacy(str, Enum):
    STRONG = "STRONG"
    MODERATE = "MODERATE"
    WEAK = "WEAK"
    INSUFFICIENT = "INSUFFICIENT"


class Anticipation(str, Enum):
    ANTICIPATED = "ANTICIPATED"
    PARTIALLY_ANTICIPATED = "PARTIALLY_ANTICIPATED"
    NONE_FOUND_IN_SCOPE = "NONE_FOUND_IN_SCOPE"


class GapAlignment(str, Enum):
    DIRECT = "DIRECT"
    ENABLING = "ENABLING"
    NONE_FOUND = "NONE_FOUND"


class GapOutcome(str, Enum):
    GROUNDED = "GROUNDED"
    TARGETS_ADDRESSED_PROBLEM = "TARGETS_ADDRESSED_PROBLEM"
    UNANCHORED = "UNANCHORED"


class PaperRole(str, Enum):
    COMPETITOR = "COMPETITOR"
    GAP_SOURCE = "GAP_SOURCE"
    CLOSURE_CANDIDATE = "CLOSURE_CANDIDATE"


class CitationRelation(str, Enum):
    """Evidence feature only, never a status (docs/DECISIONS.md D-003, D-024)."""

    SUPPORT = "SUPPORT"
    EXTEND = "EXTEND"
    QUALIFY = "QUALIFY"
    REFUTE = "REFUTE"
    BACKGROUND = "BACKGROUND"


class EvidenceType(str, Enum):
    """See docs/PLAN.md section 4.1, the note under the contracts table."""

    CONTRIBUTION = "CONTRIBUTION"
    METHOD = "METHOD"
    DATASET = "DATASET"
    SETTING = "SETTING"
    RESULT = "RESULT"
    LIMITATION = "LIMITATION"
    FUTURE_WORK = "FUTURE_WORK"
    GAP_EXPLICIT = "GAP_EXPLICIT"
    GAP_IMPLICIT = "GAP_IMPLICIT"


class RetrievalChannel(str, Enum):
    """See docs/PLAN.md section 4.1, the RetrievalHit row."""

    CITATION = "citation"
    LEXICAL = "lexical"
    DENSE = "dense"
    HYBRID = "hybrid"
    EXPANSION = "expansion"
