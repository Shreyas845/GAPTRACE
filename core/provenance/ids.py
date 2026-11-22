"""IDs not covered by docs/PLAN.md section 4.2 (DECISIONS D-058), same scheme."""

import hashlib
import json
import re

from contracts import BaseContract, ConditionAssessment


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def idea_id(text: str) -> str:
    return f"I-{_digest(_norm(text))}"


def claim_id(idea_id_: str, text: str) -> str:
    return f"CL-{_digest(f'{idea_id_}|{_norm(text)}')}"


def query_id(run_id: str, round_: int, text: str) -> str:
    return f"Q-{_digest(f'{run_id}|{round_}|{_norm(text)}')}"


def report_id(run_id: str) -> str:
    return f"RP-{_digest(run_id)}"


def record_hash(record: BaseContract) -> str:
    """SHA-256 over the record's canonical JSON, excluding created_at."""
    data = record.model_dump(mode="json", exclude={"created_at"})
    canonical = json.dumps({"type": type(record).__name__, **data}, sort_keys=True,
                           separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assessment_id(assessment: ConditionAssessment) -> str:
    return f"A-{record_hash(assessment)[:16]}"
