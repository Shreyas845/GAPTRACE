"""Shared base for every contract. See docs/PLAN.md section 4.

Every record carries run_id (where it is run-scoped), created_at, producer
(engine and version) and is_mock.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "1.0"


class BaseContract(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    run_id: str | None = None
    created_at: datetime
    producer: str
    is_mock: bool = False
