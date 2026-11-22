"""Offline mock LLM provider. Every result it returns is flagged is_mock=True."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

Messages = Sequence[dict[str, str]]
Responder = Callable[[Messages], Any]

MOCK_PROVIDER = "mock"
MOCK_MODEL = "mock-llm-0"


class MockLLM:
    def __init__(self, responders: dict[type[BaseModel], Responder]) -> None:
        self.responders = dict(responders)

    def respond(self, messages: Messages, schema: type[BaseModel]) -> BaseModel:
        if schema not in self.responders:
            raise KeyError(f"MockLLM has no responder for {schema.__name__}")
        return schema.model_validate(self.responders[schema](messages))
