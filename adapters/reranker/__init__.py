"""Reranker adapter (cross-encoder/ms-marco-MiniLM-L-6-v2 by default, DECISIONS D-035)."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol

from adapters.torch_device import load_cross_encoder, select_device


class Reranker(Protocol):
    model_id: str
    is_mock: bool

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    is_mock = False

    def __init__(self, model_id: str, *,
                 loader: Callable[[str, str], Any] = load_cross_encoder,
                 device_selector: Callable[[], str] = select_device) -> None:
        self.model_id = model_id
        self._loader = loader
        self._device_selector = device_selector
        self._model: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            self._model = self._loader(self.model_id, self._device_selector())
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]


__all__ = ["CrossEncoderReranker", "Reranker"]
