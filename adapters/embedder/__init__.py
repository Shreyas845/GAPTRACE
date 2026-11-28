"""Embedding adapter (BAAI/bge-base-en-v1.5 by default, DECISIONS D-033)."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol

from adapters.gpu_gate import gpu_section
from adapters.torch_device import load_sentence_transformer, select_device


class Embedder(Protocol):
    model_id: str
    dim: int
    is_mock: bool

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    is_mock = False

    def __init__(self, model_id: str, *, dim: int, batch_size: int = 64,
                 loader: Callable[[str, str], Any] = load_sentence_transformer,
                 device_selector: Callable[[], str] = select_device) -> None:
        self.model_id = model_id
        self.dim = dim
        self.batch_size = batch_size
        self.device: str | None = None
        self._loader = loader
        self._device_selector = device_selector
        self._model: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            self.device = self._device_selector()
            self._model = self._loader(self.model_id, self.device)
        with gpu_section(self.device or "cpu", "embed"):
            raw = self._model.encode(list(texts), normalize_embeddings=True,
                                     batch_size=self.batch_size, show_progress_bar=False)
        vectors = [[float(x) for x in row] for row in raw]
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(f"{self.model_id} returned dimension {len(vectors[0])}, "
                             f"config expects {self.dim}")
        return vectors


__all__ = ["Embedder", "SentenceTransformerEmbedder"]
