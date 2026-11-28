"""NLI adapter. Scores are features only, never statuses (CLAUDE.md 2.1 rules 2 and 11)."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from adapters.gpu_gate import gpu_section
from adapters.torch_device import load_cross_encoder, select_device

# Label order published for the cross-encoder/nli-deberta-v3-* models, used only when the
# loaded model does not name its labels itself.
DEFAULT_LABELS = ("contradiction", "entailment", "neutral")


@dataclass(frozen=True)
class NLIScores:
    entailment: float
    neutral: float
    contradiction: float


class NLIModel(Protocol):
    model_id: str
    is_mock: bool

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScores]: ...


def softmax(logits: Sequence[float]) -> list[float]:
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


class CrossEncoderNLI:
    is_mock = False

    def __init__(self, model_id: str, *,
                 loader: Callable[[str, str], Any] = load_cross_encoder,
                 device_selector: Callable[[], str] = select_device) -> None:
        self.model_id = model_id
        self._loader = loader
        self._device_selector = device_selector
        self._model: Any = None
        self.device = "cpu"
        self._labels: tuple[str, ...] = DEFAULT_LABELS

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            self.device = self._device_selector()
            self._model = self._loader(self.model_id, self.device)
            id2label = getattr(getattr(self._model, "config", None), "id2label", None) or {}
            names = tuple(str(id2label[i]).lower() for i in sorted(id2label))
            if sorted(names) == sorted(DEFAULT_LABELS):
                self._labels = names
        return self._model

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScores]:
        if not pairs:
            return []
        model = self._ensure_loaded()
        with gpu_section(self.device, "nli"):
            outputs = model.predict(list(pairs))
        results = []
        for row in outputs:
            probs = dict(zip(self._labels, softmax([float(x) for x in row]), strict=True))
            results.append(NLIScores(probs["entailment"], probs["neutral"],
                                     probs["contradiction"]))
        return results


__all__ = ["CrossEncoderNLI", "NLIModel", "NLIScores", "softmax"]
