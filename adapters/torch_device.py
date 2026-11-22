"""GPU when CUDA is available, else CPU (docs/PLAN_ADDENDUM_1.md A1)."""

from collections.abc import Callable
from typing import Any

ML_EXTRA_HINT = "Install the model libraries with: uv sync --extra ml"


def select_device(cuda_available: Callable[[], bool] | None = None) -> str:
    if cuda_available is None:
        try:
            import torch
        except ImportError:
            return "cpu"
        cuda_available = torch.cuda.is_available
    return "cuda" if cuda_available() else "cpu"


def load_cross_encoder(model_id: str, device: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(ML_EXTRA_HINT) from exc
    return CrossEncoder(model_id, device=device)


def load_sentence_transformer(model_id: str, device: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(ML_EXTRA_HINT) from exc
    return SentenceTransformer(model_id, device=device)
