import math
import sys
from typing import Any

import pytest

from adapters.embedder import SentenceTransformerEmbedder
from adapters.mocks import MockEmbedder, MockNLI, MockReranker
from adapters.nli import CrossEncoderNLI
from adapters.reranker import CrossEncoderReranker
from adapters.torch_device import select_device


class FakeCrossEncoder:
    def __init__(self, outputs: list[list[float]] | list[float],
                 id2label: dict[int, str] | None = None) -> None:
        self.outputs = outputs
        self.calls = 0
        self.config = type("Config", (), {"id2label": id2label or {}})()

    def predict(self, pairs: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.outputs


class FakeSentenceTransformer:
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]


def test_select_device_prefers_cuda_when_available() -> None:
    assert select_device(lambda: True) == "cuda"
    assert select_device(lambda: False) == "cpu"


def test_real_adapters_do_not_load_on_construction() -> None:
    loads: list[str] = []

    def loader(model_id: str, device: str) -> Any:
        loads.append(model_id)
        return FakeCrossEncoder([[0.0, 0.0, 0.0]])

    nli = CrossEncoderNLI("cross-encoder/nli-deberta-v3-small", loader=loader)
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", loader=loader)
    embedder = SentenceTransformerEmbedder("BAAI/bge-base-en-v1.5", dim=768,
                                           loader=lambda m, d: FakeSentenceTransformer(768))
    assert loads == []
    assert not nli.loaded and not reranker.loaded and not embedder.loaded
    assert "sentence_transformers" not in sys.modules


def test_nli_loads_once_on_gpu_and_maps_labels() -> None:
    seen: list[tuple[str, str]] = []
    fake = FakeCrossEncoder([[0.0, 2.0, 1.0]])

    def loader(model_id: str, device: str) -> Any:
        seen.append((model_id, device))
        return fake

    nli = CrossEncoderNLI("cross-encoder/nli-deberta-v3-small", loader=loader,
                          device_selector=lambda: "cuda")
    first = nli.predict([("premise", "hypothesis")])[0]
    nli.predict([("premise", "hypothesis")])
    assert seen == [("cross-encoder/nli-deberta-v3-small", "cuda")]
    expected = math.exp(2.0) / (math.exp(0.0) + math.exp(2.0) + math.exp(1.0))
    assert first.entailment == pytest.approx(expected)
    assert first.entailment + first.neutral + first.contradiction == pytest.approx(1.0)


def test_nli_uses_model_label_names_when_present() -> None:
    fake = FakeCrossEncoder([[5.0, 0.0, 0.0]],
                            id2label={0: "entailment", 1: "neutral", 2: "contradiction"})
    nli = CrossEncoderNLI("m", loader=lambda m, d: fake, device_selector=lambda: "cpu")
    assert nli.predict([("p", "h")])[0].entailment > 0.9


def test_embedder_checks_dimension_against_config() -> None:
    embedder = SentenceTransformerEmbedder("m", dim=768,
                                           loader=lambda m, d: FakeSentenceTransformer(384),
                                           device_selector=lambda: "cpu")
    with pytest.raises(ValueError, match="dimension"):
        embedder.embed(["text"])


def test_reranker_returns_one_score_per_passage() -> None:
    reranker = CrossEncoderReranker("m", loader=lambda m, d: FakeCrossEncoder([0.3, 0.9]),
                                    device_selector=lambda: "cpu")
    assert reranker.score("query", ["a", "b"]) == [0.3, 0.9]


def test_mocks_are_deterministic_shaped_and_flagged() -> None:
    nli, emb, rr = MockNLI(), MockEmbedder(dim=768), MockReranker()
    assert nli.is_mock and emb.is_mock and rr.is_mock
    scores = nli.predict([("caching reduces latency", "latency is reduced")])
    assert scores == nli.predict([("caching reduces latency", "latency is reduced")])
    total = scores[0].entailment + scores[0].neutral + scores[0].contradiction
    assert total == pytest.approx(1.0)
    vectors = emb.embed(["alpha", "beta"])
    assert len(vectors) == 2 and all(len(v) == 768 for v in vectors)
    assert vectors == emb.embed(["alpha", "beta"])
    assert math.sqrt(sum(x * x for x in vectors[0])) == pytest.approx(1.0)
    ranked = rr.score("retrieval compression", ["retrieval compression works", "unrelated"])
    assert ranked[0] > ranked[1]
