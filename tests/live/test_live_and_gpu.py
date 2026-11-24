"""Opt-in tests. Excluded by default; run with `uv run pytest -m live` or `-m gpu`.

`live` calls the real scholarly APIs; `gpu` downloads bge-base once and needs CUDA.
"""

import pytest

from core.config import Settings


@pytest.fixture(autouse=True)
def _allow_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    from tests.conftest import _real_connect

    monkeypatch.setattr(socket.socket, "connect", _real_connect)


@pytest.mark.live
def test_openalex_live_search_returns_a_titled_work() -> None:
    from orchestration.services import make_http, make_scholarly_clients

    settings = Settings()
    openalex, _, _ = make_scholarly_clients(settings, make_http(settings, cache=False))
    papers = openalex.search("retrieval-augmented generation", limit=1)
    assert papers and papers[0].title


@pytest.mark.gpu
def test_bge_embeds_on_cuda_with_configured_dimension() -> None:
    import torch

    from orchestration.services import make_embedder

    assert torch.cuda.is_available()
    embedder = make_embedder(Settings())
    vectors = embedder.embed(["retrieval-augmented generation", "inventory control"])
    assert embedder.device == "cuda"
    assert len(vectors) == 2 and len(vectors[0]) == 768
