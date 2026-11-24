from pathlib import Path

import pytest

from engines.e2_corpus.index import (
    bm25_tokens,
    load_bm25,
    rrf_fuse,
    save_bm25,
    section_type,
)


def test_rrf_fuses_rankings() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60)
    assert [item for item, _ in fused] == ["b", "a", "d", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_round_trip_and_scores(tmp_path: Path) -> None:
    texts = ["passages compression for readers", "inventory policy with lead times",
             "readers of retrieved passages"]
    path = save_bm25(tmp_path / "bm25.json.gz", "S-test", ["c1", "c2", "c3"],
                     [bm25_tokens(t) for t in texts])
    index = load_bm25(path)
    assert index.chunk_ids == ["c1", "c2", "c3"] and index.snapshot_id == "S-test"
    scores = index.scores("compression of passages")
    assert scores[0] > scores[2] > scores[1] == 0.0


def test_section_types() -> None:
    assert section_type("4 Limitations") == "limitations"
    assert section_type("8 Limitations and Discussion") == "limitations"
    assert section_type("6 Conclusion and Future Work") == "future_work"
    assert section_type("Abstract") == "abstract"
    assert section_type("2.1 Compression Details") == "other"
    assert section_type("3 Experimental Setup") == "experiments"
    assert section_type("citation_context") == "citation_context"
    assert section_type(None) == "other"
