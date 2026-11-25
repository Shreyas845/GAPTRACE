"""E3 snapshot landscape: descriptive numbers only, computed by hand on tiny inputs."""

import math

from engines.e3_landscape.snapshot import (
    LABEL,
    LandscapePaper,
    citation_distribution,
    describe_snapshot,
    tokens,
    top_tfidf_terms,
)


def paper(pid: str, year: int | None, providers: set[str], oa: bool, cites: int | None,
          text: str) -> LandscapePaper:
    return LandscapePaper(pid, year, frozenset(providers), oa, cites, text)


def test_tokens_drop_stopwords_and_short_words() -> None:
    assert tokens("We use a Retrieval-Augmented model for QA in 2024.") == [
        "retrieval-augmented"]


def test_tfidf_needs_two_documents_and_ranks_by_summed_weight() -> None:
    texts = ["inventory forecasting inventory", "inventory routing", "routing vehicles"]
    terms = top_tfidf_terms(texts, k=5)
    names = [t["term"] for t in terms]
    assert set(names) == {"inventory", "routing"}  # forecasting and vehicles are in 1 doc
    doc_counts = {t["term"]: t["documents"] for t in terms}
    assert doc_counts == {"inventory": 2, "routing": 2}
    # hand check for "inventory" in doc 1: tf 2, idf ln(4/3)+1; forecasting tf 1, idf ln(4/2)+1
    inv, fc = 2 * (math.log(4 / 3) + 1), math.log(2) + 1
    expected_doc1 = inv / math.sqrt(inv**2 + fc**2)
    assert terms[0]["term"] == "inventory"
    assert terms[0]["tfidf_sum"] > expected_doc1 - 1e-4


def test_citation_distribution_buckets_and_quantiles() -> None:
    dist = citation_distribution([0, 5, 50, 500, 5000, None])
    assert dist["buckets"] == {"0": 1, "1-9": 1, "10-99": 1, "100-999": 1, "1000+": 1}
    assert dist["papers_without_count"] == 1
    assert dist["quantiles"]["median"] == 50.0
    assert dist["quantiles"]["max"] == 5000.0


def test_describe_snapshot_is_labelled_descriptive_and_has_no_scores() -> None:
    papers = [paper("a", 2021, {"openalex"}, True, 10, "graph neural networks for routing"),
              paper("b", 2021, {"openalex", "semantic_scholar"}, False, None,
                    "graph neural networks for demand"),
              paper("c", None, set(), False, 3, "routing demand")]
    out = describe_snapshot(papers, snapshot_id="S-x")
    assert out["label"] == LABEL and "DESCRIPTIVE ONLY" in out["label"]
    assert out["papers_per_year"] == {"2021": 2, "unknown": 1}
    assert out["source_mix"] == {"openalex": 1, "openalex+semantic_scholar": 1, "unknown": 1}
    assert out["open_access"]["papers"] == 1
    assert out["open_access"]["share"] == round(1 / 3, 4)
    flat = repr(out).lower()
    for banned in ("novel", "score\"", "rank\"", "promising"):
        assert banned not in flat


def test_empty_snapshot_does_not_divide_by_zero() -> None:
    out = describe_snapshot([])
    assert out["papers"] == 0 and out["open_access"]["share"] is None
    assert out["top_terms_tfidf"] == []
