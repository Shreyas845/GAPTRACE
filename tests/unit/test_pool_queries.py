"""Pool query building (D-138): 2-3 key terms per query, at most 3 queries per condition."""

from engines.e2_corpus.pool import condition_queries, key_terms


def test_key_terms_put_qualifiers_first_and_drop_generic_words() -> None:
    terms = key_terms("Reports performance of a LoRA-adapted model where only the MLP layers "
                      "are fine-tuned and compares it to the baseline without adaptation.")
    assert terms[:2] == ["lora-adapted", "mlp"]
    assert "performance" not in terms and "reports" not in terms and "baseline" not in terms


def test_each_condition_gives_at_most_three_queries_of_two_or_three_terms() -> None:
    queries = condition_queries("reports retrieval effectiveness using quantized document "
                                "vectors stored on GPU and compares it to the full-precision "
                                "baseline")
    assert 1 <= len(queries) <= 3
    assert all(2 <= len(q) <= 3 for q in queries)
    assert queries[0][0] == "gpu"  # the qualifier leads
    assert len({tuple(q) for q in queries}) == len(queries)


def test_a_condition_with_one_key_term_gives_one_short_query() -> None:
    assert condition_queries("reports results") == []
    assert condition_queries("reports QLoRA results") == [["qlora"]]
