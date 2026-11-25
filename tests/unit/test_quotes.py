from engines.e4_evidence.quotes import locate_quote

TEXT = "Our reader processes all passages\nat full length.  We leave compression\nto future work."


def test_exact_quote_is_located_with_offsets() -> None:
    start, end = locate_quote(TEXT, "We leave compression") or (0, 0)
    assert TEXT[start:end] == "We leave compression"


def test_whitespace_differences_are_tolerated_and_offsets_cover_the_original() -> None:
    found = locate_quote(TEXT, "We leave compression to future work.")
    assert found is not None
    start, end = found
    assert TEXT[start:end] == "We leave compression\nto future work."


def test_any_other_difference_is_not_found() -> None:
    assert locate_quote(TEXT, "We leave passage compression to future work.") is None
    assert locate_quote(TEXT, "we leave compression") is None  # case matters
    assert locate_quote(TEXT, "   ") is None


def test_hint_prefers_the_occurrence_inside_the_window() -> None:
    text = "future work. Then later: future work."
    start, _ = locate_quote(text, "future work.", hint=(13, len(text))) or (0, 0)
    assert start == text.rindex("future work.")
