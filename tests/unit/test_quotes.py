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
    # case is forgiven since D-137 (small caps), but flagged: see the case-folding tests
    assert locate_quote(TEXT, "   ") is None


def test_hint_prefers_the_occurrence_inside_the_window() -> None:
    text = "future work. Then later: future work."
    start, _ = locate_quote(text, "future work.", hint=(13, len(text))) or (0, 0)
    assert start == text.rindex("future work.")


# --- D3 (Addendum 4): typography-tolerant matching, exact canonical slice stored ---------

PDF = ("LoRA can be combined with other eﬃcient adapta‑tion methods, potentially "
       "providing orthogonal improvement. The rank‐deﬁciency of ∆W is "
       "a source of inspira­tion – for future work.")


def test_ligatures_and_non_breaking_hyphens_match_and_the_canonical_slice_is_returned() -> None:
    quote = "LoRA can be combined with other efficient adapta-tion methods"
    found = locate_quote(PDF, quote)
    assert found is not None
    start, end = found
    assert PDF[start:end] == "LoRA can be combined with other eﬃcient adapta‑tion methods"
    assert PDF[start:end] != quote  # the stored text is the canonical slice, not the LLM's


def test_dash_variants_soft_hyphens_and_nfkc_symbols_are_normalised() -> None:
    found = locate_quote(PDF, "The rank-deficiency of ∆W is a source of inspiration - "
                              "for future work.")
    assert found is not None
    start, end = found
    assert PDF[start:end].startswith("The rank‐deﬁciency")
    assert PDF[start:end].endswith("for future work.")


def test_truncated_tails_paraphrases_and_case_still_fail() -> None:
    assert locate_quote(PDF, "LoRA can be combined with other efficient adaptation methods, "
                             "giving orthogonal gains.") is None
    assert locate_quote(PDF, "lora may be combined with other efficient") is None
    assert locate_quote(PDF, "LoRA may be combined with other efficient adapta-tion methods") \
        is None


def test_a_quote_ending_inside_a_ligature_covers_the_whole_ligature() -> None:
    start, end = locate_quote(PDF, "other ef") or (0, 0)
    assert PDF[start:end] == "other eﬃ"


# Line-break hyphenation is a soft hyphen made visible (D3 interpretation, D-126).
TWO_COLUMN = ("degrades when models must access and\nuse information in the middle of their "
              "input con-\ntext (sec 2.3). We apply self-\nattention to every in-\nput.")


def test_a_line_break_hyphen_can_be_dropped_and_the_canonical_slice_is_kept() -> None:
    found = locate_quote(TWO_COLUMN, "use information in the middle of their input context")
    assert found is not None
    start, end = found
    assert TWO_COLUMN[start:end] == "use information in the middle of their input con-\ntext"


def test_a_real_compound_split_at_a_line_break_still_matches_with_its_hyphen() -> None:
    start, end = locate_quote(TWO_COLUMN, "We apply self-attention to every input.") or (0, 0)
    assert TWO_COLUMN[start:end] == "We apply self-\nattention to every in-\nput."


def test_a_hyphen_inside_a_line_is_never_dropped() -> None:
    assert locate_quote("a self-attention layer", "a selfattention layer") is None


# --- Approved amendments (D-137): symmetric line-break hyphens; case folding -------------

from engines.e4_evidence.quotes import locate_quote_match  # noqa: E402


def test_a_line_break_hyphen_in_the_quote_is_removable_too() -> None:
    """D-126 approved symmetrically: a quote copied from a PDF may carry "con-" + newline."""
    canonical = "use information in the middle of their input context (sec 2.3)."
    found = locate_quote(canonical, "the middle of their input con-\ntext")
    assert found is not None
    assert canonical[found[0]:found[1]] == "the middle of their input context"


def test_case_folding_matches_small_caps_and_flags_the_match() -> None:
    canonical = "we did not establish\nthat QLORA can match full 16-bit finetuning performance."
    match = locate_quote_match(canonical, "that QLoRA can match full 16-bit finetuning")
    assert match is not None and match.case_folded
    assert canonical[match.start:match.end] == "that QLORA can match full 16-bit finetuning"


def test_an_exact_case_match_is_preferred_and_not_flagged() -> None:
    canonical = "QLORA is small caps here. QLoRA is exact here."
    match = locate_quote_match(canonical, "QLoRA is")
    assert match is not None and not match.case_folded
    assert match.start == canonical.index("QLoRA is")


def test_case_folding_still_rejects_edited_words() -> None:
    assert locate_quote_match("THAT QLORA CAN MATCH", "that qlora may match") is None
