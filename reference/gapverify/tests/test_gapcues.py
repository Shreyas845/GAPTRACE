"""Typed gap cues (prototype/gapcues.py), the section rule, and the stricter evidence rule. Offline."""
import pytest

from gapverify.prototype import gapcues
from gapverify.prototype.gapcues import ABSENCE, EXISTING, OWN
from gapverify.retrieval import PooledIndex


def typ(sentence, section="introduction"):
    m = gapcues.match(sentence, section)
    return m["gap_type"] if m else None


@pytest.mark.parametrize("s", [
    "However, no prior work has studied summarization for low-resource languages.",
    "To the best of our knowledge, this is the first dataset of code-switched tweets.",
    "Cross-lingual transfer for sign languages has not been explored.",
    "Whether these gains hold for morphologically rich languages remains unclear.",
    "How to evaluate faithfulness remains an open question.",
    "Dialect robustness has received little attention in the literature.",
    "There is a lack of annotated corpora for Kannada.",
])
def test_absence_cues(s):
    assert typ(s) == ABSENCE


@pytest.mark.parametrize("s", [
    "Existing methods fail to handle long documents such as legal contracts.",
    "Most current approaches ignore the discourse structure of the input.",
    "Previous models assume that the test distribution matches the training one.",
    "Prior work is limited to English news text.",
    "Smith et al. (2020) overlook the effect of tokenization.",
    "State-of-the-art systems struggle with negation.",
])
def test_existing_method_limitation_cues(s):
    assert typ(s, "related_work") == EXISTING


@pytest.mark.parametrize("s", [
    "One limitation of our study is that we only test English.",
    "We leave the extension to multilingual settings for future work.",
    "Future work will explore larger corpora and more languages.",
])
def test_own_limitation_or_future_work_is_its_own_type(s):
    m = gapcues.match(s, "conclusion")
    assert m["gap_type"] == OWN and m["gap_type_guess"] == "not_applicable"
    assert OWN not in gapcues.PRIOR_WORK_TYPES


def test_section_rule_limitation_cues_only_in_allowed_sections():
    s = "Existing methods fail to handle long documents such as legal contracts."
    for sec in ("introduction", "related_work", "discussion", "limitations", "conclusion"):
        assert typ(s, sec) == EXISTING
    for sec in ("method", "experiments", "other", "abstract", "front_matter"):
        assert typ(s, sec) is None                       # method/experiment text never counts


def test_shortformer_false_positive_is_gone():
    s = ("Here, after the first inference pass we ignore all outputs other than the last (§2). "
         "(c) Caching (§5.2) where each subsequence attends to representations of the previous one.")
    for sec in ("other", "method", "introduction", "related_work"):
        assert typ(s, sec) is None                       # no prior-work subject, and/or method text
    assert typ("We ignore punctuation tokens and assume a fixed vocabulary.", "introduction") is None


def test_limitation_of_prior_work_is_not_own_limitation():
    s = "A key limitation of existing approaches is their reliance on parallel data."
    assert typ(s, "introduction") == EXISTING
    assert typ(s, "method") is None


def test_key_phrase_and_query_text_drop_cue_words():
    m = gapcues.match("However, no prior work has studied summarization for low-resource languages.", "introduction")
    assert "summarization" in m["key_phrase"] and "low-resource" in m["key_phrase"]
    assert "prior work" not in m["query_text"]
    m = gapcues.match("Existing methods fail to handle long documents such as legal contracts.", "introduction")
    assert "long documents" in m["key_phrase"]


# ---------- evidence rule ----------
CLAIM = "No prior work has explored summarization of legal contracts."
KEY = "summarization of legal contracts"


def pool(*abstracts):
    filler = [{"citing_id": f"F{i}", "contexts": [], "abstract": f"Filler sentence number {i} about parsing trees."}
              for i in range(120)]
    return [{"citing_id": f"P{i}", "contexts": [], "abstract": a} for i, a in enumerate(abstracts)] + filler


def idx(citers):
    return PooledIndex(citers, stopwords=gapcues.GENERIC_RESEARCH_WORDS)


def test_generic_words_alone_are_not_evidence():
    res = idx(pool("Prior work has explored and studied many models and methods in recent research.")).query(CLAIM, 5, KEY)
    assert res == []


def test_two_content_words_are_evidence():
    res = idx(pool("We summarize contracts with a hierarchical encoder. Contracts summarization is hard.")).query(
        CLAIM, 5, KEY)
    assert res and res[0]["match_rule"] == "content_overlap" and len(res[0]["matched_terms"]) >= 2


def test_one_rare_key_word_is_evidence_but_one_common_word_is_not():
    rare = idx(pool("We release a corpus of annotated contracts for clause extraction."))
    r = rare.query(CLAIM, 5, KEY)
    assert r and r[0]["match_rule"] == "rare_key_term" and r[0]["matched_terms"] == ["contract"]
    # the same single word is not enough once it is common in the pool (> 1% of passages)
    common = pool(*["We release a corpus of annotated contracts for clause extraction."] * 5)
    assert idx(common).query(CLAIM, 5, KEY) == []
    # a single rare word that is NOT in the key phrase is not enough either
    assert idx(pool("We study prior summarization of medical records.")).query(
        CLAIM, 5, "legal contracts") == []
