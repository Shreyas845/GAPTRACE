"""Idea-mode guards and fixes (docs/DOMAIN_EXPANSION_LOG.md, Phase 4); no network."""

from __future__ import annotations

from typing import Any

import pytest

from adapters.scholarly import ScholarlyPaper
from engines.e2_corpus.dedup import dedup, has_paper_id
from engines.e5_verify.conditions import ConditionDraft, validate_drafts
from engines.e5_verify.formation import specificity


# (a) "paper_id requires doi, arxiv_id, or (title and year)": a provider search result with no
# DOI, no arXiv ID and no year reached dedup in closure-pool building and raised there, which
# left the whole gap INCOMPLETE. The pool now drops only such records.
def test_a_record_without_doi_arxiv_or_year_has_no_paper_id() -> None:
    bad = ScholarlyPaper(source_key="s2:x", provider="semantic_scholar", s2_id="x",
                         title="A citing paper with no year")
    good = ScholarlyPaper(source_key="oa:y", provider="openalex", openalex_id="y",
                          title="A dated paper", year=2024)
    merged = dedup([bad, good])
    assert sorted(has_paper_id(c) for c in merged) == [False, True]
    no_id = next(c for c in merged if not has_paper_id(c))
    with pytest.raises(ValueError, match="paper_id requires"):
        _ = no_id.paper_id  # the original failure
    assert all(c.paper_id for c in merged if has_paper_id(c))


def test_the_pool_drops_records_without_a_paper_id() -> None:
    import inspect

    from engines.e2_corpus import pool

    src = inspect.getsource(pool)
    assert "has_paper_id(c) and c.paper_id != req.source.paper_id" in src


# (b) Invented thresholds: on the idea path conditions are grounded (V11), so a number that is
# in neither the gap quote nor the source text rejects the draft.
def test_a_condition_with_an_invented_threshold_is_rejected() -> None:
    quote = "Microwave radiometry has not been validated on dense breast tissue."
    source = "We measured brightness temperature in 40 volunteers with a 1.5 GHz radiometer."
    drafts = [ConditionDraft(text="A study reports sensitivity above 30% on dense breast "
                                  "tissue with microwave radiometry."),
              ConditionDraft(text="A study validates microwave radiometry on dense breast "
                                  "tissue in a clinical cohort.")]
    reviews = validate_drafts(drafts, quote, grounding_text=f"{quote} {source}")
    assert reviews[0].state == "REJECTED"
    assert reviews[0].reasons == ["ungrounded_qualifier:30%"]
    assert reviews[1].state == "VALIDATED"
    # a number that does occur in the source is allowed
    ok = validate_drafts([ConditionDraft(text="A study with at least 40 volunteers validates "
                                              "radiometry on dense breast tissue.")],
                         quote, grounding_text=f"{quote} {source}")
    assert ok[0].state == "VALIDATED"


def test_the_idea_path_passes_the_source_text_to_condition_forming() -> None:
    import inspect

    from orchestration import graph

    src = inspect.getsource(graph.build_graph)
    assert "source_text=source_text" in src and "if deps.idea_mode" in src


# (c) Generic survey sentences are not gaps; each rejection has a reason.
@pytest.mark.parametrize("text", [
    "More research is needed in this area.",
    "Future work should explore these directions further.",
    "There remain many open challenges in this field.",
    "However, existing methods remain limited.",
    "Our approach achieves strong results on ImageNet.",
])
def test_generic_sentences_are_rejected(text: str) -> None:
    result = specificity.check(text)
    assert not result.kept and result.reason


@pytest.mark.parametrize("text", [
    "Retrieval-augmented models still fail to attribute answers on multi-hop QA.",
    "Microwave radiometry has not yet been validated on dense breast tissue in clinical trials.",
    "Federated learning on non-IID ECG data degrades accuracy of arrhythmia classifiers.",
    "Little is known about adversarial robustness of graph-based intrusion detectors.",
])
def test_specific_limitations_are_kept(text: str) -> None:
    assert specificity.check(text).kept


def test_filter_texts_logs_each_rejection() -> None:
    kept, rejected = specificity.filter_texts([
        ("E-1", "More research is needed in this area."),
        ("E-2", "LLM calibration remains poor under distribution shift.")])
    assert kept == {"E-2"}
    assert [r["id"] for r in rejected] == ["E-1"] and rejected[0]["reason"]


# Robustness found in the step 4 run: a trickling PDF server and two processes sharing the
# HTTP cache (WinError 32 on the shared temporary file name).
def test_a_trickling_download_is_abandoned(tmp_path: Any) -> None:
    import time

    import httpx

    from adapters.http_client import CachedHttp, HttpError

    def slow() -> Any:
        for _ in range(50):
            time.sleep(0.02)
            yield b"%PDF"

    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=slow())))
    http = CachedHttp(tmp_path, client=client, max_download_seconds=0.1, max_retries=0,
                      sleep=lambda s: None)
    with pytest.raises(HttpError, match="abandoned"):
        http.get_bytes("https://slow.example.org/a.pdf")
    fast = CachedHttp(tmp_path, client=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"%PDF-1.4"))), max_retries=0)
    assert fast.get_bytes("https://fast.example.org/a.pdf").content == b"%PDF-1.4"


def test_cache_writes_use_a_private_temp_name_and_bad_reads_are_misses(tmp_path: Any) -> None:
    from adapters.http_client import CachedHttp

    http = CachedHttp(tmp_path)
    http._cache_put("abcdef", {"body": 1})
    assert http._cache_get("abcdef") == {"body": 1}
    assert not list(tmp_path.rglob("*.tmp"))
    http._path("abcdef").write_text("{not json", encoding="utf-8")
    assert http._cache_get("abcdef") is None


def test_feasibility_text_names_the_paper_instead_of_the_quote_alias() -> None:
    from types import SimpleNamespace

    from engines.e7_feasibility import name_sources

    alias = {"q11": SimpleNamespace(paper_id="P-1"), "q2": SimpleNamespace(paper_id="P-2")}
    titles = {"P-1": "Microwave radiometry for breast screening"}
    out = name_sources("The study q11 achieved an AUC of 0.8; q2 and q99 also.", alias,  # type: ignore[arg-type]
                       titles)
    assert out == ('The paper "Microwave radiometry for breast screening" achieved an AUC of '
                   "0.8; q2 and q99 also.")


def test_a_gzip_encoded_download_is_decoded_once(tmp_path: Any) -> None:
    import gzip

    import httpx

    from adapters.http_client import CachedHttp

    body = b"%PDF-1.4 compressed in transit"
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, content=gzip.compress(body),
        headers={"Content-Encoding": "gzip", "Content-Type": "application/pdf"})))
    http = CachedHttp(tmp_path, client=client, max_retries=0)
    assert http.get_bytes("https://gz.example.org/a.pdf").content == body


@pytest.mark.parametrize("text", [
    "There are several potential variations of the proposed network architecture that can be "
    "investigated and validated as a future work.",
    "More extensive cancer image datasets are needed to avoid overfitting/underfitting.",
    "Further research is needed to validate the proposed scoring approach in practice.",
])
def test_open_ended_future_work_is_not_a_gap(text: str) -> None:
    from engines.e5_verify.formation.specificity import check

    result = check(text)
    assert not result.kept and result.reason.startswith("open-ended future work")


def test_open_ended_future_work_naming_something_concrete_is_kept() -> None:
    from engines.e5_verify.formation.specificity import check

    assert check("We leave further investigation to future work: a distribution shift between "
                 "BCDR and INbreast in contrast and lesion size remains unexplored.").kept


def test_citation_markers_do_not_ground_a_number() -> None:
    from engines.e5_verify.conditions import ungrounded_qualifiers
    from orchestration.graph import _CITATION_MARKER

    source = "Differential privacy [1] protects GAN training [3, 7-9]."
    assert ungrounded_qualifiers("trains a GAN with epsilon <= 1", source) == []
    assert ungrounded_qualifiers("trains a GAN with epsilon <= 1",
                                 _CITATION_MARKER.sub(" ", source)) == ["1"]
