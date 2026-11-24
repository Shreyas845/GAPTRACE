from datetime import date

from adapters.scholarly import ScholarlyPaper
from contracts.ids import paper_id
from engines.e2_corpus.dedup import dedup


def paper(key: str, title: str, authors: list[str], year: int, **kw: object) -> ScholarlyPaper:
    provider = key.split(":")[0]
    return ScholarlyPaper(source_key=key, provider=provider, title=title, authors=authors,
                          year=year, published_date=kw.pop("published_date", date(year, 6, 1)),
                          **kw)


def test_same_doi_merges_across_providers_and_keeps_counts_separate() -> None:
    a = paper("openalex:W1", "Readers", ["Ada Fixture"], 2020, doi="10.0000/x.1",
              openalex_id="W1", citation_counts={"openalex": 12})
    b = paper("semantic_scholar:s1", "Readers", ["Ada Fixture"], 2020, doi="10.0000/x.1",
              s2_id="s1", citation_counts={"semantic_scholar": 15}, abstract="Abstract text.")
    (merged,) = dedup([a, b])
    assert merged.openalex_id == "W1" and merged.s2_id == "s1"
    assert merged.citation_counts == {"openalex": 12, "semantic_scholar": 15}
    assert merged.abstract == "Abstract text."
    assert merged.paper_id == paper_id(doi="10.0000/x.1")


def test_shared_provider_id_merges() -> None:
    a = paper("openalex:W1", "Readers", ["Ada Fixture"], 2020, arxiv_id="2005.00001")
    b = paper("semantic_scholar:s1", "Readers v2 title drift", ["Ada Fixture"], 2020,
              arxiv_id="2005.00001")
    assert len(dedup([a, b])) == 1


def test_exact_title_with_shared_author_and_year_merges() -> None:
    a = paper("openalex:W1", "Fixture Readers at Scale", ["Ada Fixture", "Bo Testcase"], 2020)
    b = paper("semantic_scholar:s1", "Fixture readers at scale!", ["A. Fixture"], 2021)
    assert len(dedup([a, b])) == 1


def test_fuzzy_title_verified_by_author_and_year_merges() -> None:
    a = paper("openalex:W1", "Compressing retrieved passages for efficient readers",
              ["Cy Placeholder"], 2021)
    b = paper("semantic_scholar:s1", "Compressing retrieved passage for efficient reader",
              ["Cy Placeholder", "Di Sample"], 2021)
    assert len(dedup([a, b])) == 1


def test_fuzzy_or_exact_title_alone_never_merges() -> None:
    a = paper("openalex:W1", "Fixture study of retrieval-augmented readers", ["Ada Fixture"], 2020)
    b = paper("semantic_scholar:s1", "Fixture study of retrieval augmented readers",
              ["Zed Unrelated"], 2020)
    assert len(dedup([a, b])) == 2


def test_title_and_author_match_but_distant_year_does_not_merge() -> None:
    a = paper("openalex:W1", "Fixture readers at scale", ["Ada Fixture"], 2018)
    b = paper("semantic_scholar:s1", "Fixture readers at scale", ["Ada Fixture"], 2022)
    assert len(dedup([a, b])) == 2


def test_preprint_and_journal_versions_are_linked_not_merged() -> None:
    journal = paper("openalex:W2", "Fixture compression of retrieved passages",
                    ["Cy Placeholder", "Di Sample"], 2021, doi="10.0000/fixture.journal.002",
                    publication_status="published", published_date=date(2021, 3, 15))
    preprint = paper("semantic_scholar:s2", "Fixture compression of retrieved passages",
                     ["Cy Placeholder", "Di Sample"], 2021, arxiv_id="2103.00002",
                     publication_status="preprint", published_date=date(2021, 2, 1))
    papers = {p.publication_status: p for p in dedup([journal, preprint])}
    assert set(papers) == {"published", "preprint"}
    assert papers["published"].version_links == ["https://arxiv.org/abs/2103.00002"]
    assert papers["preprint"].version_links == ["https://doi.org/10.0000/fixture.journal.002"]


def test_conflicting_dois_are_linked_not_merged() -> None:
    a = paper("openalex:W1", "Same title", ["Ada Fixture"], 2021, doi="10.0000/conf.1",
              publication_status="published")
    b = paper("openalex:W2", "Same title", ["Ada Fixture"], 2021, doi="10.0000/journal.9",
              publication_status="published")
    merged = dedup([a, b])
    assert len(merged) == 2
    assert all(len(p.version_links) == 1 for p in merged)


def test_retraction_from_any_provider_and_earliest_date() -> None:
    a = paper("openalex:W3", "Retracted fixture", ["Ed Mockingbird"], 2021, doi="10.0000/r.3",
              is_retracted=False, published_date=date(2021, 6, 1))
    b = paper("crossref:10.0000/r.3", "Retracted fixture", ["Ed Mockingbird"], 2021,
              doi="10.0000/r.3", is_retracted=True, published_date=date(2021, 5, 20))
    (merged,) = dedup([a, b])
    assert merged.is_retracted is True
    assert merged.retraction_sources == ["crossref"]
    assert merged.first_version_date == date(2021, 5, 20)
    assert merged.published_date == date(2021, 6, 1)  # OpenAlex record is preferred


def test_dedup_is_order_independent() -> None:
    items = [paper("openalex:W1", "Alpha", ["Ada Fixture"], 2020, doi="10.0000/a.1"),
             paper("semantic_scholar:s1", "Alpha", ["Ada Fixture"], 2020, doi="10.0000/a.1"),
             paper("openalex:W9", "Beta", ["Bo Testcase"], 2021)]
    forward = sorted(p.paper_id for p in dedup(items))
    backward = sorted(p.paper_id for p in dedup(list(reversed(items))))
    assert forward == backward
