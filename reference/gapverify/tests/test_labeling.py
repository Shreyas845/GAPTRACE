import xml.etree.ElementTree  # noqa: F401

from gapverify.corpus import parse_feed
from gapverify.labeling import (bootstrap, cohen_kappa, heuristic_label, split_by_paper,
                                stratified_sample)


def mk(n_papers=10, per=20):
    rows = []
    for p in range(n_papers):
        for i in range(per):
            gap = i % 5 == 0
            rows.append({"paper_id": f"p{p}", "sentence_id": f"p{p}:{i}",
                         "sentence": "However, no prior work has studied this problem in depth." if gap
                         else "We train the model for ten epochs on the data.",
                         "section": "introduction" if i < 10 else "experiments", "position": i})
    return rows


def test_heuristic_examples():
    assert heuristic_label("To the best of our knowledge, no study has examined this.")[0] == 1
    assert heuristic_label("Existing approaches fail to handle long documents.")[0] == 1
    assert heuristic_label("This remains an open problem in the field.")[0] == 1
    assert heuristic_label("We train the model for ten epochs.")[0] == 0


def test_bootstrap_and_sample_balance():
    rows = bootstrap(mk(), use_llm=False)
    assert sum(r["proposed_label"] for r in rows) == 40
    s = stratified_sample(rows, 60)
    assert len(s) == 60
    pos = sum(r["proposed_label"] for r in s)
    assert 20 <= pos <= 40  # positives well represented


def test_split_has_no_paper_leakage():
    rows = bootstrap(mk(), use_llm=False)
    sp = split_by_paper(rows)
    ids = {k: {r["paper_id"] for r in v} for k, v in sp.items()}
    assert not (ids["train"] & ids["dev"]) and not (ids["train"] & ids["test"]) and not (ids["dev"] & ids["test"])
    assert sum(len(v) for v in sp.values()) == len(rows)
    assert ids["train"] and ids["dev"] and ids["test"]


def test_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9  # chance level
    assert 0 < cohen_kappa([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]) < 1


def test_parse_arxiv_feed():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
    <entry><id>http://arxiv.org/abs/2101.00001v2</id><title>A  Title
    here</title><published>2021-01-01T00:00:00Z</published></entry></feed>"""
    items = parse_feed(xml)
    assert items == [{"arxiv_id": "2101.00001", "title": "A Title here", "published": "2021-01-01", "doi": "",
                     "primary_category": ""}]
