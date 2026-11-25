"""F3 eval-e1 scoring with a fake retriever and the mock LLM (no network, no gold files)."""

from dataclasses import dataclass
from typing import Any

from engines.e1_idea import E1Output
from engines.e1_idea.mock import mock_e1_output
from engines.e2_corpus.retrieval import SearchFilters
from eval.e1_eval import evaluate_idea, paper_rank, summarize
from eval.gold_loaders import IdeaRow, PaperRef
from tests.unit.test_e4 import CTX, mock_client

IDEA = ("I want to forecast daily grocery sales with a deep learning model. It uses known "
        "future inputs such as holidays and promotions. Attention shows which past days drove "
        "each forecast. I will test it on the Favorita dataset against classical baselines.")


@dataclass
class Hit:
    paper_id: str


@dataclass
class Found:
    hits: list[Hit]


class FakeRetriever:
    """Returns papers P-0..P-29 in order; the target sits at a rank set per query word."""

    def __init__(self, rank_for: dict[str, int]) -> None:
        self.rank_for = rank_for
        self.queries: list[str] = []

    def search(self, ctx: Any, query: str, filters: SearchFilters, **kw: Any) -> Found:
        self.queries.append(query)
        papers = [f"P-{i}" for i in range(30)]
        for word, rank in self.rank_for.items():
            if word in query.lower():
                papers.insert(rank - 1, "TARGET")
                break
        return Found([Hit(p) for p in papers for _ in range(2)])  # chunks repeat papers


TFT = PaperRef("arxiv", "1912.09363")


def idea_row(anticipating: PaperRef | None = TFT) -> IdeaRow:
    return IdeaRow("TH-I99", "t", "scm", IDEA, "ANTICIPATED", anticipating, None,
                   "HUMAN_VERIFIED: NO", "f.csv", 2)


def test_paper_rank_counts_distinct_papers_and_stops_at_20() -> None:
    near: Any = FakeRetriever({"favorita": 3})
    far: Any = FakeRetriever({"favorita": 25})
    assert paper_rank(near, CTX, "favorita sales", SearchFilters(), "TARGET") == 3
    assert paper_rank(far, CTX, "favorita sales", SearchFilters(), "TARGET") is None


def test_idea_eval_compares_e1_baseline_and_idea_text_queries() -> None:
    retriever = FakeRetriever({"favorita": 4, "forecast": 12})
    result = evaluate_idea(idea_row(), retriever=retriever,  # type: ignore[arg-type]
                           snapshot_id="S-x", resolve=lambda s, i: "TARGET", ctx=CTX,
                           llm=mock_client({E1Output: mock_e1_output}))
    assert result.status == "evaluated" and result.e1 is not None
    assert result.e1.method == "llm" and 1 <= len(result.e1.queries) <= 6
    assert result.llm is not None and result.baseline is not None
    assert result.idea_text is not None and result.idea_text.best_rank == 4
    assert result.spans_exact[0] == result.spans_exact[1] >= 3
    summary = summarize([result])
    assert summary["evaluated"] == 1 and summary["found_in_top20"]["idea_text_query"] == "1/1"


def test_an_idea_without_an_anticipating_paper_is_reported_not_scored() -> None:
    result = evaluate_idea(idea_row(None), retriever=None, snapshot_id=None,
                           resolve=lambda s, i: None, ctx=CTX,
                           llm=mock_client({E1Output: mock_e1_output}))
    assert result.status == "no_anticipating_paper" and result.llm is None
