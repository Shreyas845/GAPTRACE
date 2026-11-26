"""arXiv Atom parsing and query building on a synthetic feed (no network)."""

from datetime import date
from pathlib import Path

import httpx

from adapters.http_client import CachedHttp
from adapters.scholarly.arxiv import ArxivClient, keyword_query, parse_feed

FEED = (Path(__file__).resolve().parents[1] / "fixtures" / "api" / "arxiv_feed.xml").read_text(
    encoding="utf-8")


def test_published_is_the_v1_date_and_the_version_suffix_is_dropped() -> None:
    first, second = parse_feed(FEED)
    assert first.arxiv_id == "2310.00001" and first.first_version_date == date(2023, 10, 12)
    assert first.date_source == "arxiv.v1" and first.published_date is None
    assert first.title == "A Synthetic Quantization-Aware Low-Rank Initialisation"
    assert first.doi == "10.9999/synthetic.2024.1"
    assert first.oa_pdf_url == "http://arxiv.org/pdf/2310.00001v3"
    assert second.authors == ["Cy Fixture"]


def test_keyword_query_keeps_specific_words_only() -> None:
    q = keyword_query("A published result shows LoRA on MLP layers matches full fine-tuning "
                      "at 65B scale")
    assert q == "all:lora AND all:mlp AND all:layers AND all:matches AND all:full " \
                "AND all:fine-tuning"


def test_search_restricts_to_the_window_and_by_ids_batches(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=FEED)

    http = CachedHttp(tmp_path / "http", client=httpx.Client(
        transport=httpx.MockTransport(handler)))
    client = ArxivClient(http)
    found = client.search("all:adapters", start=date(2024, 1, 1), end=date(2024, 12, 31))
    assert [p.arxiv_id for p in found] == ["2402.00002"]  # the 2023 entry is outside
    assert "submittedDate:[202401010000 TO 202412312359]" in seen[0].url.params["search_query"]
    entries = client.by_ids(["2310.00001", "2402.00002"])
    assert set(entries) == {"2310.00001", "2402.00002"}
    client.by_ids(["2310.00001", "2402.00002"])  # cached
    assert len(seen) == 2
