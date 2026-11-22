"""Semantic Scholar Graph API client: papers citing a source paper, published after it.

Live behaviour seen on the real API (see docs/DECISIONS.md):
  - citations come back NEWEST first, so we page through all of them (1000 per page, the API maximum);
  - some publicationDates lie in the future (issue dates); they are capped to today and flagged `date_suspect`;
  - citers with citation contexts are the most useful evidence, so results are sorted contexts-first.
Try it: `python -m gapverify.s2client ARXIV:1706.03762`. Set S2_API_KEY for higher rate limits.
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import time

import requests

from .evidence import EvidenceStore

BASE = "https://api.semanticscholar.org/graph/v1"
PAPER_FIELDS = "title,abstract,year,publicationDate,externalIds,citationCount"
CIT_FIELDS = "contexts,intents,isInfluential,title,abstract,year,publicationDate,externalIds,citationCount"


def _cache_key(path: str, params: dict) -> str:
    return path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))


class S2Client:
    def __init__(self, store: EvidenceStore, api_key: str | None = None, session=None,
                 min_interval: float = 1.0, max_retries: int = 6):
        self.store = store
        self.key = api_key or os.environ.get("S2_API_KEY")
        self.s = session or requests.Session()
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last = 0.0
        self.fetched_at: dict[str, float] = {}   # cache key -> when the API was actually called (provenance)
        self.last_stats: dict = {}                # filter counts from the most recent citing_after()

    def _get(self, path: str, params: dict) -> dict:
        cache_key = _cache_key(path, params)
        hit = self.store.cache_get_with_time(cache_key)
        if hit is not None:
            self.fetched_at[cache_key] = hit[1]
            return hit[0]
        headers = {"x-api-key": self.key} if self.key else {}
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.s.get(BASE + path, params=params, headers=headers, timeout=60)
            except requests.RequestException:   # dropped connection / timeout: back off like a 5xx
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            if r.status_code == 404:
                return {"_not_found": True}
            r.raise_for_status()
            body = r.json()
            self.store.cache_put(cache_key, body)
            self.fetched_at[cache_key] = time.time()
            return body
        raise RuntimeError(f"Semantic Scholar request failed after retries: {path}")

    def get_paper(self, paper_id: str) -> dict:
        return self._get(f"/paper/{paper_id}", {"fields": PAPER_FIELDS})

    def get_citations(self, paper_id: str, max_items: int = 1000, page: int = 1000) -> list[dict]:
        """Citation records, paged. Each record gets `_retrieved_at` = when its page came from the API."""
        out, offset = [], 0
        while len(out) < max_items:
            path = f"/paper/{paper_id}/citations"
            params = {"fields": CIT_FIELDS, "offset": offset, "limit": min(page, max_items - len(out))}
            body = self._get(path, params)
            data = body.get("data", [])
            at = self.fetched_at.get(_cache_key(path, params))
            out += [{**c, "_retrieved_at": at} for c in data]
            if not data or "next" not in body:
                break
            offset = body["next"]
        return out[:max_items]

    @staticmethod
    def _date(p: dict) -> str:
        return p.get("publicationDate") or (f"{p['year']}-01-01" if p.get("year") else "")

    @staticmethod
    def _dated(p: dict, today: str) -> tuple[str, bool, bool]:
        """(date, date_suspect, year_only). Future dates are capped to `today` and flagged; year-only dates
        are flagged because Jan 1 is a guess."""
        d = p.get("publicationDate") or ""
        year_only = not d and bool(p.get("year"))
        if year_only:
            d = f"{p['year']}-01-01"
        suspect = year_only
        if d and d > today:
            d, suspect = today, True
        return d, suspect, year_only

    def citing_after(self, paper_id: str, source_date: str | None = None, max_items: int = 1000,
                     today: str | None = None) -> list[dict]:
        """Citing papers published strictly after the source paper, contexts-first.

        Returns [{citing_id, title, abstract, date, date_suspect, url, contexts, intents, influential,
        retrieved_at}] sorted by (#contexts desc, influential first, date). Filter counts -> self.last_stats.
        A year-only citer in the source's own year is dropped: we cannot tell whether it is after.
        """
        today = today or dt.date.today().isoformat()
        if source_date is None:
            source_date = self._date(self.get_paper(paper_id))
        raw = self.get_citations(paper_id, max_items)
        stats = {"fetched": len(raw), "kept": 0, "excluded_not_after": 0, "excluded_no_date": 0,
                 "excluded_ambiguous_year": 0, "excluded_no_id": 0, "date_suspect": 0, "with_contexts": 0}
        res = []
        for c in raw:
            p = c.get("citingPaper") or c
            if not p.get("paperId"):
                stats["excluded_no_id"] += 1
                continue
            d, suspect, year_only = self._dated(p, today)
            if not d:
                stats["excluded_no_date"] += 1
                continue
            if year_only and source_date and d[:4] == source_date[:4]:
                stats["excluded_ambiguous_year"] += 1
                continue
            if source_date and d <= source_date:
                stats["excluded_not_after"] += 1
                continue
            res.append({"citing_id": p["paperId"], "title": p.get("title", ""), "abstract": p.get("abstract") or "",
                        "date": d, "date_suspect": suspect,
                        "url": f"https://www.semanticscholar.org/paper/{p['paperId']}",
                        "contexts": c.get("contexts") or [], "intents": c.get("intents") or [],
                        "influential": bool(c.get("isInfluential")), "retrieved_at": c.get("_retrieved_at")})
        res.sort(key=lambda r: (-len(r["contexts"]), not r["influential"], r["date"]))
        stats["kept"] = len(res)
        stats["date_suspect"] = sum(r["date_suspect"] for r in res)
        stats["with_contexts"] = sum(bool(r["contexts"]) for r in res)
        self.last_stats = stats
        return res


if __name__ == "__main__":
    pid = sys.argv[1] if len(sys.argv) > 1 else "ARXIV:1706.03762"
    cl = S2Client(EvidenceStore("data/evidence.sqlite"))
    items = cl.citing_after(pid, max_items=5)
    for it in items:
        print(it["date"], "suspect" if it["date_suspect"] else "", it["title"][:70], "| contexts:", len(it["contexts"]))
