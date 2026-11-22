"""Download open-access arXiv papers (PDF + metadata CSV). Needs internet access.

CLI: python -m gapverify.corpus --category cs.CL --n 300 --out data/raw_pdfs --max-year 2023
Papers should be OLD ENOUGH to have citing papers; use --max-year (default 2023).
Resumable: already-downloaded PDFs are skipped.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ATOM = {"a": "http://www.w3.org/2005/Atom"}
API = "http://export.arxiv.org/api/query"
FIELDS = ["paper_id", "arxiv_id", "title", "published", "doi", "pdf_path"]


def parse_feed(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", ATOM):
        url = e.findtext("a:id", default="", namespaces=ATOM)
        m = re.search(r"arxiv\.org/abs/(.+?)(v\d+)?$", url)
        if not m:
            continue
        doi = e.find("{http://arxiv.org/schemas/atom}doi")
        prim = e.find("{http://arxiv.org/schemas/atom}primary_category")
        out.append({
            "arxiv_id": m.group(1),
            "title": re.sub(r"\s+", " ", e.findtext("a:title", default="", namespaces=ATOM)).strip(),
            "published": e.findtext("a:published", default="", namespaces=ATOM)[:10],
            "doi": doi.text if doi is not None else "",
            "primary_category": prim.get("term", "") if prim is not None else "",
        })
    return out


def fetch_metadata(category: str, n: int, max_year: int, session=None, sleep=3.0) -> list[dict]:
    s = session or requests
    got: list[dict] = []
    start = 0
    page = 100
    while len(got) < n and start < 5000:
        params = {"search_query": f"cat:{category}", "start": start, "max_results": page,
                  "sortBy": "submittedDate", "sortOrder": "descending"}
        r = s.get(API, params=params, timeout=60)
        r.raise_for_status()
        items = parse_feed(r.text)
        if not items:
            break
        got += [i for i in items if int(i["published"][:4]) <= max_year]
        start += page
        time.sleep(sleep)
    return got[:n]


def fetch_by_id(arxiv_id: str, session=None) -> dict | None:
    """Metadata for one arXiv id (published = v1 submission date), or None if arXiv does not know it."""
    s = session or requests
    r = s.get(API, params={"id_list": arxiv_id, "max_results": 1}, timeout=60)
    r.raise_for_status()
    items = parse_feed(r.text)
    return items[0] if items else None


def fetch_authors(arxiv_id: str, session=None) -> list[str]:
    """Author names of one arXiv paper, in arXiv's order (first author first). [] if arXiv does not know it."""
    s = session or requests
    r = s.get(API, params={"id_list": arxiv_id, "max_results": 1}, timeout=60)
    r.raise_for_status()
    e = ET.fromstring(r.text).find("a:entry", ATOM)
    if e is None:
        return []
    return [a.findtext("a:name", default="", namespaces=ATOM).strip() for a in e.findall("a:author", ATOM)]


def download(items: list[dict], out_dir: str | Path, session=None, sleep=3.0) -> list[dict]:
    s = session or requests
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for it in items:
        pid = it["arxiv_id"].replace("/", "_")
        path = out_dir / f"{pid}.pdf"
        if not path.exists():
            try:
                r = s.get(f"https://arxiv.org/pdf/{it['arxiv_id']}", timeout=120)
                r.raise_for_status()
                path.write_bytes(r.content)
                time.sleep(sleep)
            except Exception as e:
                print(f"skip {it['arxiv_id']}: {e}")
                continue
        rows.append({"paper_id": pid, **it, "pdf_path": str(path)})
    return rows


def write_metadata(rows: list[dict], csv_path: str | Path) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="cs.CL")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-year", type=int, default=2023)
    ap.add_argument("--out", default="data/raw_pdfs")
    ap.add_argument("--meta", default="data/papers.csv")
    a = ap.parse_args(argv)
    items = fetch_metadata(a.category, a.n, a.max_year)
    rows = download(items, a.out)
    write_metadata(rows, a.meta)
    print(f"downloaded {len(rows)} papers; metadata -> {a.meta}")


if __name__ == "__main__":
    main()
