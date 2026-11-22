"""SQLite evidence store + API response cache (Semantic Scholar is rate-limited, so never re-query).

Provenance-preserving and append-only (GapTrace correction 8): papers, gaps and evidence rows carry
`source` (where the data came from), `retrieved_at` (when it was fetched from that source), `step` (which
processing step produced the row), `run_id` and `recorded_at`. Re-running never overwrites a row; it appends a
new row with `version` = previous max version for the same key + 1.
Known exception: set_relation() still updates in place (used by pipeline.py only, not by Phase 1).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_cache(key TEXT PRIMARY KEY, body TEXT, fetched_at REAL);
CREATE TABLE IF NOT EXISTS evidence(
    evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    citing_paper_id TEXT NOT NULL,
    url TEXT, title TEXT, date TEXT,
    passage TEXT, passage_source TEXT,      -- 'citation_context' | 'abstract' | 'fulltext'
    retrieval_score REAL,
    relation TEXT, relation_conf REAL, probs TEXT
);
CREATE INDEX IF NOT EXISTS ix_ev_claim ON evidence(claim_id);
CREATE TABLE IF NOT EXISTS runs(
    run_id TEXT PRIMARY KEY, started_at REAL, command TEXT, params TEXT
);
CREATE TABLE IF NOT EXISTS papers(
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL, role TEXT,      -- 'source' | 'citer'
    version INTEGER, run_id TEXT, source TEXT, retrieved_at REAL, step TEXT, recorded_at REAL,
    payload TEXT
);
CREATE INDEX IF NOT EXISTS ix_papers_id ON papers(paper_id);
CREATE TABLE IF NOT EXISTS gaps(
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    gap_id TEXT NOT NULL, paper_id TEXT, sentence TEXT, section TEXT, gap_type_guess TEXT, extractor TEXT,
    version INTEGER, run_id TEXT, source TEXT, retrieved_at REAL, step TEXT, recorded_at REAL,
    payload TEXT
);
CREATE INDEX IF NOT EXISTS ix_gaps_id ON gaps(gap_id);
CREATE TABLE IF NOT EXISTS derived(        -- Phase 2+: conditions, NLI scores, condition/gap statuses
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL, key TEXT NOT NULL,
    version INTEGER, run_id TEXT, source TEXT, step TEXT, recorded_at REAL,
    payload TEXT
);
CREATE INDEX IF NOT EXISTS ix_derived ON derived(kind, key);
"""
# provenance columns added to the original evidence table (ALTER on old databases)
EVIDENCE_PROVENANCE = {"version": "INTEGER", "run_id": "TEXT", "source": "TEXT", "retrieved_at": "REAL",
                       "step": "TEXT", "recorded_at": "REAL", "payload": "TEXT"}
GAPS_EXTRA = {"gap_type": "TEXT"}   # absence | existing_method_limitation | own_limitation_or_future_work


class EvidenceStore:
    def __init__(self, path: str | Path = "data/evidence.sqlite"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        for table, cols in (("evidence", EVIDENCE_PROVENANCE), ("gaps", GAPS_EXTRA)):
            have = {r["name"] for r in self.db.execute(f"PRAGMA table_info({table})")}
            for col, typ in cols.items():
                if col not in have:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        self.db.commit()

    # --- cache ---
    def cache_get(self, key: str):
        hit = self.cache_get_with_time(key)
        return hit[0] if hit else None

    def cache_get_with_time(self, key: str):
        """(body, fetched_at) or None. fetched_at = when the API was actually called."""
        row = self.db.execute("SELECT body, fetched_at FROM api_cache WHERE key=?", (key,)).fetchone()
        return (json.loads(row["body"]), row["fetched_at"]) if row else None

    def cache_put(self, key: str, obj) -> None:
        # first response wins: a cached API body is never overwritten
        self.db.execute("INSERT OR IGNORE INTO api_cache VALUES(?,?,?)", (key, json.dumps(obj), time.time()))
        self.db.commit()

    # --- runs / versioned records ---
    def start_run(self, run_id: str, command: str, params: dict) -> None:
        self.db.execute("INSERT INTO runs VALUES(?,?,?,?)", (run_id, time.time(), command, json.dumps(params)))
        self.db.commit()

    def _next_version(self, table: str, where: str, args: tuple) -> int:
        row = self.db.execute(f"SELECT COALESCE(MAX(version), 0) AS v FROM {table} WHERE {where}", args).fetchone()
        return row["v"] + 1

    def append_paper(self, paper_id: str, role: str, payload: dict, *, run_id: str, source: str,
                     retrieved_at: float | None, step: str, commit: bool = True) -> int:
        v = self._next_version("papers", "paper_id=? AND role=?", (paper_id, role))
        cur = self.db.execute(
            "INSERT INTO papers(paper_id,role,version,run_id,source,retrieved_at,step,recorded_at,payload)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (paper_id, role, v, run_id, source, retrieved_at, step, time.time(), json.dumps(payload)))
        if commit:
            self.db.commit()
        return cur.lastrowid

    def append_gap(self, gap: dict, *, run_id: str, source: str, retrieved_at: float | None, step: str) -> int:
        v = self._next_version("gaps", "gap_id=?", (gap["gap_id"],))
        cur = self.db.execute(
            "INSERT INTO gaps(gap_id,paper_id,sentence,section,gap_type_guess,gap_type,extractor,version,run_id,"
            "source,retrieved_at,step,recorded_at,payload) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (gap["gap_id"], gap["source_paper_id"], gap["sentence"], gap["section"], gap["gap_type_guess"],
             gap.get("gap_type"), gap["extractor"], v, run_id, source, retrieved_at, step, time.time(),
             json.dumps(gap)))
        self.db.commit()
        return cur.lastrowid

    def append_derived(self, kind: str, key: str, payload: dict, *, run_id: str, source: str, step: str,
                       commit: bool = True) -> int:
        """Append a derived record (e.g. kind='nli_score', key='<evidence_id>|<condition_id>|positive')."""
        v = self._next_version("derived", "kind=? AND key=?", (kind, key))
        cur = self.db.execute(
            "INSERT INTO derived(kind,key,version,run_id,source,step,recorded_at,payload) VALUES(?,?,?,?,?,?,?,?)",
            (kind, key, v, run_id, source, step, time.time(), json.dumps(payload)))
        if commit:
            self.db.commit()
        return cur.lastrowid

    def commit(self) -> None:
        self.db.commit()

    # --- evidence ---
    def add_evidence(self, claim_id: str, citing_paper_id: str, passage: str, passage_source: str,
                     retrieval_score: float = 0.0, url: str = "", title: str = "", date: str = "",
                     provenance: dict | None = None) -> int:
        """Always appends. `provenance` = {run_id, source, retrieved_at, step, payload}; version is computed."""
        pv = provenance or {}
        v = self._next_version("evidence", "claim_id=? AND citing_paper_id=? AND passage=?",
                               (claim_id, citing_paper_id, passage))
        cur = self.db.execute(
            "INSERT INTO evidence(claim_id,citing_paper_id,url,title,date,passage,passage_source,retrieval_score,"
            "version,run_id,source,retrieved_at,step,recorded_at,payload) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (claim_id, citing_paper_id, url, title, date, passage, passage_source, retrieval_score, v,
             pv.get("run_id"), pv.get("source"), pv.get("retrieved_at"), pv.get("step"), time.time(),
             json.dumps(pv["payload"]) if pv.get("payload") is not None else None))
        self.db.commit()
        return cur.lastrowid

    def set_relation(self, evidence_id: int, relation: str, conf: float, probs: dict) -> None:
        self.db.execute("UPDATE evidence SET relation=?, relation_conf=?, probs=? WHERE evidence_id=?",
                        (relation, conf, json.dumps(probs), evidence_id))
        self.db.commit()

    def get_evidence(self, claim_id: str, run_id: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM evidence WHERE claim_id=?", [claim_id]
        if run_id is not None:
            q += " AND run_id=?"; args.append(run_id)
        rows = self.db.execute(q + " ORDER BY retrieval_score DESC", args).fetchall()
        return [dict(r) for r in rows]
