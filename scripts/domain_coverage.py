"""Print the "Domain coverage" table for docs/RESULTS.md, read from the database and manifests.

For each registry domain: its routing snapshot (the pinned one for measured domains, else the
newest domain snapshot), whether it is measured, its papers and full-text / abstract-only counts
(from the manifest the build wrote), its evidence mode and its build date. Nothing is typed in.

    uv run python scripts/domain_coverage.py
"""

from __future__ import annotations

import json

from sqlalchemy import create_engine, text

from core.config.settings import get_settings
from engines.e2_corpus.build import load_domains


def main() -> None:
    settings = get_settings()
    registry = load_domains(settings.domains_file)
    engine = create_engine(settings.database_url)
    rows = []
    with engine.connect() as conn:
        for name, spec in registry.items():
            sid = spec.snapshot or conn.execute(text(
                "select snapshot_id from snapshots where domain = :d "
                "order by created_at desc limit 1"), {"d": name}).scalar()
            if sid is None:
                rows.append((spec.id, name, spec.measured, None, "not built", "", "", "", ""))
                continue
            created, manifest = conn.execute(text(
                "select created_at, manifest from snapshots where snapshot_id = :s"),
                {"s": sid}).one()
            papers = conn.execute(text(
                "select count(*) from snapshot_papers where snapshot_id = :s"),
                {"s": sid}).scalar_one()
            info = (manifest or {}).get("domain_snapshot")
            if info:
                full, abstract = info.get("full_text_papers"), info.get("abstract_only_papers")
                mode, status = info.get("evidence_mode"), info.get("status")
            else:  # the measured snapshots predate the field: the build's own parse count
                full = (manifest or {}).get("counts", {}).get("parse_ok", 0)
                abstract, mode, status = papers - full, spec.evidence_mode, "built"
            rows.append((spec.id, name, spec.measured, sid, status, papers, full, abstract,
                         mode, created.date().isoformat()))
    print("| Domain | Name | Measured | Snapshot | Status | Papers | Full text | "
          "Abstract-only | Evidence mode | Built |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        r = tuple(r) + ("",) * (10 - len(r))
        print("| " + " | ".join("yes" if v is True else "no" if v is False else
                                str(v if v is not None else "") for v in r) + " |")
    print(json.dumps({"domains": len(rows)}))


if __name__ == "__main__":
    main()
