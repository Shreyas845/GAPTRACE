"""B5, D-180: an offline replay answers only from the LLM cache, keyed by the exact prompt.
Any volatile value in a prompt (a time, a run ID, free disk, set or dict order that changes
with the hash seed) makes a later replay miss the cache. Two fresh processes run the whole
fixture workflow with a different hash seed, a different clock and a different free-disk
reading; every prompt must be byte-identical. No network, no GPU."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CHILD = r"""
import hashlib, json, shutil, sys
from collections import namedtuple
from dataclasses import replace
from datetime import date
from pathlib import Path

free_gb = float(sys.argv[1])
Usage = namedtuple("Usage", "total used free")
shutil.disk_usage = lambda p: Usage(1000 * 2**30, 0, int(free_gb * 2**30))

from contracts import RunContext
from contracts.ids import run_id as new_run_id
from core.config import PROFILES, config_hash, get_settings
from core.provenance import producer_name, stamp
from engines.e7_feasibility.measure import measure_hardware
from orchestration.deps import build_mock_deps
from orchestration.graph import build_graph

fixtures = Path("tests/fixtures")
settings = get_settings()
deps = build_mock_deps(settings, PROFILES["fast"], fixtures / "papers")
prompts = []

class Spy:
    def __init__(self, inner):
        self.inner = inner
    def structured(self, messages, schema, **kw):
        prompts.append(json.dumps(messages, ensure_ascii=False, sort_keys=True))
        return self.inner.structured(messages, schema, **kw)
    def __getattr__(self, name):
        return getattr(self.inner, name)

deps = replace(deps, llm=Spy(deps.llm), measure=lambda: measure_hardware(Path(".")))
idea = (fixtures / "idea_rag.txt").read_text(encoding="utf-8")
run = RunContext(as_of_date=date(2026, 12, 1), corpus_snapshot_id=deps.retriever.snapshot_id,
                 config_hash=config_hash(settings),
                 **stamp(run_id=new_run_id(), is_mock=True, producer=producer_name("t", "0")))
build_graph(deps).invoke({"run": run, "idea_text": idea, "records": [run]},
                         config={"recursion_limit": 50})
print(json.dumps({"run_id": run.run_id, "prompts": prompts}))
"""

VOLATILE = [
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"), "an ISO timestamp"),
    (re.compile(r"\bR-[0-9A-Z]{26}\b"), "a run ID"),
    (re.compile(r"measured_at"), "a measurement time"),
]


def run_child(seed: str, free_gb: float) -> dict[str, object]:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    out = subprocess.run([sys.executable, "-c", CHILD, str(free_gb)], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=300, check=True)
    result: dict[str, object] = json.loads(out.stdout.strip().splitlines()[-1])
    return result


def test_every_prompt_is_identical_across_fresh_processes() -> None:
    first = run_child("1", free_gb=213.4)
    second = run_child("2", free_gb=236.9)  # another hash seed, clock and disk reading
    a, b = first["prompts"], second["prompts"]
    assert isinstance(a, list) and isinstance(b, list) and a
    assert first["run_id"] != second["run_id"]
    assert len(a) == len(b)
    changed = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    assert not changed, f"{len(changed)} prompt(s) differ, first:\n{a[changed[0]][:800]}\n---\n" \
                        f"{b[changed[0]][:800]}"
    for prompt in a:
        for pattern, what in VOLATILE:
            assert not pattern.search(prompt), f"a prompt contains {what}: {prompt[:300]}"
