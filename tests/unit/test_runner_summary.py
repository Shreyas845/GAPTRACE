"""Run-summary helpers over usage records (skipped providers have no model)."""

from typing import Any

from orchestration.runner import llm_call_counts, llm_model_ids, prompt_versions

USAGE: list[dict[str, Any]] = [
    {"provider": "cerebras", "skipped": "no key"},
    {"provider": "groq", "model": "m1", "failed": "http_429_minute"},
    {"provider": "groq", "model": "m1", "cached": False, "total_tokens": 100,
     "prompt_name": "e1_formalize", "prompt_version": "v1", "prompt_sha256": "abcdef0123456789"},
    {"provider": "groq", "model": "m1", "cached": True, "total_tokens": 0,
     "prompt_name": "e1_formalize", "prompt_version": "v1", "prompt_sha256": "abcdef0123456789"},
]


def test_model_ids_ignore_skipped_and_failed_entries() -> None:
    assert llm_model_ids(USAGE) == ["groq/m1"]


def test_call_counts_separate_answers_cache_hits_and_failures() -> None:
    assert llm_call_counts(USAGE) == {"groq": {"calls": 2, "cache_hits": 1, "failed": 1,
                                               "tokens": 100}}


def test_prompt_versions_name_version_and_hash() -> None:
    assert prompt_versions(USAGE) == {"e1_formalize": "v1+abcdef012345"}
