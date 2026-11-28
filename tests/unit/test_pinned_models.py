"""Pre-run check that every pinned model is still offered (D-158): a retired pin fails the
command with a clear message instead of a silent HTTP 404 per call. No network."""

import httpx
import pytest
from pydantic import SecretStr

from core.config.settings import ProviderConfig
from core.llm.pinning import PinnedModelMissing, check_pinned_models


def config(name: str, model: str, key: bool = True) -> ProviderConfig:
    return ProviderConfig(name=name, base_url=f"https://{name}.test/v1", model=model,
                          keys=[SecretStr("k")] if key else [])


OFFERED = {"groq": {"openai/gpt-oss-120b"},
           "openrouter": {"nvidia/nemotron-3-ultra-550b-a55b:free", "inclusionai/ling-3.2-flash"}}


def lister(c: ProviderConfig) -> set[str]:
    return OFFERED[c.name]


def test_every_pin_listed_passes() -> None:
    notes = check_pinned_models([config("groq", "openai/gpt-oss-120b"),
                                 config("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free")],
                                lister)
    assert notes == []


def test_a_retired_pin_fails_loudly_with_the_fix() -> None:
    with pytest.raises(PinnedModelMissing) as err:
        check_pinned_models([config("groq", "openai/gpt-oss-120b"),
                             config("openrouter", "inclusionai/ling-3.2-flash:free")], lister)
    message = str(err.value)
    assert "openrouter" in message and "inclusionai/ling-3.2-flash:free" in message
    assert "uv run gaptrace list-models --provider openrouter" in message
    assert "GAPTRACE_OPENROUTER_MODEL" in message
    assert "gpt-oss-120b" not in message  # only the missing pin is named


def test_a_models_prefix_in_the_listing_is_ignored() -> None:
    """Google's OpenAI-compatible /models lists "models/gemini-2.5-flash"; the pin has no
    prefix and works in chat calls."""
    assert check_pinned_models([config("google_ai_studio", "gemini-2.5-flash")],
                               lambda c: {"models/gemini-2.5-flash", "models/gemini-x"}) == []
    with pytest.raises(PinnedModelMissing):
        check_pinned_models([config("google_ai_studio", "gemini-9")],
                            lambda c: {"models/gemini-2.5-flash"})


def test_providers_without_key_or_model_are_not_listed() -> None:
    def must_not_call(c: ProviderConfig) -> set[str]:
        raise AssertionError(c.name)

    assert check_pinned_models([config("cerebras", "", key=True),
                                config("openrouter", "x", key=False)], must_not_call) == []


def test_a_listing_failure_is_reported_not_treated_as_missing() -> None:
    def down(c: ProviderConfig) -> set[str]:
        raise httpx.ConnectError("offline")

    notes = check_pinned_models([config("groq", "openai/gpt-oss-120b")], down)
    assert len(notes) == 1 and "groq" in notes[0] and "not verified" in notes[0]
