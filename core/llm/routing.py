"""Provider roles and privacy routing (Addendum 3 C4, C5)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

Role = Literal["bulk", "long_public", "fallback", "second_opinion"]
Sensitivity = Literal["public", "private"]

# Private prompts contain the user's idea. Google AI Studio (C4) and OpenRouter (D-159: free
# models, used for gap verification only) never receive them.
PRIVATE_FORBIDDEN = frozenset({"google_ai_studio", "openrouter"})
# D-164: the local Ollama model only serves private calls (after Groq), never public ones.
PRIVATE_ONLY = frozenset({"ollama"})
# Addendum 6 B6 (D-174): idea text goes only to Groq and local providers. Every other
# provider, present or future, is excluded from private calls.
PRIVATE_ALLOWED = frozenset({"groq", "ollama"})

ROLE_ORDER: dict[str, tuple[str, ...]] = {
    "bulk": ("groq", "cerebras", "openrouter", "google_ai_studio"),
    "long_public": ("google_ai_studio", "groq", "openrouter", "cerebras"),
    "fallback": ("openrouter", "groq", "cerebras", "google_ai_studio"),
    "second_opinion": ("openrouter", "google_ai_studio", "groq", "cerebras"),
}


def provider_order(role: str, sensitivity: str, *, available: Sequence[str],
                   exclude: Iterable[str] = ()) -> list[str]:
    """Providers to try, in order. Private prompts (they contain the user's idea) never go
    to Google AI Studio or OpenRouter, and only private prompts go to a local Ollama.
    `exclude` removes e.g. the first answer's provider for a second opinion. Providers not
    listed for the role keep their configured order at the end."""
    if sensitivity not in ("public", "private"):
        raise ValueError(f"unknown sensitivity {sensitivity!r}")
    banned = set(exclude) | (PRIVATE_FORBIDDEN if sensitivity == "private" else PRIVATE_ONLY)
    preferred = [p for p in ROLE_ORDER[role] if p in available]
    rest = [p for p in available if p not in preferred]
    return [p for p in preferred + rest if p not in banned
            and (sensitivity == "public" or p in PRIVATE_ALLOWED)]
