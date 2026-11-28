"""Pre-run check that every pinned model is still offered by its provider (D-158).

A free model can be withdrawn without notice; every call to it then fails with HTTP 404 and
the run degrades silently to the remaining providers. Real-LLM commands therefore list each
configured provider's models once at start and stop with a clear message when a pin is
missing. A provider whose listing cannot be fetched is reported as not verified, not as
missing, so a short outage does not block a run."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import httpx

from core.config.settings import ProviderConfig
from core.llm.client import LLMError

ModelLister = Callable[[ProviderConfig], set[str]]


class PinnedModelMissing(LLMError):
    pass


def http_model_ids(config: ProviderConfig, timeout: float = 30.0) -> set[str]:
    """The model IDs the provider offers to the first key (GET {base_url}/models)."""
    response = httpx.get(f"{config.base_url.rstrip('/')}/models", timeout=timeout,
                         headers={"Authorization": f"Bearer {config.keys[0].get_secret_value()}"})
    if response.status_code != 200:
        raise ValueError(f"HTTP {response.status_code}")
    return {str(m["id"]) for m in response.json().get("data", [])}


def check_pinned_models(configs: Iterable[ProviderConfig],
                        lister: ModelLister = http_model_ids) -> list[str]:
    """Raise PinnedModelMissing naming each provider whose pinned model is not offered;
    return notes for providers whose listing could not be fetched."""
    notes: list[str] = []
    missing: list[str] = []
    for config in configs:
        if not config.keys or not config.model:
            continue
        try:
            offered = lister(config)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            notes.append(f"{config.name}: could not list models ({type(exc).__name__}: "
                         f"{str(exc)[:80]}); pin {config.model!r} not verified")
            continue
        offered |= {m.removeprefix("models/") for m in offered}  # Google lists models/<id>
        if config.model.removeprefix("models/") not in offered:
            missing.append(f"{config.name} pins {config.model!r}, which the provider no longer "
                           f"offers. Run: uv run gaptrace list-models --provider {config.name} "
                           f"and update GAPTRACE_{config.name.upper()}_MODEL in .env (or clear "
                           "it to drop the provider).")
    if missing:
        raise PinnedModelMissing("Pinned model check failed: " + " ".join(missing))
    return notes
