from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config import PROFILES, Settings, config_hash

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


def make_settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type]


def test_fast_profile_matches_addendum_a3() -> None:
    fast = PROFILES["fast"]
    assert fast.discovery_candidates_per_domain == 100
    assert fast.include_gold_papers is False
    assert fast.passages_per_condition == 10
    assert fast.query_expansions_per_condition == 0
    assert fast.samples_per_judgment == 1
    assert fast.second_opinion is False
    assert fast.extraction_temperature == 0.0


def test_full_profile_matches_addendum_a3() -> None:
    full = PROFILES["full"]
    assert full.discovery_candidates_per_domain == 200
    assert full.include_gold_papers is True
    assert full.passages_per_condition == 30
    assert full.query_expansions_per_condition == 4
    assert full.samples_per_judgment == 3
    assert full.majority_vote is True
    assert full.disagreement_gives_undetermined is True
    assert full.second_opinion is True
    assert full.judgment_temperature == 0.5
    assert full.extraction_temperature == 0.0


def test_extra_call_priority_order() -> None:
    expected = (
        "second_opinion",
        "three_samples",
        "deeper_retrieval_and_query_expansion",
        "wider_e4_section_coverage",
    )
    assert PROFILES["full"].extra_call_priority == expected


def test_retrieval_depths_match_addendum_b9() -> None:
    fast, full = PROFILES["fast"], PROFILES["full"]
    assert (fast.rerank_top_k, fast.return_top_k) == (50, 20)
    assert (full.rerank_top_k, full.return_top_k) == (100, 30)


def test_fast_profile_llm_and_e4_caps_match_addendum_3() -> None:
    fast = PROFILES["fast"]
    assert fast.max_llm_calls == 400 and fast.e4_chunks_per_paper == 12


def test_profile_selected_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GAPTRACE_PROFILE", "full")
    assert make_settings().depth.name == "full"


def test_unknown_profile_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GAPTRACE_PROFILE", "turbo")
    with pytest.raises(ValidationError):
        make_settings()


def test_comma_separated_keys_per_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gk-one, gk-two,,gk-three ")
    provider = make_settings().provider_config("groq")
    assert [k.get_secret_value() for k in provider.keys] == ["gk-one", "gk-two", "gk-three"]


def test_budgets_and_models_per_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GAPTRACE_CEREBRAS_MODEL", "pinned-model-id")
    monkeypatch.setenv("GAPTRACE_CEREBRAS_DAILY_REQUESTS", "1000")
    monkeypatch.setenv("GAPTRACE_CEREBRAS_DAILY_TOKENS", "500000")
    provider = make_settings().provider_config("cerebras")
    assert provider.model == "pinned-model-id"
    assert provider.daily_requests == 1000
    assert provider.daily_tokens == 500000


def test_all_four_providers_configured_as_data() -> None:
    settings = make_settings()
    names = [settings.provider_config(n).name for n in
             ("groq", "cerebras", "google_ai_studio", "openrouter")]
    assert names == ["groq", "cerebras", "google_ai_studio", "openrouter"]
    assert settings.provider_config("google_ai_studio").base_url.endswith("/openai")


def test_keys_never_in_repr_public_dict_or_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret-value-1")
    first = make_settings()
    assert "or-secret-value-1" not in repr(first)
    assert "or-secret-value-1" not in str(first.public_dict())
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret-value-2")
    assert config_hash(make_settings()) == config_hash(first)


def test_env_example_copied_as_is_loads_defaults(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(ENV_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.profile == "fast"
    assert settings.database_url.startswith("postgresql+psycopg://")
    assert settings.provider_config("groq").daily_requests is None
    assert settings.provider_config("groq").keys == []


def test_config_hash_ignores_storage_and_hides_the_db_password() -> None:
    a = make_settings(database_url="postgresql+psycopg://u:secret-pw@localhost:5432/one")
    b = make_settings(database_url="postgresql+psycopg://u:other@localhost:5432/two",
                      runs_dir=Path("elsewhere"))
    assert config_hash(a) == config_hash(b)
    assert "secret-pw" not in str(a.public_dict())
    assert config_hash(make_settings(relevance_min_score=0.9)) != config_hash(a)


def test_database_url_and_embedding_dim_defaults() -> None:
    settings = make_settings()
    assert settings.database_url.startswith("postgresql+psycopg://")
    assert settings.embedding_dim == 768
