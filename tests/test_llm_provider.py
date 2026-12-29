"""Provider choice (Groq or Azure) in graph/llm.py. No network: clients are only constructed."""

import pytest

from graph import llm as llm_module

ENV_NAMES = ["LLM_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL", "AZURE_OPENAI_ENDPOINT",
             "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_VERSION", "AZURE_OPENAI_CHAT_DEPLOYMENT"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    llm_module.get_llm.cache_clear()
    yield
    llm_module.get_llm.cache_clear()


def test_groq_is_chosen_when_only_a_groq_key_exists(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert llm_module.get_provider() == "groq"


def test_azure_is_the_fallback_without_a_groq_key():
    assert llm_module.get_provider() == "azure"


def test_explicit_provider_wins(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "azure")
    assert llm_module.get_provider() == "azure"


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "somewhere-else")
    with pytest.raises(ValueError):
        llm_module.get_provider()


def test_groq_client_uses_the_default_model_and_temperature(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    client = llm_module.get_llm(0.7)
    assert client.model_name == "openai/gpt-oss-120b"
    assert client.temperature == 0.7
    assert llm_module.get_model_label() == "groq:openai/gpt-oss-120b"


def test_groq_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    assert llm_module.get_llm(0.0).model_name == "llama-3.3-70b-versatile"


def test_groq_without_a_key_fails_with_a_clear_message(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm_module.get_llm(0.0)


def test_azure_client_is_built_when_selected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "azure")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "my-deployment")
    client = llm_module.get_llm(0.0)
    assert type(client).__name__ == "AzureChatOpenAI"
    assert llm_module.get_model_label() == "azure:my-deployment"
