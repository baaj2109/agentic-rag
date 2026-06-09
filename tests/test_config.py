from __future__ import annotations

from agentic_rag.config import settings


def test_default_llm_provider():
    assert settings.llm_provider == "openai"


def test_default_llm_model():
    assert settings.llm_model == "gpt-4o"


def test_default_ollama_model():
    assert settings.ollama_model == "llama3"


def test_default_embedding():
    assert settings.embedding_provider == "local"
    assert settings.embedding_model == "all-MiniLM-L6-v2"


def test_default_vector_store():
    assert settings.vector_store_type == "local"


def test_default_chunk_settings():
    assert settings.chroma_persist_dir == "./chroma_db"
    assert settings.api_host == "0.0.0.0"
    assert settings.api_port == 8000


def test_settings_with_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-3-5-sonnet-20240620")
    from agentic_rag.config import Settings
    s = Settings()
    assert s.llm_provider == "anthropic"
    assert s.llm_model == "claude-3-5-sonnet-20240620"
