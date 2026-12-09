from __future__ import annotations

from agentic_rag.config import Settings
import os


def _fresh_settings(**kwargs):
    """建立一個只從 OS env（不含 .env）讀取的 Settings 實例。"""
    # 暫時移除會干擾的 .env 變數，避免 pydantic-settings 從 .env 吃到覆寫值
    poisoned = {}
    for key in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "OLLAMA_MODEL",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "VECTOR_STORE_TYPE",
        "CHROMA_PERSIST_DIR",
        "API_HOST",
        "API_PORT",
        "LANGFUSE_ENABLED",
        "DSPY_ENABLED",
        "FILE_SEARCH_PATH",
    ):
        if key in os.environ:
            poisoned[key] = os.environ.pop(key)
    try:
        return Settings(_env_file=None, **kwargs)
    finally:
        os.environ.update(poisoned)


def test_default_llm_provider():
    s = _fresh_settings()
    assert s.llm_provider == "opencode"


def test_default_llm_model():
    s = _fresh_settings()
    assert s.llm_model == "gpt-4o"


def test_default_ollama_model():
    s = _fresh_settings()
    # assert s.ollama_model == "gemma4:12b-mlx"
    assert s.ollama_model == "qwen3:14b"


def test_default_embedding():
    s = _fresh_settings()
    assert s.embedding_provider == "local"
    assert s.embedding_model == "all-MiniLM-L6-v2"


def test_default_vector_store():
    s = _fresh_settings()
    assert s.vector_store_type == "local"


def test_default_chunk_settings():
    s = _fresh_settings()
    assert s.chroma_persist_dir == "./chroma_db"
    assert s.api_host == "0.0.0.0"
    assert s.api_port == 8000


def test_settings_with_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-3-5-sonnet-20240620")
    monkeypatch.delenv("FILE_SEARCH_PATH", raising=False)
    s = Settings(_env_file=None)
    assert s.llm_provider == "anthropic"
    assert s.llm_model == "claude-3-5-sonnet-20240620"
