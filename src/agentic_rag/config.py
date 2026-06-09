from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from .env file with Pydantic validation.

    All fields can be overridden via environment variables or a .env file.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e2b-mlx"

    embedding_provider: str = "local"
    embedding_model: str = "all-MiniLM-L6-v2"

    vector_store_type: str = "local"
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_persist_dir: str = "./chroma_db"

    checkpoint_type: str = "memory"
    postgres_uri: str = ""

    #file_search_path: str = "."
    file_search_path: str = "/Users/kehwaweng/Documents/ragflow"
    file_search_glob: str = "**/*"

    dspy_enabled: bool = False

    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
