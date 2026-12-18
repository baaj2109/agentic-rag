from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve .env relative to the project root so settings load regardless of the
# current working directory (e.g. when invoking the CLI from another folder).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _PROJECT_ROOT / ".env"
if not _ENV_FILE.is_file():
    _ENV_FILE = Path(".env")


class Settings(BaseSettings):
    """Application configuration loaded from .env file with Pydantic validation.

    All fields can be overridden via environment variables or a .env file.
    """

    model_config = SettingsConfigDict(env_file=str(_ENV_FILE), env_file_encoding="utf-8", extra="ignore", env_prefix="")

    # === LLM 設定 ===
    llm_provider: str = "opencode"  # openai / anthropic / ollama / openrouter / gemini / opencode
    llm_model: str = "gpt-4o"

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    openrouter_api_key: str = ""
    gemini_api_key: str = ""
    nvidia_api_key: str = ""

    # Gemini（Google AI）
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    # Ollama（本地 LLM）
    ollama_base_url: str = "http://localhost:11434"
    # ollama_model: str = "gemma4:12b-mlx"
    ollama_model: str = "qwen3:14b"

    opencode_api_key: str = ""
    opencode_model: str = "big-pickle"
    opencode_base_url: str = "https://opencode.ai/zen/go/v1"

    # === 向量嵌入設定 ===
    embedding_provider: str = "local"  # local / openai / ollama
    embedding_model: str = "all-MiniLM-L6-v2"

    # === 向量資料庫（ChromaDB）設定 ===
    vector_store_type: str = "local"  # local / http
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_persist_dir: str = "./chroma_db"

    # === 狀態檢查點 ===
    checkpoint_type: str = "memory"  # memory / postgres
    postgres_uri: str = ""

    # === 檔案搜尋路徑（Agent 可在哪個目錄下找檔案） ===
    # file_search_path: str = "/Users/kehwaweng/Documents/ragflow"
    # file_search_path: str = "/Users/kehwaweng/Documents/agentic_rag"
    file_search_path: str = "/Users/kehwaweng/.cache/agentic_rag/frames_wiki"
    file_search_glob: str = "**/*"

    # === DSPy 開關 ===
    dspy_enabled: bool = False

    # === Debug 模式 ===
    debug: bool = False

    # === Langfuse 觀測（LLM 可觀測性） ===
    langfuse_enabled: bool = True
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_base_url: str = ""  # 從 LANGFUSE_BASE_URL 讀取（與 Langfuse SDK 相容）

    # === Graph 設定（見 agent/graph_spec.py 的 GraphSpec）===
    agent_profile: str = ""  # profiles/<name>.yaml
    agent_disabled_nodes: str = ""  # 逗號分隔，例如 "reflect,auto_decompose"
    agent_disabled_tools: str = ""  # 逗號分隔，例如 "ask_user"
    agent_rewrite_enabled: bool = False  # false = 不改寫問題，直接進 planner
    # 改寫驗證：off = 不驗證 | heuristic = 只用確定性檢查 | verify = 檢查 + LLM 裁判仲裁
    agent_rewrite_verify: str = "verify"
    agent_rewrite_verify_retries: int = 1  # 帶原因重試幾次後才退回原問題

    # === API 伺服器 ===
    api_host: str = "0.0.0.0"  # nosec B104
    api_port: int = 8000

    # === Temp Folder ===
    temp_folder: Path = Path.home() / ".cache" / "agentic_rag"


settings = Settings()
