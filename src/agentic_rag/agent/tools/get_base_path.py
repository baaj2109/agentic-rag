from __future__ import annotations
from agentic_rag.config import settings


async def get_base_path(base_path: str | None = None) -> str:
    """Get the current base directory used for file operations.

    Args:
        base_path: The current path from the agent state (injected automatically).

    Returns:
        The current base directory path.
    """
    path = base_path or settings.file_search_path  # 優先使用傳入路徑，否則使用設定的預設路徑

    # print(f"[bold green] [get base path] setting file search path[/bold green] [gray]{settings.file_search_path}[/gray]")
    # print(f"[bold green] [get base path] base path[/bold green] [gray]{base_path}[/gray]")
    # 回傳目前的基礎搜尋路徑
    return f"The current base search path is: {path}"
