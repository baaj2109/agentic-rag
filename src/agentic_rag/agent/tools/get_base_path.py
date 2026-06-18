from __future__ import annotations
from rich import print
from agentic_rag.config import settings

async def get_base_path(base_path: str | None = None) -> str:
    """Get the current base directory used for file operations.

    Args:
        base_path: The current path from the agent state (injected automatically).

    Returns:
        The current base directory path.
    """
    path = base_path or settings.file_search_path
    
    # print(f"[bold green] [get base path] setting file search path[/bold green] [gray]{settings.file_search_path}[/gray]")
    # print(f"[bold green] [get base path] base path[/bold green] [gray]{base_path}[/gray]")
    return f"The current base search path is: {path}"
