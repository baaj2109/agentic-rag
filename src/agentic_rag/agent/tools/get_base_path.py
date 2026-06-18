from __future__ import annotations
from agentic_rag.config import settings

async def get_base_path(base_path: str | None = None) -> str:
    """Get the current base directory used for file operations.

    Args:
        base_path: The current path from the agent state (injected automatically).

    Returns:
        The current base directory path.
    """
    path = base_path or settings.file_search_path
    return f"The current base search path is: {path}"
