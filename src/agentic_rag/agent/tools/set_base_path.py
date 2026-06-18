from __future__ import annotations
from rich import print
from pathlib import Path

async def set_base_path(path: str) -> str:
    """Update the base directory for all subsequent file operations.

    Args:
        path: The absolute path to the new directory.

    Returns:
        Confirmation message or error.
    """
    p = Path(path).resolve()
    if not p.exists():
        return f"Error: Directory '{path}' does not exist."
    if not p.is_dir():
        return f"Error: '{path}' is not a directory."
    
    # print(f"[bold green] [set base path]path[/bold green] [gray]{p}[/gray]")
    return f"Success: Base search path has been changed to {p}. All subsequent file tool calls will be relative to this path."
