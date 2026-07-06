from __future__ import annotations

import asyncio
from pathlib import Path

from agentic_rag.config import settings
from rich import print

async def list_files(directory: str = "", base_path: str | None = None) -> str:
    """List files and directories in the project. Defaults to project root.

    Args:
        directory: Subdirectory path relative to project root (e.g. "src", "docs").
        base_path: Optional base path override.

    Returns:
        Newline-separated listing with trailing "/" for directories.
    """
    root = Path(base_path or settings.file_search_path).expanduser().resolve()
    path = (root / directory if directory else root).expanduser().resolve()
    # print(f"[bold green] [list files] setting file search path[/bold green] [gray]{settings.file_search_path}[/gray]")
    # print(f"[bold green] [list files] base path[/bold green] [gray]{base_path}[/gray]")
    print(f"[bold green] [list files] search path[/bold green] [gray]{path}[/gray]")
    if not str(path).startswith(str(root) + "/") and path != root:
        return f"Error: Directory '{directory}' is outside the current base search path ({root}). If you want to access this directory, please call `set_base_path(path='{path}')` first."
    if not path.exists() or not path.is_dir():
        return f"Error: Directory '{path}' does not exist."

    def _get_items(p: Path) -> list[str]:
        return sorted(
            f.name + ("/" if f.is_dir() else "")  # 目錄加上 / 方便區分檔案和資料夾
            for f in p.iterdir()
        )

    try:
        items = await asyncio.to_thread(_get_items, path)
        return "\n".join(items) if items else "Directory is empty."
    except Exception as e:
        return f"Error listing directory: {e}"
