from __future__ import annotations

from pathlib import Path

from agentic_rag.config import settings


async def list_files(directory: str = "") -> str:
    """List files and directories in the project. Defaults to project root.

    Args:
        directory: Subdirectory path relative to project root (e.g. "src", "docs").

    Returns:
        Newline-separated listing with trailing "/" for directories.
    """
    root = Path(settings.file_search_path).resolve()
    path = (root / directory if directory else root).resolve()
    if not str(path).startswith(str(root) + "/") and path != root:
        return f"Error: Directory '{directory}' is outside the allowed search path."
    if not path.exists() or not path.is_dir():
        return f"Error: Directory '{path}' does not exist."
    items = sorted(
        f.name + ("/" if f.is_dir() else "")  # 目錄加上 / 方便區分檔案和資料夾
        for f in path.iterdir()
    )
    return "\n".join(items) if items else "Directory is empty."
