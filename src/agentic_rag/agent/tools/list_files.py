from __future__ import annotations

from pathlib import Path

from agentic_rag.config import settings


async def list_files(directory: str = "") -> str:
    root = Path(settings.file_search_path).resolve()
    path = root / directory if directory else root
    if not path.exists() or not path.is_dir():
        return f"Error: Directory '{path}' does not exist."
    items = sorted(
        f.name + ("/" if f.is_dir() else "")
        for f in path.iterdir()
    )
    return "\n".join(items) if items else "Directory is empty."
