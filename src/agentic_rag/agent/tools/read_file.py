from __future__ import annotations

from pathlib import Path

from agentic_rag.config import settings


async def read_file(path: str, max_lines: int = 200) -> str:
    file_path = Path(path)
    if not file_path.is_absolute():
        alt = Path(settings.file_search_path).resolve() / path
        if alt.exists():
            file_path = alt
    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    if not file_path.is_file():
        return f"Error: '{path}' is not a file."
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
        if len(lines) > max_lines:
            content = "\n".join(lines[:max_lines])
            content += f"\n\n... (file truncated, showing {max_lines} of {len(lines)} lines)"
        else:
            content = "\n".join(lines)
        return content
    except Exception as e:
        return f"Error reading file '{path}': {e}"
