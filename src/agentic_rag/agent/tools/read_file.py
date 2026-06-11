from __future__ import annotations

from pathlib import Path

from agentic_rag.config import settings


async def read_file(path: str, max_lines: int = 1000, offset: int = 0) -> str:
    """Read file contents with chunking support for large files.

    Accepts absolute paths or paths relative to ``file_search_base_path``.
    When the file exceeds ``max_lines``, appends a continuation hint with the
    next ``offset`` value.

    Args:
        path: Absolute or project-relative path to the file.
        max_lines: Maximum lines to return per chunk (default: 1000).
        offset: 0-indexed line number to start reading from (default: 0).

    Returns:
        File contents as a string, with a continuation hint if truncated.
    """
    file_path = Path(path)
    if not file_path.is_absolute():
        # 相對路徑：相對於 file_search_base_path 來解析
        alt = Path(settings.file_search_path).resolve() / path
        if alt.exists():
            file_path = alt
    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    if not file_path.is_file():
        return f"Error: '{path}' is not a file."
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
        total = len(lines)
        end = offset + max_lines
        selected = lines[offset:end]
        content = "\n".join(selected)
        # 根據檔案長度和讀取位置，加上續讀提示
        if end < total:
            content += f"\n\n... (showing lines {offset + 1}-{end} of {total} — use offset={end} to read next chunk)"
        elif offset > 0:
            content += f"\n\n... (showing lines {offset + 1}-{total} of {total} — end of file)"
        elif total > max_lines:
            content += f"\n\n... (showing first {max_lines} of {total} lines — use offset={max_lines} to read next chunk)"
        return content
    except Exception as e:
        return f"Error reading file '{path}': {e}"
