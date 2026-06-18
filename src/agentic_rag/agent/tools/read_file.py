from __future__ import annotations

import asyncio
import itertools
from pathlib import Path

from agentic_rag.config import settings
from rich import print

async def read_file(path: str, max_lines: int = 1000, offset: int = 0, base_path: str | None = None) -> str:
    """Read file contents with chunking support for large files.

    Accepts absolute paths or paths relative to ``file_search_base_path``.
    When the file exceeds ``max_lines``, appends a continuation hint with the
    next ``offset`` value.

    Args:
        path: Absolute or project-relative path to the file.
        max_lines: Maximum lines to return per chunk (default: 1000).
        offset: 0-indexed line number to start reading from (default: 0).
        base_path: Optional base path override.

    Returns:
        File contents as a string, with a continuation hint if truncated.
    """
    root = Path(base_path or settings.file_search_path).resolve()
    file_path = Path(path)
    if not file_path.is_absolute():
        # 相對路徑：相對於 file_search_base_path 來解析
        file_path = (root / path).resolve()
    else:
        file_path = file_path.resolve()

    # 安全檢查：確保檔案在允許的搜尋路徑內
    if not str(file_path).startswith(str(root) + "/") and file_path != root:
        return f"Error: File '{path}' is outside the current base search path ({root}). If you want to access this file, please call `set_base_path(path='{file_path.parent}')` first."

    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    def _read_lines(p: Path, start: int, count: int) -> tuple[list[str], bool]:
        with p.open("r", encoding="utf-8") as f:
            # 使用 islice 效率更高，避免 read_text() 一次讀入全檔
            lines = list(itertools.islice(f, start, start + count + 1))
            has_more = len(lines) > count
            if has_more:
                lines = lines[:-1]
            return [line.rstrip("\n") for line in lines], has_more

    try:
        print(f"[bold green] read file[/bold green] [gray]{file_path} [/gray]")
        # 在獨立執行緒執行 IO 密集操作，避免阻塞 Event Loop
        lines, has_more = await asyncio.to_thread(_read_lines, file_path, offset, max_lines)
        
        content = "\n".join(lines)
        end = offset + len(lines)
        # 根據檔案長度和讀取位置，加上續讀提示
        if has_more:
            content += f"\n\n... (showing lines {offset + 1}-{end} — use offset={end} to read next chunk)"
        elif offset > 0:
            content += f"\n\n... (showing lines {offset + 1}-{end} — end of file)"
        return content
    except Exception as e:
        return f"Error reading file '{path}': {e}"
