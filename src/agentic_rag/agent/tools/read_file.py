from __future__ import annotations

import asyncio
import itertools
from pathlib import Path

from agentic_rag.config import settings
from rich import print

# 副檔名 → MarkItDown 可處理的非純文字格式
_MARKITDOWN_EXTENSIONS: set[str] = {
    ".pdf",
    ".docx",
    ".doc.xlsx",
    ".xls",
    ".pptx",
    ".ppt",
    # ".epub", ".msg",
    # ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp",
    # ".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg",
    # ".ipynb",
    # ".zip",
}


async def read_file(path: str, max_lines: int = 30, offset: int = 0, base_path: str | None = None) -> str:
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
    root = Path(base_path or settings.file_search_path).expanduser().resolve()
    file_path = Path(path).expanduser()
    if not file_path.is_absolute():
        # 相對路徑：相對於 file_search_base_path 來解析
        file_path = (root / path).resolve()
    else:
        file_path = file_path.resolve()

    # 安全檢查：確保檔案在允許的搜尋路徑內
    temp_root = settings.temp_folder.resolve()
    allowed = (
        str(file_path).startswith(str(root) + "/")
        or file_path == root
        or str(file_path).startswith(str(temp_root) + "/")
        or file_path == temp_root
    )
    if not allowed:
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
        lines, has_more = await asyncio.to_thread(_read_lines, file_path, offset, max_lines)

        content = "\n".join(lines)

        # Strip HTML tags for .html/.htm files to improve LLM comprehension
        if file_path.suffix.lower() in (".html", ".htm"):
            import re

            # Remove <style> and <script> blocks entirely (CSS/JS junk)
            content = re.sub(r"<style[^>]*>.*?</style>", " ", content, flags=re.DOTALL | re.IGNORECASE)
            content = re.sub(r"<script[^>]*>.*?</script>", " ", content, flags=re.DOTALL | re.IGNORECASE)
            # Remove all remaining HTML tags
            content = re.sub(r"<[^>]+>", " ", content)
            # Decode common HTML entities
            content = (
                content.replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", '"')
                .replace("&#39;", "'")
                .replace("&nbsp;", " ")
            )
            content = re.sub(r"\s+", " ", content).strip()

        end = offset + len(lines)
        start_line = offset + 1
        end_line = offset + len(lines)
        if settings.debug:
            print(
                f"[bold green] read file[/bold green] [gray]{file_path}[/gray] [dim](lines {start_line}-{end_line})[/dim]"
            )
        if has_more:
            content += f"\n\n... (showing lines {offset + 1}-{end} — use offset={end} to read next chunk)"
        elif offset > 0:
            content += f"\n\n... (showing lines {offset + 1}-{end} — end of file)"
        return content
    except UnicodeDecodeError:
        ext = file_path.suffix.lower()
        if ext not in _MARKITDOWN_EXTENSIONS:
            return (
                f"Error reading file '{path}': File is not a supported document format. "
                f"Unsupported file extension '{ext}'. "
                f"Supported formats: {', '.join(sorted(_MARKITDOWN_EXTENSIONS))}"
            )

        from agentic_rag.agent.tools.markitdown import markitdown as md_tool

        result = await md_tool(path, base_path)
        if result.startswith("Error"):
            return result
        out_path = result.split("\n\n")[0].replace("Converted to Markdown: ", "")
        return await read_file(out_path, max_lines, offset, base_path)
    except Exception as e:
        return f"Error reading file '{path}': {e}"
