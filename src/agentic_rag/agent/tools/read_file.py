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
    ".xlsx",
    ".xls",
    ".pptx",
    ".ppt",
    # ".epub", ".msg",
    # ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp",
    # ".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg",
    # ".ipynb",
    # ".zip",
}


def _resolve_read_path(path: str, root: Path) -> Path:
    """把 ``path`` 解析為絕對路徑：相對路徑以 ``root``（base search path）為基準。"""
    file_path = Path(path).expanduser()  # 展開使用者家目錄符號
    if not file_path.is_absolute():
        # 相對路徑：相對於 file_search_base_path 來解析
        return (root / path).resolve()
    return file_path.resolve()  # 絕對路徑標準化


def _is_path_allowed(file_path: Path, root: Path) -> bool:
    """安全檢查：檔案必須位於允許的搜尋根路徑或暫存資料夾內。"""
    temp_root = settings.temp_folder.resolve()  # 解析暫存資料夾路徑
    return (
        str(file_path).startswith(str(root) + "/")  # 檔案在根路徑底下
        or file_path == root
        or str(file_path).startswith(str(temp_root) + "/")  # 或在暫存路徑底下
        or file_path == temp_root
    )


def _read_lines(p: Path, start: int, count: int) -> tuple[list[str], bool]:
    """用 ``islice`` 只讀需要的行（避免 read_text 一次讀入全檔）。

    Returns:
        (行列表, 是否還有更多內容)；多讀的一行會被移除。
    """
    with p.open("r", encoding="utf-8") as f:  # 以 UTF-8 開啟檔案
        lines = list(itertools.islice(f, start, start + count + 1))  # 只切出需要的行數
        has_more = len(lines) > count  # 是否還有更多內容
        if has_more:
            lines = lines[:-1]  # 移除多讀的一行
        return [line.rstrip("\n") for line in lines], has_more  # 去除換行符並回傳


def _strip_html(content: str) -> str:
    """清掉 HTML ``<style>``/``<script>`` 區塊、其餘標籤與常見 entities，並壓縮空白。"""
    import re

    content = re.sub(r"<style[^>]*>.*?</style>", " ", content, flags=re.DOTALL | re.IGNORECASE)  # 移除 style 區塊
    content = re.sub(r"<script[^>]*>.*?</script>", " ", content, flags=re.DOTALL | re.IGNORECASE)  # 移除 script 區塊
    content = re.sub(r"<[^>]+>", " ", content)  # 移除其餘 HTML 標籤
    # Decode common HTML entities
    content = (
        content.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
    )
    return re.sub(r"\s+", " ", content).strip()  # 壓縮空白並去除前後空白


def _format_file_chunk(file_path: Path, lines: list[str], offset: int, has_more: bool) -> str:
    """組合 read_file 的輸出：HTML 清理 → 除錯印出 → 續讀/檔尾提示。"""
    content = "\n".join(lines)  # 將行列表組合成字串

    # Strip HTML tags for .html/.htm files to improve LLM comprehension
    if file_path.suffix.lower() in (".html", ".htm"):  # HTML 檔案需清理標籤
        content = _strip_html(content)

    end = offset + len(lines)
    start_line = offset + 1
    end_line = offset + len(lines)
    if settings.debug:  # 除錯模式下印出讀取資訊
        print(
            f"[bold green] read file[/bold green] [gray]{file_path}[/gray] [dim](lines {start_line}-{end_line})[/dim]"
        )
    if has_more:  # 還有更多內容時附加續讀提示
        content += f"\n\n... (showing lines {offset + 1}-{end} — use offset={end} to read next chunk)"
    elif offset > 0:  # 已讀到檔尾
        content += f"\n\n... (showing lines {offset + 1}-{end} — end of file)"
    return content


async def _markitdown_fallback(path: str, file_path: Path, max_lines: int, offset: int, base_path: str | None) -> str:
    """``UnicodeDecodeError`` 時的後備：支援格式走 MarkItDown 轉 Markdown 後遞迴讀取。"""
    ext = file_path.suffix.lower()
    if ext not in _MARKITDOWN_EXTENSIONS:  # 不支援的格式直接回錯誤
        return (
            f"Error reading file '{path}': File is not a supported document format. "
            f"Unsupported file extension '{ext}'. "
            f"Supported formats: {', '.join(sorted(_MARKITDOWN_EXTENSIONS))}"
        )

    from agentic_rag.agent.tools.markitdown import markitdown as md_tool

    result = await md_tool(path, base_path)  # 呼叫 MarkItDown 轉為 Markdown
    if result.startswith("Error"):
        return result
    out_path = result.split("\n\n")[0].replace("Converted to Markdown: ", "")  # 解析輸出檔路徑
    return await read_file(out_path, max_lines, offset, base_path)  # 遞迴讀取轉換後的檔案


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
    root = Path(base_path or settings.file_search_path).expanduser().resolve()  # 解析允許的根搜尋路徑
    file_path = _resolve_read_path(path, root)  # 解析檔案絕對路徑

    # 安全檢查：確保檔案在允許的搜尋路徑內
    if not _is_path_allowed(file_path, root):
        return f"Error: File '{path}' is outside the current base search path ({root}). If you want to access this file, please call `set_base_path(path='{file_path.parent}')` first."

    if not file_path.exists():  # 檔案不存在時回傳錯誤
        return f"Error: File '{path}' does not exist."
    if not file_path.is_file():  # 非檔案（例如目錄）時回傳錯誤
        return f"Error: '{path}' is not a file."

    try:
        lines, has_more = await asyncio.to_thread(_read_lines, file_path, offset, max_lines)  # 在執行緒中讀取檔案行
        return _format_file_chunk(file_path, lines, offset, has_more)  # 組合輸出
    except UnicodeDecodeError:  # 非文字編碼，嘗試用 MarkItDown 轉換
        return await _markitdown_fallback(path, file_path, max_lines, offset, base_path)
    except Exception as e:
        return f"Error reading file '{path}': {e}"  # 其他例外回傳錯誤訊息
