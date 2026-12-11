from __future__ import annotations

from pathlib import Path

from markitdown import MarkItDown

from agentic_rag.config import settings


def _cache_key(file_path: Path) -> str:
    """Generate a unique, human-readable cache filename from an absolute path."""
    # 將絕對路徑轉為可讀的快取檔名
    return str(file_path).lstrip("/").replace("/", "_")


async def markitdown(path: str, base_path: str | None = None) -> str:
    """Convert a file to Markdown using MarkItDown and save to temp folder.

    The converted file is cached in ``settings.temp_folder/markitdown/``.
    Subsequent calls with the same source path will return the cached version
    as long as the source file's modification time has not changed.

    Args:
        path: Absolute or project-relative path to the file.
        base_path: Optional base path override.

    Returns:
        Path to the converted markdown file followed by a content preview,
        or an error message.
    """
    # 解析根目錄與目標檔案路徑
    root = Path(base_path or settings.file_search_path).expanduser().resolve()
    file_path = Path(path).expanduser()
    if not file_path.is_absolute():
        file_path = (root / path).resolve()
    else:
        file_path = file_path.resolve()

    # 檢查檔案是否在允許的搜尋路徑內
    temp_root = settings.temp_folder.resolve()
    allowed = (
        str(file_path).startswith(str(root) + "/")
        or file_path == root
        or str(file_path).startswith(str(temp_root) + "/")
        or file_path == temp_root
    )
    if not allowed:
        return (
            f"Error: File '{path}' is outside the current base search path ({root}). "
            "If you want to access this file, please call "
            f"`set_base_path(path='{file_path.parent}')` first."
        )

    # 驗證檔案存在且為一般檔案
    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    # 準備快取輸出目錄與輸出路徑
    temp_dir = settings.temp_folder / "markitdown"
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_path = temp_dir / f"{_cache_key(file_path)}.md"

    try:
        if out_path.exists():
            # 比對來源與快取的修改時間
            src_mtime = file_path.stat().st_mtime
            cache_mtime = out_path.stat().st_mtime
            if cache_mtime >= src_mtime:
                # 快取有效，直接讀取並回傳預覽
                md_content = out_path.read_text(encoding="utf-8")
                preview = md_content[:500]
                if len(md_content) > 500:
                    preview += "..."
                return f"Converted to Markdown: {out_path}\n\n{preview}"
    except OSError:
        pass

    try:
        # 使用 MarkItDown 轉換檔案為 Markdown
        converter = MarkItDown()
        result = converter.convert(str(file_path))
        md_content = result.text_content

        # 將轉換結果寫入快取
        out_path.write_text(md_content, encoding="utf-8")

        # 產生內容預覽並回傳
        preview = md_content[:500]
        if len(md_content) > 500:
            preview += "..."
        return f"Converted to Markdown: {out_path}\n\n{preview}"
    except Exception as e:
        return f"Error converting '{path}' to Markdown: {e}"
