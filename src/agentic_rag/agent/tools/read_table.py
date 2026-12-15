"""read_table - Extract a readable table from an HTML/text file.

Useful for ranking/list questions where the answer lives inside an HTML table.
Falls back gracefully when no table or no matching row is found.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agentic_rag.agent.tools.read_file import _is_path_allowed, _resolve_read_path, read_file
from agentic_rag.config import settings


async def _read_file_fallback(path: str, max_rows: int, base_path: str | None) -> str:
    """無表格 / 非 HTML / 解析失敗時回退到 ``read_file``（讀 ``max_rows * 5`` 行）。"""
    return await read_file(path, max_lines=max_rows * 5, base_path=base_path)


def _matching_row_indices(rows: list, kw: str) -> list[int]:
    """找出包含關鍵字的列索引；``kw`` 為空時全部列都算命中。"""
    matched: list[int] = []
    for idx, row in enumerate(rows):
        text = row.get_text(" ", strip=True)
        if not kw or kw in text.lower():  # 無關鍵字時全選
            matched.append(idx)
    return matched


def _format_table(table, ti: int, kw: str, max_rows: int) -> list[str]:
    """把單一 ``<table>`` 轉成純文字行（表頭 + 命中列上下文）。

    命中列會連同上下各 2 列一起輸出；有關鍵字但完全沒命中時回傳空清單
    （由呼叫端決定是否跳過此表）。
    """
    rows = table.find_all("tr")  # 取得所有列
    if not rows:
        return []
    # header
    header_cells = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]  # 第一列作為表頭
    header = " | ".join(header_cells)
    matched_indices = _matching_row_indices(rows, kw)  # 找出包含關鍵字的列
    if not matched_indices and kw:  # 有關鍵字但無匹配則跳過此表
        return []
    if not matched_indices:  # 無關鍵字時取前 max_rows 列
        matched_indices = list(range(min(len(rows), max_rows)))
    # 收集匹配行及其上下文
    selected: set[int] = set()
    for idx in matched_indices:
        for j in range(max(0, idx - 2), min(len(rows), idx + 3)):  # 匹配列上下各 2 列作為上下文
            selected.add(j)
    selected_sorted = sorted(selected)[: max_rows + 4]  # 限制輸出行數
    out_lines = [f"--- Table {ti + 1} ---"]
    if header:
        out_lines.append(header)
        out_lines.append("-" * len(header))  # 表頭分隔線
    for idx in selected_sorted:
        cells = [c.get_text(" ", strip=True) for c in rows[idx].find_all(["th", "td"])]  # 取得儲存格文字
        out_lines.append(" | ".join(cells))
    out_lines.append("")
    return out_lines


def _extract_tables(soup, keyword: str, max_rows: int) -> list[str]:
    """遍歷文件中所有 ``<table>``，輸出命中關鍵字的純文字表格。"""
    kw = (keyword or "").strip().lower()  # 關鍵字轉小寫並去空白
    out_lines: list[str] = []
    for ti, table in enumerate(soup.find_all("table")):  # 遍歷每個表格
        out_lines.extend(_format_table(table, ti, kw, max_rows))
    return out_lines


async def read_table(path: str, keyword: str = "", max_rows: int = 20, base_path: str | None = None) -> str:
    """Read an HTML file and extract table rows matching *keyword*.

    Args:
        path: File path (absolute or relative to base_path).
        keyword: Case-insensitive substring to locate relevant rows.
        max_rows: Maximum number of rows to return around the match.
        base_path: Optional base path override.

    Returns:
        Plain-text table (header + matching rows with context), or an error
        message / fallback to read_file when no table is found.
    """
    root = Path(base_path or settings.file_search_path).expanduser().resolve()  # 解析根搜尋路徑
    file_path = _resolve_read_path(path, root)  # 解析檔案絕對路徑

    # 安全檢查
    if not _is_path_allowed(file_path, root):
        return f"Error: File '{path}' is outside the current base search path ({root})."
    if not file_path.exists() or not file_path.is_file():  # 檔案不存在或非檔案
        return f"Error: File '{path}' does not exist or is not a file."

    try:
        html = await asyncio.to_thread(file_path.read_text, encoding="utf-8")  # 讀取檔案內容
    except Exception as e:
        return f"Error reading file: {e}"

    # 非 HTML：直接交給 read_file
    if file_path.suffix.lower() not in (".html", ".htm"):  # 非 HTML 檔案交由 read_file 處理
        return await _read_file_fallback(path, max_rows, base_path)

    try:
        from bs4 import BeautifulSoup
    except Exception:  # BeautifulSoup 不可用時回退
        return await _read_file_fallback(path, max_rows, base_path)

    soup = BeautifulSoup(html, "html.parser")  # 解析 HTML
    if not soup.find_all("table"):  # 無表格時回退
        return await _read_file_fallback(path, max_rows, base_path)

    out_lines = _extract_tables(soup, keyword, max_rows)  # 抽取所有命中表格
    if not out_lines:  # 無輸出時回退 read_file
        return await _read_file_fallback(path, max_rows, base_path)
    return "\n".join(out_lines).strip()  # 組合最終輸出
