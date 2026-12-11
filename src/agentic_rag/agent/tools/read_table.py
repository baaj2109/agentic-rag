"""read_table - Extract a readable table from an HTML/text file.

Useful for ranking/list questions where the answer lives inside an HTML table.
Falls back gracefully when no table or no matching row is found.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agentic_rag.agent.tools.read_file import read_file
from agentic_rag.config import settings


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
    file_path = Path(path).expanduser()
    if not file_path.is_absolute():
        file_path = (root / path).resolve()  # 相對路徑解析
    else:
        file_path = file_path.resolve()  # 絕對路徑標準化

    # 安全檢查
    temp_root = settings.temp_folder.resolve()  # 解析暫存資料夾
    allowed = (
        str(file_path).startswith(str(root) + "/")  # 在根路徑內
        or file_path == root
        or str(file_path).startswith(str(temp_root) + "/")  # 或在暫存路徑內
        or file_path == temp_root
    )
    if not allowed:
        return f"Error: File '{path}' is outside the current base search path ({root})."
    if not file_path.exists() or not file_path.is_file():  # 檔案不存在或非檔案
        return f"Error: File '{path}' does not exist or is not a file."

    try:
        html = await asyncio.to_thread(file_path.read_text, encoding="utf-8")  # 讀取檔案內容
    except Exception as e:
        return f"Error reading file: {e}"

    # 非 HTML：直接交給 read_file
    if file_path.suffix.lower() not in (".html", ".htm"):  # 非 HTML 檔案交由 read_file 處理
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)

    try:
        from bs4 import BeautifulSoup
    except Exception:  # BeautifulSoup 不可用時回退
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)

    soup = BeautifulSoup(html, "html.parser")  # 解析 HTML
    tables = soup.find_all("table")  # 取得所有表格
    if not tables:
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)  # 無表格時回退

    kw = (keyword or "").strip().lower()  # 關鍵字轉小寫並去空白
    out_lines: list[str] = []
    for ti, table in enumerate(tables):  # 遍歷每個表格
        rows = table.find_all("tr")  # 取得所有列
        if not rows:
            continue
        # header
        header_cells = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]  # 第一列作為表頭
        header = " | ".join(header_cells)
        matched_indices: list[int] = []
        for idx, row in enumerate(rows):  # 找出包含關鍵字的列
            text = row.get_text(" ", strip=True)
            if not kw or kw in text.lower():  # 無關鍵字時全選
                matched_indices.append(idx)
        if not matched_indices and kw:  # 有關鍵字但無匹配則跳過此表
            continue
        if not matched_indices:  # 無關鍵字時取前 max_rows 列
            matched_indices = list(range(min(len(rows), max_rows)))
        # 收集匹配行及其上下文
        selected: set[int] = set()
        for idx in matched_indices:
            for j in range(max(0, idx - 2), min(len(rows), idx + 3)):  # 匹配列上下各 2 列作為上下文
                selected.add(j)
        selected_sorted = sorted(selected)[: max_rows + 4]  # 限制輸出行數
        out_lines.append(f"--- Table {ti + 1} ---")
        if header:
            out_lines.append(header)
            out_lines.append("-" * len(header))  # 表頭分隔線
        for idx in selected_sorted:
            cells = [c.get_text(" ", strip=True) for c in rows[idx].find_all(["th", "td"])]  # 取得儲存格文字
            out_lines.append(" | ".join(cells))
        out_lines.append("")

    if not out_lines:  # 無輸出時回退 read_file
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)
    return "\n".join(out_lines).strip()  # 組合最終輸出
