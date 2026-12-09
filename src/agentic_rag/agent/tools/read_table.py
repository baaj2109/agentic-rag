"""read_table - Extract a readable table from an HTML/text file.

Useful for ranking/list questions where the answer lives inside an HTML table.
Falls back gracefully when no table or no matching row is found.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agentic_rag.agent.tools.read_file import read_file
from agentic_rag.config import settings


async def read_table(
    path: str,
    keyword: str = "",
    max_rows: int = 20,
    base_path: str | None = None,
) -> str:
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
    root = Path(base_path or settings.file_search_path).expanduser().resolve()
    file_path = Path(path).expanduser()
    if not file_path.is_absolute():
        file_path = (root / path).resolve()
    else:
        file_path = file_path.resolve()

    # 安全檢查
    temp_root = settings.temp_folder.resolve()
    allowed = (
        str(file_path).startswith(str(root) + "/")
        or file_path == root
        or str(file_path).startswith(str(temp_root) + "/")
        or file_path == temp_root
    )
    if not allowed:
        return f"Error: File '{path}' is outside the current base search path ({root})."
    if not file_path.exists() or not file_path.is_file():
        return f"Error: File '{path}' does not exist or is not a file."

    try:
        html = await asyncio.to_thread(file_path.read_text, encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {e}"

    # 非 HTML：直接交給 read_file
    if file_path.suffix.lower() not in (".html", ".htm"):
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)

    try:
        from bs4 import BeautifulSoup
    except Exception:
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)

    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")
    if not tables:
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)

    kw = (keyword or "").strip().lower()
    out_lines: list[str] = []
    for ti, table in enumerate(tables):
        rows = table.find_all("tr")
        if not rows:
            continue
        # header
        header_cells = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]
        header = " | ".join(header_cells)
        matched_indices: list[int] = []
        for idx, row in enumerate(rows):
            text = row.get_text(" ", strip=True)
            if not kw or kw in text.lower():
                matched_indices.append(idx)
        if not matched_indices and kw:
            continue
        if not matched_indices:
            matched_indices = list(range(min(len(rows), max_rows)))
        # 收集匹配行及其上下文
        selected: set[int] = set()
        for idx in matched_indices:
            for j in range(max(0, idx - 2), min(len(rows), idx + 3)):
                selected.add(j)
        selected_sorted = sorted(selected)[: max_rows + 4]
        out_lines.append(f"--- Table {ti + 1} ---")
        if header:
            out_lines.append(header)
            out_lines.append("-" * len(header))
        for idx in selected_sorted:
            cells = [c.get_text(" ", strip=True) for c in rows[idx].find_all(["th", "td"])]
            out_lines.append(" | ".join(cells))
        out_lines.append("")

    if not out_lines:
        return await read_file(path, max_lines=max_rows * 5, base_path=base_path)
    return "\n".join(out_lines).strip()