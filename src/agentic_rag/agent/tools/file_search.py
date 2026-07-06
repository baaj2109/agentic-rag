from __future__ import annotations

import subprocess
from pathlib import Path

from agentic_rag.config import settings


async def file_search(pattern: str, glob: str | None = None, base_path: str | None = None) -> str:
    """Search file contents with ripgrep, supports regex and glob filtering.

    First runs a count query to summarise matches per file, then retrieves
    full context lines. Large results are compacted into an API-route summary
    when route-like patterns are detected.

    Args:
        pattern: Regex pattern to search for (e.g. ``"manager\\.route"``).
        glob: Optional file glob filter (e.g. ``"*.py"``).
        base_path: Optional base path override.

    Returns:
        Search summary with file-level match counts and context lines.
    """
    root = Path(base_path or settings.file_search_path).expanduser().resolve()
    search_path = Path(base_path or settings.file_search_path).expanduser()
    if not search_path.exists():
        return f"Search path '{search_path}' does not exist."

    # 安全檢查：確保搜尋路徑在允許範圍內
    if not str(search_path).startswith(str(root) + "/") and search_path != root:
        return f"Error: Search path is outside the current base search path ({root}). If you want to search this directory, please call `set_base_path(path='{search_path}')` first."

    # 安全檢查：強化的 ReDoS 防護
    if len(pattern) > 200:
        return "Error: Search pattern too long (max 200 chars)."

    # 檢查 branch (alternations) 數量
    if pattern.count('|') > 10:
        return "Error: Too many alternations in regex pattern."

    # 檢查巢狀括號深度
    depth = 0
    max_depth = 0
    for char in pattern:
        if char == '(':
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ')':
            depth -= 1
    if max_depth > 5:
        return "Error: Regex pattern too complex (nested depth > 5)."

    def _rg_args(extra: list[str] | None = None) -> list[str]:
        cmd = [
            "rg", "--color", "never", "--no-ignore",
            "--max-columns", "500",  # 防止長行消耗過多資源
            # 排除建置產出和第三方套件目錄，避免雜訊
            "--glob", "!**/node_modules/**",
            "--glob", "!**/__pycache__/**",
            "--glob", "!**/.*/**",
            "--glob", "!**/web/dist/**",
            "--glob", "!*.map",
            "--glob", "!*.min.*",
        ]
        if extra:
            cmd.extend(extra)
        if glob:
            cmd.extend(["--glob", glob])
        cmd.append("--")
        cmd.append(pattern)
        cmd.append(str(search_path))
        return cmd

    try:
        count_result = subprocess.run(
            _rg_args(["--count-matches"]),
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Search timed out after 30 seconds."
    except FileNotFoundError:
        return "ripgrep (rg) is not installed. Install it with: brew install ripgrep"

    if count_result.returncode == 1 and not count_result.stdout:
        # rg 回傳 1 代表比對失敗（無結果），不是真正的錯誤
        return f"[FILE SEARCH] No matches found for pattern: {pattern} in {search_path}"

    file_counts = []
    for line in count_result.stdout.strip().split("\n"):
        if ":" in line:
            fname, count = line.rsplit(":", 1)
            file_counts.append((fname.strip(), count.strip()))

    summary_lines = [f"  {f} ({c} matches)" for f, c in file_counts]
    summary = f"[FILE SEARCH] Found matches for '{pattern}' across {len(file_counts)} files:\n" + "\n".join(summary_lines)

    try:
        detail_result = subprocess.run(
            _rg_args(["--line-number", "--context", "2"]),
            capture_output=True, text=True, timeout=30,
        )
        output = detail_result.stdout
    except subprocess.TimeoutExpired:
        return summary + "\n\n(detail timed out, use --glob to search a specific file)"

    COMPACT_LIMIT = 16_000
    if len(output) > COMPACT_LIMIT:
        # 輸出過長時改用精簡模式：只保留行號和內容，捨棄 context 行
        compact_result = subprocess.run(
            _rg_args(["--line-number"]),
            capture_output=True, text=True, timeout=30,
        )
        compact = compact_result.stdout if compact_result.returncode == 0 else output[:COMPACT_LIMIT]

        lines = compact.strip().split("\n")
        per_file: dict[str, list[str]] = {}
        for line in lines:
            if ":" in line:
                fname, rest = line.split(":", 1)
                per_file.setdefault(fname, []).append(rest.strip())

        blocks = []
        for fname, matches in per_file.items():
            short = fname.replace(str(search_path), "")
            lines_out = "\n".join(f"  {m}" for m in matches[:20])
            if len(matches) > 20:
                lines_out += f"\n  ... and {len(matches) - 20} more matches"
            blocks.append(f"  {short}:\n{lines_out}")
        compact_output = "\n\n".join(blocks)

        if len(compact_output) > COMPACT_LIMIT:
            compact_output = compact_output[:COMPACT_LIMIT] + "\n\n... (results truncated)"

        return summary + compact_output

    return summary + "\n\n" + output
