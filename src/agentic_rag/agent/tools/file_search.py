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
    search_path = Path(base_path or settings.file_search_path).expanduser().resolve()
    root = search_path
    if not search_path.exists():
        return f"Search path '{search_path}' does not exist."

    # 去除 LLM 常見的多餘 regex escape（如 "James A\\. Garfield" → "James A. Garfield"），
    # 讓搜尋更寬容。只去掉反斜線後面跟著非特殊 regex 字元的 escape。
    import re as _re
    pattern = _re.sub(r'\\([. ()\[\]{}*+?^$|,;:!?\'"#/@&=<>~`_-])', r'\1', pattern)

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
            "rg", "--color", "never", "--no-ignore", "--ignore-case",
            "--max-columns", "8000",  # 限制行寬防止過度消耗，但要夠大以保留 HTML 行內容
            # 排除建置產出和第三方套件目錄，避免雜訊
            "--glob", "!**/node_modules/**",
            "--glob", "!**/__pycache__/**",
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
        return f"[FILE SEARCH] No matches found for '{pattern}'. Call list_files() with NO argument to list the exact filenames, pick the article that matches your target entity, then retry with a keyword derived from THAT filename (usually the person's name). Do NOT pass a phrase or a subdirectory as the argument."

    file_counts: list[tuple[str, int]] = []
    for line in count_result.stdout.strip().split("\n"):
        if ":" in line:
            fname, count = line.rsplit(":", 1)
            file_counts.append((fname.strip(), int(count.strip())))

    file_counts.sort(key=lambda x: x[1], reverse=True)

    # Filename relevance: files with topic-specific names (e.g. "Champions League",
    # "World Cup", "Election") are prioritized over generic files that happen to
    # mention the keyword more times. This prevents "Tommy Lawton.html" (23 matches
    # of "Chelsea") from outranking "UEFA Champions League.html" (21 matches).
    _TOPIC_NAMES = [
        "champions league", "world cup", "election", "premier league",
        "europa league", "nations league", "copa america", "euros",
        "super bowl", "world series", "stanley cup",
    ]

    def _filename_score(fname: str) -> float:
        name_lower = Path(fname).stem.lower().replace("_", " ")
        for topic in _TOPIC_NAMES:
            if topic in name_lower:
                return 10.0  # strong boost for topic-specific files
        # General: files with shorter, more specific names get a small boost
        name_len = len(Path(fname).stem)
        return max(0, 5.0 - name_len / 20)  # shorter = slightly better

    file_counts.sort(
        key=lambda x: x[1] + _filename_score(x[0]),
        reverse=True,
    )
    search_path_s = str(search_path)
    summary_items: list[str] = []
    for f, c in file_counts:
        display = f.replace(search_path_s, "").lstrip("/") or Path(f).name
        summary_items.append(f"  {display} ({c} matches)")
    summary = f"[FILE SEARCH] '{pattern}' matches:\n" + "\n".join(summary_items)
    if file_counts:
        best = file_counts[0][0]
        best_display = best.replace(search_path_s, "").lstrip("/") or Path(best).name
        summary += f"\n→ Read \"{best_display}\" first (most matches)"

    try:
        detail_result = subprocess.run(
            _rg_args(["--line-number", "--context", "2"]),
            capture_output=True, text=True, timeout=30,
        )
        output = detail_result.stdout
    except subprocess.TimeoutExpired:
        return summary + "\n\n(detail timed out, try a more specific search pattern)"

    def _shorten_line(line: str) -> str:
        """Replace absolute search path prefix with empty string."""
        return line.replace(search_path_s + "/", "")

    COMPACT_LIMIT = 16_000
    if len(output) > COMPACT_LIMIT:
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
            short = fname.replace(search_path_s, "").lstrip("/") or Path(fname).name
            lines_out = "\n".join(f"  {_shorten_line(m)}" for m in matches[:20])
            if len(matches) > 20:
                lines_out += f"\n  ... and {len(matches) - 20} more matches"
            blocks.append(f"  {short}:\n{lines_out}")
        compact_output = "\n\n".join(blocks)

        if len(compact_output) > COMPACT_LIMIT:
            compact_output = compact_output[:COMPACT_LIMIT] + "\n\n... (results truncated)"

        # Strip HTML tags for .html/.htm files in compact output
        import re as _re_html_compact
        def _strip_html_compact(line: str) -> str:
            """Strip HTML tags from compact search result lines."""
            # Match various formats with optional leading whitespace
            m = _re_html_compact.match(r'^(\s*)([^:]+)[:\-](\d+)[:\-](.*)$', line)
            if m:
                indent, fname, lineno, content = m.groups()
                if Path(fname).suffix.lower() in ('.html', '.htm'):
                    content = _re_html_compact.sub(r'<[^>]+>', ' ', content)
                    content = _re_html_compact.sub(r'\s+', ' ', content).strip()
                    return f"{indent}{fname}:{lineno}:{content}"
            return line
        
        compact_output = "\n".join(_strip_html_compact(line) for line in compact_output.split("\n"))
        return summary + "\n\n" + compact_output

    # Shorten the full output too
    shortened = "\n".join(_shorten_line(line) for line in output.split("\n"))
    
    # Strip HTML tags for .html/.htm files to improve LLM comprehension
    import re as _re_html
    def _strip_html_from_line(line: str) -> str:
        """Strip HTML tags from a search result line while preserving format."""
        # Match various formats:
        # - filename:line_number:content
        # - filename-line_number-content (ripgrep context)
        # - (optional leading whitespace)
        m = _re_html.match(r'^(\s*)([^:]+)[:\-](\d+)[:\-](.*)$', line)
        if m:
            indent, fname, lineno, content = m.groups()
            if Path(fname).suffix.lower() in ('.html', '.htm'):
                content = _re_html.sub(r'<[^>]+>', ' ', content)
                content = _re_html.sub(r'\s+', ' ', content).strip()
                return f"{indent}{fname}:{lineno}:{content}"
        return line
    
    shortened = "\n".join(_strip_html_from_line(line) for line in shortened.split("\n"))
    return summary + "\n\n" + shortened
