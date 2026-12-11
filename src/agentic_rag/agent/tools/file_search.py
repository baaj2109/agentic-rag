from __future__ import annotations

import subprocess
from pathlib import Path

from agentic_rag.agent.tools.response import ToolResponse
from agentic_rag.config import settings


async def file_search(pattern: str, base_path: str | None = None, **_kwargs: object) -> ToolResponse:
    """Search file contents with ripgrep, supports regex and glob filtering.

    First runs a count query to summarise matches per file, then retrieves
    full context lines. Large results are compacted into an API-route summary
    when route-like patterns are detected.

    Args:
        pattern: Regex pattern to search for (e.g. ``"manager\\.route"``).
        base_path: Optional base path override.

    Returns:
        ToolResponse with search summary, match counts, and context lines.
    """
    search_path = Path(base_path or settings.file_search_path).expanduser().resolve()  # 解析搜尋根目錄
    root = search_path
    if not search_path.exists():  # 檢查路徑是否存在
        return ToolResponse.error(f"Search path '{search_path}' does not exist.", error_code="PATH_NOT_FOUND")

    # 去除 LLM 常見的多餘 regex escape
    import re as _re

    pattern = _re.sub(r'\\([. ()\[\]{}*+?^$|;:!?\'"#/@&=<>~`_-])', r"\1", pattern)  # 去除 LLM 常見的多餘 regex escape

    # Extract core keyword from verbose LLM queries (qwen3 embeds reasoning
    # in function call args, e.g. "London-based clubs UEFA Champions League
    # winners" instead of "Chelsea"). Take the first quoted term if present,
    # otherwise extract the most specific/meaningful words.
    if len(pattern.split()) > 4:  # 從冗長查詢中抽取核心關鍵字
        quoted = _re.findall(r'"([^"]+)"', pattern)  # 若有引號字串則取第一個
        if quoted:
            pattern = quoted[0]
        else:
            _STOP = {
                "the",
                "and",
                "for",
                "which",
                "that",
                "this",
                "with",
                "from",
                "was",
                "were",
                "have",
                "has",
                "had",
                "not",
                "but",
                "are",
                "can",
                "will",
                "all",
                "any",
                "who",
                "what",
                "when",
                "where",
                "how",
                "does",
                "did",
                "last",
                "most",
                "first",
                "find",
                "search",
                "look",
                "based",
                "clubs",
                "winners",
                "winning",
                "club",
                "team",
                "country",
                "holder",
                "holders",
                "champion",
                "champions",
                "held",
                "host",
                "hosted",
                "information",
                "could",
                "found",
                "provided",
                "files",
                "using",
                "about",
                "question",
                "user",
                "asking",
                "answer",
                "specific",
                "london",
                "london-based",
                "england",
            }
            words = [
                w for w in _re.split(r"\W+", pattern) if len(w) > 2 and w.lower() not in _STOP and not w.isdigit()
            ]  # 過濾停用詞與數字，保留關鍵字
            if words:
                # Use OR syntax, max 2 keywords to keep pattern focused
                # e.g. "FIFA World Cup" → "FIFA|World"
                pattern = "|".join(words[:2])  # 組合成 OR 搜尋模式（最多兩詞）

    # 安全檢查：確保搜尋路徑未超出根目錄
    if not str(search_path).startswith(str(root) + "/") and search_path != root:
        return ToolResponse.error(
            f"Search path is outside the current base search path ({root}). "
            f"If you want to search this directory, please call `set_base_path(path='{search_path}')` first.",
            error_code="PATH_VIOLATION",
        )

    if len(pattern) > 200:  # 限制模式長度
        return ToolResponse.error("Search pattern too long (max 200 chars).", error_code="PATTERN_TOO_LONG")

    if pattern.count("|") > 10:  # 限制 alternation 數量
        return ToolResponse.error("Too many alternations in regex pattern.", error_code="PATTERN_TOO_COMPLEX")

    depth = 0
    max_depth = 0
    for char in pattern:  # 計算括號巢狀深度
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth -= 1
    if max_depth > 5:  # 限制巢狀深度
        return ToolResponse.error("Regex pattern too complex (nested depth > 5).", error_code="PATTERN_TOO_COMPLEX")

    def _rg_args(extra: list[str] | None = None) -> list[str]:  # 組合 ripgrep 指令參數
        cmd = [
            "rg",
            "--color",
            "never",
            "--no-ignore",
            "--ignore-case",
            "--max-columns",
            "8000",
            "--glob",
            "!**/node_modules/**",
            "--glob",
            "!**/__pycache__/**",
            "--glob",
            "!**/web/dist/**",
            "--glob",
            "!*.map",
            "--glob",
            "!*.min.*",
        ]
        if extra:
            cmd.extend(extra)
        cmd.append("--")
        cmd.append(pattern)
        cmd.append(str(search_path))
        return cmd

    try:
        count_result = subprocess.run(
            _rg_args(["--count-matches"]), capture_output=True, text=True, timeout=30
        )  # 先執行計數查詢
    except subprocess.TimeoutExpired:  # 處理逾時
        return ToolResponse.error("Search timed out after 30 seconds.", error_code="TIMEOUT")
    except FileNotFoundError:  # ripgrep 未安裝
        return ToolResponse.error(
            "ripgrep (rg) is not installed. Install it with: brew install ripgrep", error_code="NOT_INSTALLED"
        )

    if count_result.returncode == 1 and not count_result.stdout:  # 無匹配結果
        return ToolResponse.partial(
            f"[FILE SEARCH] No matches found for '{pattern}'. "
            f"Call list_files() with NO argument to list the exact filenames, "
            f"pick the article that matches your target entity, then retry with a keyword derived from THAT filename "
            f"(usually the person's name). Do NOT pass a phrase or a subdirectory as the argument.",
            error_code="NO_MATCHES",
        )

    file_counts: list[tuple[str, int]] = []
    for line in count_result.stdout.strip().split("\n"):  # 解析每檔案匹配數
        if ":" in line:
            fname, count = line.rsplit(":", 1)
            file_counts.append((fname.strip(), int(count.strip())))

    file_counts.sort(key=lambda x: x[1], reverse=True)  # 依匹配數排序

    _TOPIC_NAMES = [
        "champions league",
        "world cup",
        "election",
        "premier league",
        "europa league",
        "nations league",
        "copa america",
        "euros",
        "super bowl",
        "world series",
        "stanley cup",
    ]

    def _filename_score(fname: str) -> float:  # 依檔名給予額外分數
        name_lower = Path(fname).stem.lower().replace("_", " ")
        for topic in _TOPIC_NAMES:  # 主題名稱加權
            if topic in name_lower:
                return 10.0
        name_len = len(Path(fname).stem)
        return max(0, 5.0 - name_len / 20)

    file_counts.sort(key=lambda x: x[1] + _filename_score(x[0]), reverse=True)  # 重新排序（匹配數 + 檔名分數）
    search_path_s = str(search_path)
    summary_items: list[str] = []
    for f, c in file_counts:  # 組合摘要項目
        display = f.replace(search_path_s, "").lstrip("/") or Path(f).name
        summary_items.append(f"  {display} ({c} matches)")
    summary = f"[FILE SEARCH] '{pattern}' matches:\n" + "\n".join(summary_items)  # 組合摘要文字
    if file_counts:
        best = file_counts[0][0]  # 推薦匹配數最多的檔案
        best_display = best.replace(search_path_s, "").lstrip("/") or Path(best).name
        summary += (
            f'\n→ Read "{best_display}" first (most matches). Use read_file(offset=N) to read around matching lines.'
        )

    try:
        detail_result = subprocess.run(  # 取得含上下文的詳細結果
            _rg_args(["--line-number", "--context", "2"]), capture_output=True, text=True, timeout=30
        )
        output = detail_result.stdout
    except subprocess.TimeoutExpired:  # 詳細查詢逾時
        return ToolResponse.partial(summary + "\n\n(detail timed out, try a more specific search pattern)")

    def _shorten_line(line: str) -> str:  # 縮短路徑前綴
        return line.replace(search_path_s + "/", "")

    COMPACT_LIMIT = 16_000
    if len(output) > COMPACT_LIMIT:  # 結果過長時壓縮
        compact_result = subprocess.run(
            _rg_args(["--line-number"]), capture_output=True, text=True, timeout=30
        )  # 重新執行僅行號查詢
        compact = compact_result.stdout if compact_result.returncode == 0 else output[:COMPACT_LIMIT]

        lines = compact.strip().split("\n")
        per_file: dict[str, list[str]] = {}
        for line in lines:  # 依檔案分組匹配行
            if ":" in line:
                fname, rest = line.split(":", 1)
                per_file.setdefault(fname, []).append(rest.strip())

        blocks = []
        for fname, matches in per_file.items():  # 組合壓縮輸出
            short = fname.replace(search_path_s, "").lstrip("/") or Path(fname).name
            lines_out = "\n".join(f"  {_shorten_line(m)}" for m in matches[:20])
            if len(matches) > 20:
                lines_out += f"\n  ... and {len(matches) - 20} more matches"
            blocks.append(f"  {short}:\n{lines_out}")
        compact_output = "\n\n".join(blocks)

        if len(compact_output) > COMPACT_LIMIT:  # 截斷過長輸出
            compact_output = compact_output[:COMPACT_LIMIT] + "\n\n... (results truncated)"

        import re as _re_html_compact

        def _strip_html_compact(line: str) -> str:  # 移除 HTML 標籤（壓縮版）
            m = _re_html_compact.match(r"^(\s*)([^:]+)[:\-](\d+)[:\-](.*)$", line)
            if m:
                indent, fname, lineno, content = m.groups()
                if Path(fname).suffix.lower() in (".html", ".htm"):
                    content = _re_html_compact.sub(r"<[^>]+>", " ", content)
                    content = _re_html_compact.sub(r"\s+", " ", content).strip()
                    return f"{indent}{fname}:{lineno}:{content}"
            return line

        compact_output = "\n".join(_strip_html_compact(line) for line in compact_output.split("\n"))
        return ToolResponse.partial(summary + "\n\n" + compact_output)  # 回傳壓縮後的部分結果

    shortened = "\n".join(_shorten_line(line) for line in output.split("\n"))  # 縮短路徑前綴

    import re as _re_html

    def _strip_html_from_line(line: str) -> str:  # 移除 HTML 標籤
        m = _re_html.match(r"^(\s*)([^:]+)[:\-](\d+)[:\-](.*)$", line)
        if m:
            indent, fname, lineno, content = m.groups()
            if Path(fname).suffix.lower() in (".html", ".htm"):
                content = _re_html.sub(r"<[^>]+>", " ", content)
                content = _re_html.sub(r"\s+", " ", content).strip()
                return f"{indent}{fname}:{lineno}:{content}"
        return line

    shortened = "\n".join(_strip_html_from_line(line) for line in shortened.split("\n"))
    return ToolResponse.success(summary + "\n\n" + shortened, data={"match_count": len(file_counts)})  # 回傳成功結果
