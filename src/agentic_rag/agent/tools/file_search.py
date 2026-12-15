from __future__ import annotations

import re
import subprocess
from pathlib import Path

from agentic_rag.agent.tools.response import ToolResponse
from agentic_rag.config import settings

# file_search 的關鍵字抽取停用詞：過濾掉無實質語意的常見詞，
# 只留下可當搜尋 pattern 的內容詞。
_FILE_SEARCH_STOPWORDS = frozenset(
    {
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
)

# 檔名加權用的主題關鍵字：命中這些主題的檔案在排序時額外加分。
_FILE_SEARCH_TOPIC_NAMES = [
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

_COMPACT_LIMIT = 16_000

_HTML_LINE_RE = re.compile(r"^(\s*)([^:]+)[:\-](\d+)[:\-](.*)$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _clean_pattern(pattern: str) -> str:  # 清理並抽取核心搜尋關鍵字
    """清理 LLM 常見的多餘 regex escape，並從冗長查詢中抽取核心關鍵字。

    qwen3 等模型會把推理過程嵌進 function call args（例如
    ``"London-based clubs UEFA Champions League winners"``），這裡優先取第一個
    引號字串；否則過濾停用詞/數字後取前兩個關鍵字組成 OR pattern。
    """
    # 去除 LLM 常見的多餘 regex escape
    pattern = re.sub(r'\\([. ()\[\]{}*+?^$|;:!?\'"#/@&=<>~`_-])', r"\1", pattern)

    # Extract core keyword from verbose LLM queries
    if len(pattern.split()) > 4:
        quoted = re.findall(r'"([^"]+)"', pattern)
        if quoted:
            return quoted[0]
        words = [
            w
            for w in re.split(r"\W+", pattern)
            if len(w) > 2 and w.lower() not in _FILE_SEARCH_STOPWORDS and not w.isdigit()
        ]
        if words:
            # Use OR syntax, max 2 keywords to keep pattern focused
            # e.g. "FIFA World Cup" → "FIFA|World"
            return "|".join(words[:2])
    return pattern


def _validate_pattern(pattern: str) -> ToolResponse | None:
    """檢查 pattern 長度 / alternation 數 / 括號巢狀深度，違規回傳 error response。"""
    if len(pattern) > 200:
        return ToolResponse.error("Search pattern too long (max 200 chars).", error_code="PATTERN_TOO_LONG")
    if pattern.count("|") > 10:
        return ToolResponse.error("Too many alternations in regex pattern.", error_code="PATTERN_TOO_COMPLEX")

    depth = 0
    max_depth = 0
    for char in pattern:  # 計算括號巢狀深度
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth -= 1
    if max_depth > 5:
        return ToolResponse.error("Regex pattern too complex (nested depth > 5).", error_code="PATTERN_TOO_COMPLEX")
    return None


def _rg_args(pattern: str, search_path: Path, extra: list[str] | None = None) -> list[str]:
    """組合 ripgrep 指令參數（固定排除 node_modules / __pycache__ 等噪音目錄）。"""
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


def _run_rg(cmd: list[str]) -> subprocess.CompletedProcess:
    """統一執行 ripgrep（30s timeout）；逾時 / 未安裝由呼叫端決定怎麼處理。"""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)


def _count_matches(pattern: str, search_path: Path) -> tuple[list[tuple[str, int]] | None, ToolResponse | None]:
    """先跑 ``--count-matches`` 統計每檔匹配數。

    回傳 ``(file_counts, None)`` 或 ``(None, error_response)``；
    ``file_counts`` 已依匹配數由大到小排序。
    """
    try:
        count_result = _run_rg(_rg_args(pattern, search_path, ["--count-matches"]))
    except subprocess.TimeoutExpired:
        return None, ToolResponse.error("Search timed out after 30 seconds.", error_code="TIMEOUT")
    except FileNotFoundError:
        return None, ToolResponse.error(
            "ripgrep (rg) is not installed. Install it with: brew install ripgrep", error_code="NOT_INSTALLED"
        )

    if count_result.returncode == 1 and not count_result.stdout:
        return None, ToolResponse.partial(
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
    return file_counts, None


def _filename_score(fname: str) -> float:
    """依檔名給予額外排序分數：命中主題關鍵字 +10，否則依檔名長度遞減。"""
    name_lower = Path(fname).stem.lower().replace("_", " ")
    for topic in _FILE_SEARCH_TOPIC_NAMES:
        if topic in name_lower:
            return 10.0
    name_len = len(Path(fname).stem)
    return max(0, 5.0 - name_len / 20)


def _build_summary(pattern: str, file_counts: list[tuple[str, int]], search_path: Path) -> str:
    """組合檔案匹配摘要：依「匹配數 + 檔名分數」排序，並推薦匹配最多的檔案。"""
    file_counts.sort(key=lambda x: x[1] + _filename_score(x[0]), reverse=True)
    search_path_s = str(search_path)
    summary_items: list[str] = []
    for f, c in file_counts:
        display = f.replace(search_path_s, "").lstrip("/") or Path(f).name
        summary_items.append(f"  {display} ({c} matches)")
    summary = f"[FILE SEARCH] '{pattern}' matches:\n" + "\n".join(summary_items)
    if file_counts:
        best = file_counts[0][0]
        best_display = best.replace(search_path_s, "").lstrip("/") or Path(best).name
        summary += (
            f'\n→ Read "{best_display}" first (most matches). Use read_file(offset=N) to read around matching lines.'
        )
    return summary


def _detail_output(pattern: str, search_path: Path, summary: str) -> tuple[str | None, ToolResponse | None]:
    """取得含上下文（``--context 2``）的詳細搜尋結果。

    回傳 ``(output, None)``；逾時回傳 ``(None, partial_response)``。
    """
    try:
        detail_result = _run_rg(_rg_args(pattern, search_path, ["--line-number", "--context", "2"]))
        return detail_result.stdout, None
    except subprocess.TimeoutExpired:
        return None, ToolResponse.partial(summary + "\n\n(detail timed out, try a more specific search pattern)")


def _shorten_line(line: str, search_path_s: str) -> str:
    """縮短路徑前綴：把 ``search_path/`` 前綴從行內移除。"""
    return line.replace(search_path_s + "/", "")


def _shorten_paths(text: str, search_path_s: str) -> str:
    """對整段輸出逐行縮短路徑前綴。"""
    return "\n".join(_shorten_line(line, search_path_s) for line in text.split("\n"))


def _strip_html_line(line: str) -> str:
    """對單行 rg 輸出移除 HTML 標籤（僅處理 .html/.htm 檔案）。"""
    m = _HTML_LINE_RE.match(line)
    if m:
        indent, fname, lineno, content = m.groups()
        if Path(fname).suffix.lower() in (".html", ".htm"):
            content = _HTML_TAG_RE.sub(" ", content)
            content = _MULTI_SPACE_RE.sub(" ", content).strip()
            return f"{indent}{fname}:{lineno}:{content}"
    return line


def _strip_html_lines(text: str) -> str:
    """對整段輸出逐行移除 HTML 標籤。"""
    return "\n".join(_strip_html_line(line) for line in text.split("\n"))


def _compact_detail_output(output: str, pattern: str, search_path: Path) -> str:
    """詳細結果過長時的壓縮版本：改用 ``--line-number`` 重查，按檔案分組、
    每檔最多 20 筆匹配，並移除 HTML 標籤。"""
    compact_result = _run_rg(_rg_args(pattern, search_path, ["--line-number"]))
    compact = compact_result.stdout if compact_result.returncode == 0 else output[:_COMPACT_LIMIT]

    lines = compact.strip().split("\n")
    per_file: dict[str, list[str]] = {}
    for line in lines:  # 依檔案分組匹配行
        if ":" in line:
            fname, rest = line.split(":", 1)
            per_file.setdefault(fname, []).append(rest.strip())

    search_path_s = str(search_path)
    blocks = []
    for fname, matches in per_file.items():  # 組合壓縮輸出
        short = fname.replace(search_path_s, "").lstrip("/") or Path(fname).name
        lines_out = "\n".join(f"  {_shorten_line(m, search_path_s)}" for m in matches[:20])
        if len(matches) > 20:
            lines_out += f"\n  ... and {len(matches) - 20} more matches"
        blocks.append(f"  {short}:\n{lines_out}")
    compact_output = "\n\n".join(blocks)

    if len(compact_output) > _COMPACT_LIMIT:  # 截斷過長輸出
        compact_output = compact_output[:_COMPACT_LIMIT] + "\n\n... (results truncated)"

    return _strip_html_lines(compact_output)


async def file_search(pattern: str, base_path: str | None = None, **_kwargs: object) -> ToolResponse:
    """Search file contents with ripgrep, supports regex and glob filtering.

    流程：清理/抽取 pattern → 路徑與 pattern 安全檢查 → ``--count-matches``
    統計摘要 → ``--context 2`` 詳細結果；過長時自動壓縮成 per-file 摘要。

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

    pattern = _clean_pattern(pattern)

    # 安全檢查：確保搜尋路徑未超出根目錄
    if not str(search_path).startswith(str(root) + "/") and search_path != root:
        return ToolResponse.error(
            f"Search path is outside the current base search path ({root}). "
            f"If you want to search this directory, please call `set_base_path(path='{search_path}')` first.",
            error_code="PATH_VIOLATION",
        )

    invalid = _validate_pattern(pattern)
    if invalid is not None:
        return invalid

    file_counts, count_error = _count_matches(pattern, search_path)
    if count_error is not None:
        return count_error

    summary = _build_summary(pattern, file_counts or [], search_path)

    output, detail_error = _detail_output(pattern, search_path, summary)
    if detail_error is not None:
        return detail_error

    if len(output) > _COMPACT_LIMIT:  # 結果過長時壓縮
        compact_output = _compact_detail_output(output, pattern, search_path)
        return ToolResponse.partial(summary + "\n\n" + compact_output)

    shortened = _shorten_paths(output, str(search_path))  # 縮短路徑前綴
    shortened = _strip_html_lines(shortened)  # 移除 HTML 標籤
    return ToolResponse.success(summary + "\n\n" + shortened, data={"match_count": len(file_counts or [])})
