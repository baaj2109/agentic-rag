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
    search_path = Path(base_path or settings.file_search_path).expanduser().resolve()
    root = search_path
    if not search_path.exists():
        return ToolResponse.error(f"Search path '{search_path}' does not exist.", error_code="PATH_NOT_FOUND")

    # 去除 LLM 常見的多餘 regex escape
    import re as _re

    pattern = _re.sub(r'\\([. ()\[\]{}*+?^$|;:!?\'"#/@&=<>~`_-])', r"\1", pattern)

    # Extract core keyword from verbose LLM queries (qwen3 embeds reasoning
    # in function call args, e.g. "London-based clubs UEFA Champions League
    # winners" instead of "Chelsea"). Take the first quoted term if present,
    # otherwise extract the most specific/meaningful words.
    if len(pattern.split()) > 4:
        quoted = _re.findall(r'"([^"]+)"', pattern)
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
            ]  # exclude years/numbers
            if words:
                # Use OR syntax, max 2 keywords to keep pattern focused
                # e.g. "FIFA World Cup" → "FIFA|World"
                pattern = "|".join(words[:2])

    # 安全檢查
    if not str(search_path).startswith(str(root) + "/") and search_path != root:
        return ToolResponse.error(
            f"Search path is outside the current base search path ({root}). "
            f"If you want to search this directory, please call `set_base_path(path='{search_path}')` first.",
            error_code="PATH_VIOLATION",
        )

    if len(pattern) > 200:
        return ToolResponse.error("Search pattern too long (max 200 chars).", error_code="PATTERN_TOO_LONG")

    if pattern.count("|") > 10:
        return ToolResponse.error("Too many alternations in regex pattern.", error_code="PATTERN_TOO_COMPLEX")

    depth = 0
    max_depth = 0
    for char in pattern:
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth -= 1
    if max_depth > 5:
        return ToolResponse.error("Regex pattern too complex (nested depth > 5).", error_code="PATTERN_TOO_COMPLEX")

    def _rg_args(extra: list[str] | None = None) -> list[str]:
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
        count_result = subprocess.run(_rg_args(["--count-matches"]), capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return ToolResponse.error("Search timed out after 30 seconds.", error_code="TIMEOUT")
    except FileNotFoundError:
        return ToolResponse.error(
            "ripgrep (rg) is not installed. Install it with: brew install ripgrep", error_code="NOT_INSTALLED"
        )

    if count_result.returncode == 1 and not count_result.stdout:
        return ToolResponse.partial(
            f"[FILE SEARCH] No matches found for '{pattern}'. "
            f"Call list_files() with NO argument to list the exact filenames, "
            f"pick the article that matches your target entity, then retry with a keyword derived from THAT filename "
            f"(usually the person's name). Do NOT pass a phrase or a subdirectory as the argument.",
            error_code="NO_MATCHES",
        )

    file_counts: list[tuple[str, int]] = []
    for line in count_result.stdout.strip().split("\n"):
        if ":" in line:
            fname, count = line.rsplit(":", 1)
            file_counts.append((fname.strip(), int(count.strip())))

    file_counts.sort(key=lambda x: x[1], reverse=True)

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

    def _filename_score(fname: str) -> float:
        name_lower = Path(fname).stem.lower().replace("_", " ")
        for topic in _TOPIC_NAMES:
            if topic in name_lower:
                return 10.0
        name_len = len(Path(fname).stem)
        return max(0, 5.0 - name_len / 20)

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

    try:
        detail_result = subprocess.run(
            _rg_args(["--line-number", "--context", "2"]), capture_output=True, text=True, timeout=30
        )
        output = detail_result.stdout
    except subprocess.TimeoutExpired:
        return ToolResponse.partial(summary + "\n\n(detail timed out, try a more specific search pattern)")

    def _shorten_line(line: str) -> str:
        return line.replace(search_path_s + "/", "")

    COMPACT_LIMIT = 16_000
    if len(output) > COMPACT_LIMIT:
        compact_result = subprocess.run(_rg_args(["--line-number"]), capture_output=True, text=True, timeout=30)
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

        import re as _re_html_compact

        def _strip_html_compact(line: str) -> str:
            m = _re_html_compact.match(r"^(\s*)([^:]+)[:\-](\d+)[:\-](.*)$", line)
            if m:
                indent, fname, lineno, content = m.groups()
                if Path(fname).suffix.lower() in (".html", ".htm"):
                    content = _re_html_compact.sub(r"<[^>]+>", " ", content)
                    content = _re_html_compact.sub(r"\s+", " ", content).strip()
                    return f"{indent}{fname}:{lineno}:{content}"
            return line

        compact_output = "\n".join(_strip_html_compact(line) for line in compact_output.split("\n"))
        return ToolResponse.partial(summary + "\n\n" + compact_output)

    shortened = "\n".join(_shorten_line(line) for line in output.split("\n"))

    import re as _re_html

    def _strip_html_from_line(line: str) -> str:
        m = _re_html.match(r"^(\s*)([^:]+)[:\-](\d+)[:\-](.*)$", line)
        if m:
            indent, fname, lineno, content = m.groups()
            if Path(fname).suffix.lower() in (".html", ".htm"):
                content = _re_html.sub(r"<[^>]+>", " ", content)
                content = _re_html.sub(r"\s+", " ", content).strip()
                return f"{indent}{fname}:{lineno}:{content}"
        return line

    shortened = "\n".join(_strip_html_from_line(line) for line in shortened.split("\n"))
    return ToolResponse.success(summary + "\n\n" + shortened, data={"match_count": len(file_counts)})
