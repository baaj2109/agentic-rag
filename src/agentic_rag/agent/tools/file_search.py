from __future__ import annotations

import subprocess
from pathlib import Path

from agentic_rag.config import settings


async def file_search(self, pattern: str, glob: str | None = None) -> str:
    import re
    search_path = Path(settings.file_search_path)
    if not search_path.exists():
        return f"Search path '{search_path}' does not exist."

    def _rg_args(extra: list[str] | None = None) -> list[str]:
        cmd = [
            "rg", "--color", "never", "--no-ignore",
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
        cmd.append(str(search_path))
        return cmd

    try:
        count_result = subprocess.run(
            _rg_args(["--count-matches", pattern]),
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Search timed out after 30 seconds."
    except FileNotFoundError:
        return "ripgrep (rg) is not installed. Install it with: brew install ripgrep"

    if count_result.returncode == 1 and not count_result.stdout:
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
            _rg_args(["--line-number", "--context", "2", pattern]),
            capture_output=True, text=True, timeout=30,
        )
        output = detail_result.stdout
    except subprocess.TimeoutExpired:
        return summary + "\n\n(detail timed out, use --glob to search a specific file)"

    COMPACT_LIMIT = 16000
    if len(output) > COMPACT_LIMIT:
        compact_result = subprocess.run(
            _rg_args(["--line-number", pattern]),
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
        total = 0
        for fname, matches in per_file.items():
            short = fname.replace(str(search_path), "")
            routes = []
            for m in matches:
                rest = m.split(":", 1)[1] if ":" in m else m
                rest = rest.strip()
                if "@manager.route" in rest or "@app.route" in rest or "@router" in rest:
                    m = re.search(r'\(\s*["\']([^"\']+)["\'].*methods=\[([^\]]+)\]', rest)
                    path = m.group(1) if m else ""
                    method = m.group(2).strip('"').strip("'") if m else ""
                    routes.append(f"  {method:7s} {path}")
            total += len(routes)
            if routes:
                blocks.append(f"  {short} ({len(routes)} routes):\n" + "\n".join(routes))
        compact_output = "\n\n".join(blocks)
        compact_output = f"\n\nAPI Routes Summary (total: {total} routes):\n" + "=" * 40 + "\n\n" + compact_output

        if len(compact_output) > COMPACT_LIMIT:
            compact_output = compact_output[:COMPACT_LIMIT] + "\n\n... (results truncated)"

        return summary + compact_output

    return summary + "\n\n" + output
