from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

from agentic_rag.config import settings
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.models.schemas import Chunk, Query
from agentic_rag.storage.vector_store import VectorStore


class ToolRegistry:
    """Registry of all tools the agent can invoke.

    Each tool is registered by name in ``self._tools`` and exposed to the LLM
    via ``get_definitions()`` in the OpenAI / Anthropic tool-calling format.
    """

    def __init__(self, vector_store: VectorStore | None = None):
        self.store = vector_store or VectorStore()
        self.embeddings = EmbeddingClient()
        # 註冊所有工具：名稱 → 方法對應
        self._tools: dict[str, Any] = {
            "retrieve": self.retrieve,
            "file_search": self.file_search,
            "calculator": self.calculator,
            "web_search": self.web_search,
            "list_files": self.list_files,
            "read_file": self.read_file,
        }

    def get_definitions(self) -> list[dict]:
        """Return tool definitions in OpenAI-compatible function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "retrieve",
                    "description": "Search indexed documents (PDFs, markdown, text) by semantic meaning. Use for questions about concepts, summaries, or explanations found in documentation. NOT suitable for finding code structure, route definitions, class/function signatures, or API endpoints — use file_search instead.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Semantic search query",
                            }
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "file_search",
                    "description": "Search source code and file contents using ripgrep. Best for finding code patterns: route/endpoint definitions (@app.route, @router, @manager.route), function/class definitions, import statements, specific variable names, or any exact text pattern. Supports regex. Use this for questions about APIs, code structure, or implementation details.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {
                                "type": "string",
                                "description": "Search pattern (regex supported, e.g. '@manager\\.route', 'def get_', 'class \\w+')",
                            },
                            "glob": {
                                "type": "string",
                                "description": "File glob pattern, e.g. '*.py', '*.md', '*.txt' (default: all files)",
                            },
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "Evaluate a mathematical expression",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "Math expression, e.g. '2 + 2' or 'sqrt(16)'",
                            }
                        },
                        "required": ["expression"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List all files in a directory of the project. Defaults to the project root. Specify a subdirectory (e.g. 'src', 'docs') to list its contents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {
                                "type": "string",
                                "description": "Subdirectory to list (optional — defaults to project root)",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for current information when local files are insufficient",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Web search query",
                            }
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Provide the final answer. Call this when you have enough information.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                                "description": "Your comprehensive final answer",
                            },
                            "sources": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "List of sources you referenced",
                            },
                        },
                        "required": ["answer"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the full contents of a file. Use after list_files to inspect README, config files, source code, or any file by path.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Absolute or relative path to the file",
                            },
                            "max_lines": {
                                "type": "integer",
                                "description": "Maximum lines to read (default: 200)",
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Look up a tool by name and call it with the given arguments.

        Args:
            name: Tool name (must be a key in ``self._tools``).
            arguments: Keyword arguments for the tool function.

        Returns:
            str: Tool output or error message.
        """
        fn = self._tools.get(name)
        if not fn:
            return f"Error: unknown tool '{name}'"
        try:
            return await fn(**arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    async def retrieve(self, query: str) -> str:
        """Semantically search the vector store for chunks relevant to the query.

        Falls back to a plain-text search if the embedding-based search
        returns no results.

        Args:
            query: Natural-language search query.

        Returns:
            str: Formatted search results or a "no results" message.
        """
        q = Query(text=query, top_k=5)
        # 先用向量嵌入做語義搜尋
        embed = await self.embeddings.embed([query])
        chunks = self.store.search(q, embeddings=embed)
        # embedding 沒結果時 fallback 到純文字搜尋
        if not chunks:
            chunks = self.store.search(Query(text=query, top_k=3))
        if not chunks:
            return "[KNOWLEDGE BASE] No relevant documents found."
        result = []
        for i, c in enumerate(chunks):
            src = c.metadata.get("source", "unknown")
            result.append(f"[{i + 1}] (source: {src})\n{c.content[:1500]}")
        return f"[KNOWLEDGE BASE] Retrieved {len(chunks)} relevant chunks from the knowledge base:\n\n" + "\n\n---\n\n".join(result)

    async def file_search(self, pattern: str, glob: str | None = None) -> str:
        """Search file contents with ripgrep within the project root.

        Returns a per-file match summary plus contextual details. When results
        are very large, an API-route summary is extracted for codebases.

        Args:
            pattern: Regex search pattern.
            glob: Optional file glob filter (e.g. ``*.py``).

        Returns:
            str: Formatted match results.
        """
        import re
        search_path = Path(settings.file_search_path)
        if not search_path.exists():
            return f"Search path '{search_path}' does not exist."

        # 建構 ripgrep 命令列的輔助函數
        def _rg_args(extra: list[str] | None = None) -> list[str]:
            cmd = [
                "rg", "--color", "never", "--no-ignore",
                # 排除常見的無關目錄
                "--glob", "!**/node_modules/**",
                "--glob", "!**/__pycache__/**",
                "--glob", "!**/.*/**",
            ]
            if extra:
                cmd.extend(extra)
            if glob:
                cmd.extend(["--glob", glob])
            cmd.append(str(search_path))
            return cmd

        # 第一步：統計各檔案的匹配數（輕量 + 快速）
        try:
            count_result = subprocess.run(
                _rg_args(["--count-matches", pattern]),
                capture_output=True, text=True, timeout=30,
            )
        except subprocess.TimeoutExpired:
            return "Search timed out after 30 seconds."
        except FileNotFoundError:
            return "ripgrep (rg) is not installed. Install it with: brew install ripgrep"

        # ripgrep 回傳碼 1 且無輸出代表沒找到任何匹配
        if count_result.returncode == 1 and not count_result.stdout:
            return f"[FILE SEARCH] No matches found for pattern: {pattern} in {search_path}"

        # 解析 count 結果：每行格式為 "檔案路徑:匹配數"
        file_counts = []
        for line in count_result.stdout.strip().split("\n"):
            if ":" in line:
                fname, count = line.rsplit(":", 1)
                file_counts.append((fname.strip(), count.strip()))

        summary_lines = [f"  {f} ({c} matches)" for f, c in file_counts]
        summary = f"[FILE SEARCH] Found matches for '{pattern}' across {len(file_counts)} files:\n" + "\n".join(summary_lines)

        # 第二步：取得詳細匹配內容（含上下文）
        try:
            detail_result = subprocess.run(
                _rg_args(["--line-number", "--context", "2", pattern]),
                capture_output=True, text=True, timeout=30,
            )
            output = detail_result.stdout
        except subprocess.TimeoutExpired:
            return summary + "\n\n(detail timed out, use --glob to search a specific file)"

        COMPACT_LIMIT = 16000
        # 如果結果太大，壓縮成精簡模式（僅顯示路由摘要）
        if len(output) > COMPACT_LIMIT:
            # 只拿行號和匹配行（不含 context），減少體積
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

            # 自動提取 API route 定義（支援 Flask/FastAPI 風格）
            blocks = []
            total = 0
            for fname, matches in per_file.items():
                short = fname.replace(str(search_path), "")
                routes = []
                for m in matches:
                    line_no, rest = m.split(":", 1) if ":" in m else ("", m)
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

    @staticmethod
    async def calculator(expression: str) -> str:
        """Evaluate a mathematical expression safely.

        Only a limited set of functions (abs, round, sqrt, sin, cos, …) and
        constants (pi, e) are available. Python built-ins are blocked.

        Args:
            expression: Math expression string (e.g. ``2 + 2``, ``sqrt(16)``).

        Returns:
            str: The computed result.
        """
        safe = expression.replace("^", "**")
        allowed = {
            "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
            "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
            "pi": math.pi, "e": math.e,
        }
        # 注意：eval 中 __builtins__ 設為空以確保安全
        result = eval(safe, {"__builtins__": {}}, allowed)
        return str(result)

    @staticmethod
    async def list_files(directory: str = "") -> str:
        """List files and directories under the project root.

        The optional ``directory`` parameter is treated as a subdirectory
        relative to ``settings.file_search_path``.

        Args:
            directory: Optional subdirectory name.

        Returns:
            str: Newline-separated file/directory listing.
        """
        root = Path(settings.file_search_path).resolve()
        if directory:
            path = root / directory
        else:
            path = root
        if not path.exists() or not path.is_dir():
            return f"Error: Directory '{path}' does not exist."
        # 列出目錄內容，目錄名稱後面加 "/" 方便辨識
        items = sorted(
            f.name + ("/" if f.is_dir() else "")
            for f in path.iterdir()
        )
        return "\n".join(items) if items else "Directory is empty."

    @staticmethod
    async def read_file(path: str, max_lines: int = 200) -> str:
        """Read the contents of a file.

        For relative paths, the file is first looked up under
        ``settings.file_search_path``, then the current working directory.

        Args:
            path: Absolute or relative file path.
            max_lines: Maximum lines to return (longer files are truncated).

        Returns:
            str: File contents or error message.
        """
        file_path = Path(path)
        # 相對路徑：優先從 file_search_path 解析，避免讀到 CWD 下的同名檔案
        if not file_path.is_absolute():
            alt = Path(settings.file_search_path).resolve() / path
            if alt.exists():
                file_path = alt
        if not file_path.exists():
            return f"Error: File '{path}' does not exist."
        if not file_path.is_file():
            return f"Error: '{path}' is not a file."
        try:
            # 以 UTF-8 讀取檔案，分行後依 max_lines 決定是否截斷
            lines = file_path.read_text(encoding="utf-8").splitlines()
            if len(lines) > max_lines:
                content = "\n".join(lines[:max_lines])
                content += f"\n\n... (file truncated, showing {max_lines} of {len(lines)} lines)"
            else:
                content = "\n".join(lines)
            return content
        except Exception as e:
            return f"Error reading file '{path}': {e}"

    @staticmethod
    async def web_search(query: str) -> str:
        """Search the web via DuckDuckGo HTML and return up to 5 result snippets.

        Args:
            query: Search query string.

        Returns:
            str: Newline-separated result snippets.
        """
        import httpx
        from bs4 import BeautifulSoup

        url = f"https://html.duckduckgo.com/html/?q={query}"
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            soup = BeautifulSoup(resp.text, "html.parser")
            results = []
            for item in soup.select(".result__body")[:5]:
                snippet = item.get_text(strip=True)
                if snippet:
                    results.append(snippet[:300])
            return "\n\n".join(results) if results else "No web search results found."
