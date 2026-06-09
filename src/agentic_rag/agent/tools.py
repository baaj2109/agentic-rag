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
    def __init__(self, vector_store: VectorStore | None = None):
        self.store = vector_store or VectorStore()
        self.embeddings = EmbeddingClient()
        self._tools: dict[str, Any] = {
            "retrieve": self.retrieve,
            "file_search": self.file_search,
            "calculator": self.calculator,
            "web_search": self.web_search,
            "list_files": self.list_files,
        }

    def get_definitions(self) -> list[dict]:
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
                    "description": "List all files in a specific directory. Use this when asked for file lists.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {
                                "type": "string",
                                "description": "The directory path to list",
                            }
                        },
                        "required": ["directory"],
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
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        fn = self._tools.get(name)
        if not fn:
            return f"Error: unknown tool '{name}'"
        try:
            return await fn(**arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    async def retrieve(self, query: str) -> str:
        q = Query(text=query, top_k=5)
        embed = await self.embeddings.embed([query])
        chunks = self.store.search(q, embeddings=embed)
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
        safe = expression.replace("^", "**")
        allowed = {
            "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
            "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
            "pi": math.pi, "e": math.e,
        }
        result = eval(safe, {"__builtins__": {}}, allowed)
        return str(result)

    @staticmethod
    async def list_files(directory: str) -> str:
        path = Path(directory)
        if not path.exists() or not path.is_dir():
            return f"Error: Directory '{directory}' does not exist or is not a directory."
        
        files = [f.name for f in path.iterdir()]
        return "\n".join(files) if files else "Directory is empty."

    @staticmethod
    async def web_search(query: str) -> str:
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
