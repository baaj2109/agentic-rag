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
        }

    def get_definitions(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "retrieve",
                    "description": "Search the knowledge base by semantic meaning. Best for natural language questions about concepts.",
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
                    "description": "Search file contents using ripgrep keyword matching. Best for finding exact terms, function names, article numbers, or specific phrases.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {
                                "type": "string",
                                "description": "Search pattern (regex supported, e.g. '契約解除' or '第\\d+條')",
                            },
                            "glob": {
                                "type": "string",
                                "description": "File glob pattern, e.g. '*.md', '*.txt', '*.py' (default: all files)",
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
                    "name": "final_answer",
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
            return "No relevant documents found in the knowledge base."
        result = []
        for i, c in enumerate(chunks):
            src = c.metadata.get("source", "unknown")
            result.append(f"[{i + 1}] (source: {src})\n{c.content[:1500]}")
        return "\n\n---\n\n".join(result)

    async def file_search(self, pattern: str, glob: str | None = None) -> str:
        search_path = Path(settings.file_search_path)
        if not search_path.exists():
            return f"Search path '{search_path}' does not exist."

        cmd = ["rg", "--color", "never", "--line-number", "--context", "2", pattern]
        if glob:
            cmd.extend(["--glob", glob])
        cmd.append(str(search_path))

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return "Search timed out after 30 seconds."
        except FileNotFoundError:
            return "ripgrep (rg) is not installed. Install it with: brew install ripgrep"

        if result.returncode == 1 and not result.stdout:
            return f"No matches found for pattern: {pattern}"

        output = result.stdout
        if len(output) > 6000:
            output = output[:6000] + "\n\n... (results truncated)"

        return output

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
