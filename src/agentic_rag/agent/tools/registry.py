from __future__ import annotations

from typing import Any

from agentic_rag.agent.tools import calculator, list_files, read_file, web_search, tree
from agentic_rag.agent.tools import file_search as _file_search
from agentic_rag.agent.tools import retrieve as _retrieve
from agentic_rag.config import settings
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.storage.vector_store import VectorStore


class ToolRegistry:
    """Registry and executor for agent tools.

    Maps tool names to their implementations and provides OpenAI-formatted
    function definitions for the LLM.
    """

    def __init__(self, vector_store: VectorStore | None = None):
        """Initialize the registry with tools and their dependencies.

        Args:
            vector_store: Optional vector store instance. Defaults to a new VectorStore.
        """
        self.store = vector_store or VectorStore()
        self.embeddings = EmbeddingClient()
        self._tools: dict[str, Any] = {
            "retrieve": self.retrieve,
            "file_search": self.file_search,
            "calculator": self.calculator,
            "web_search": self.web_search,
            "list_files": self.list_files,
            "read_file": self.read_file,
            "tree": self.tree,
        }

    def get_definitions(self) -> list[dict]:
        """Return the OpenAI function calling definitions for all registered tools.

        Returns:
            list[dict]: Tool definitions for the LLM.
        """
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
                    "name": "tree",
                    "description": "Generate a detailed, visual hierarchical tree of directory structure. CALL THIS FIRST when exploring a new codebase or directory to understand the layout.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {
                                "type": "string",
                                "description": "Subdirectory path relative to project root (optional).",
                            }
                        },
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
                    "description": "Read the full contents of a file. Use after list_files to inspect README, config files, source code, or any file by path. If the file is large, use offset to read in chunks.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Absolute or relative path to the file",
                            },
                            "max_lines": {
                                "type": "integer",
                                "description": "Maximum lines to read (default: 1000)",
                            },
                            "offset": {
                                "type": "integer",
                                "description": "Line number to start from (0-indexed, default: 0). Use after a truncated read to get the next chunk.",
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool by name with the given arguments.

        Args:
            name: The name of the tool to execute.
            arguments: Dictionary of keyword arguments for the tool.

        Returns:
            str: The output of the tool execution, or an error message.
        """
        fn = self._tools.get(name)
        if not fn:
            return f"Error: unknown tool '{name}'"
        try:
            return await fn(**arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"


ToolRegistry.calculator = staticmethod(calculator.calculator)
ToolRegistry.list_files = staticmethod(list_files.list_files)
ToolRegistry.tree = staticmethod(tree.tree)
ToolRegistry.read_file = staticmethod(read_file.read_file)
ToolRegistry.web_search = staticmethod(web_search.web_search)
ToolRegistry.retrieve = _retrieve.retrieve
ToolRegistry.file_search = staticmethod(_file_search.file_search)
