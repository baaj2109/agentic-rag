from __future__ import annotations
from typing import Any, Callable

from agentic_rag.agent.tools import (
    calculator,
    decompose,
    list_files,
    markitdown,
    read_file,
    read_table,
    web_search,
    tree,
    set_base_path,
    get_base_path,
    ask_user,
    add_to_queue,
)
from agentic_rag.agent.tools import file_search as _file_search
from agentic_rag.agent.tools import retrieve as _retrieve
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.storage.vector_store import NullVectorStore, VectorStore

from agentic_rag.agent.tools.definitions import TOOL_DEFINITIONS


# Module-level mapping of tool name -> implementation. Most are plain
# functions; ``retrieve`` is a method that expects the registry instance as
# its first argument (``self``).
TOOL_IMPLS: dict[str, Callable] = {
    "calculator": calculator.calculator,
    "list_files": list_files.list_files,
    "tree": tree.tree,
    "set_base_path": set_base_path.set_base_path,
    "get_base_path": get_base_path.get_base_path,
    "ask_user": ask_user.ask_user,
    "add_to_queue": add_to_queue.add_to_queue,
    "read_file": read_file.read_file,
    "read_table": read_table.read_table,
    "web_search": web_search.web_search,
    "retrieve": _retrieve.retrieve,
    "file_search": _file_search.file_search,
    "markitdown": markitdown.markitdown,
    "decompose": decompose.decompose,
}


class ToolRegistry:
    """Registry and executor for agent tools.

    Maps tool names to their implementations and provides OpenAI-formatted
    function definitions for the LLM.
    """

    # Expose implementations as class attributes for backwards compatibility
    # (e.g. ``ToolRegistry.calculator(...)`` in tests).
    calculator = staticmethod(calculator.calculator)
    list_files = staticmethod(list_files.list_files)
    tree = staticmethod(tree.tree)
    set_base_path = staticmethod(set_base_path.set_base_path)
    get_base_path = staticmethod(get_base_path.get_base_path)
    ask_user = staticmethod(ask_user.ask_user)
    add_to_queue = staticmethod(add_to_queue.add_to_queue)
    read_file = staticmethod(read_file.read_file)
    read_table = staticmethod(read_table.read_table)
    web_search = staticmethod(web_search.web_search)
    retrieve = _retrieve.retrieve  # bound method style: takes self
    file_search = staticmethod(_file_search.file_search)
    markitdown = staticmethod(markitdown.markitdown)
    decompose = staticmethod(decompose.decompose)

    def __init__(self, vector_store: VectorStore | NullVectorStore | None = None, on_status=None):
        """
        Args:
            vector_store (VectorStore | NullVectorStore | None, optional): The vector store to use. Defaults to None.
            on_status (Any, optional): The status callback. Defaults to None.
        """
        self.store = vector_store
        self.embeddings = EmbeddingClient()
        self._on_status = on_status
        self._tools: dict[str, Any] = {
            "retrieve": self.retrieve,
            "file_search": self.file_search,
            "calculator": self.calculator,
            "web_search": self.web_search,
            "list_files": self.list_files,
            "read_file": self.read_file,
            "read_table": self.read_table,
            "tree": self.tree,
            "set_base_path": self.set_base_path,
            "get_base_path": self.get_base_path,
            "ask_user": self.ask_user,
            "add_to_queue": self.add_to_queue,
            "markitdown": self.markitdown,
            "decompose": self.decompose,
        }

    def get_names(self) -> set[str]:
        """
        Returns:
            set[str]: The names of the tools.
        """
        return {d["function"]["name"] for d in self.get_definitions()}

    def get_definitions(self) -> list[dict]:
        """
        Returns:
            list[dict]: The tool definitions.
        """
        return TOOL_DEFINITIONS

    async def execute(self, name: str, arguments: dict[str, Any], file_search_path: str | None = None) -> str:
        """Execute a tool by name with the given arguments.

        Args:
            name (str): The name of the tool to execute.
            arguments (dict[str, Any]): The arguments to pass to the tool.
            file_search_path (str | None, optional): The file search path. Defaults to None.

        Returns:
            str: _description_
        """
        fn = self._tools.get(name)
        if not fn:
            return f"Error: unknown tool '{name}'"

        if name in ("list_files", "read_file", "read_table", "file_search", "tree", "get_base_path", "markitdown"):
            arguments["base_path"] = file_search_path
        if name == "file_search" and "pattern" not in arguments and "query" in arguments:
            arguments["pattern"] = arguments.pop("query")
        if name == "decompose":
            arguments["file_search_path"] = file_search_path
            arguments["on_status"] = self._on_status
            arguments.setdefault("allow_web_search", False)
            arguments.setdefault("max_steps", None)
            arguments.setdefault("spec", None)
        if name == "retrieve" and self.store is None:
            self.store = VectorStore()

        try:
            return await fn(**arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"
