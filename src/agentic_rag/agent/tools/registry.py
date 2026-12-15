from __future__ import annotations
from agentic_rag.agent.tools.definitions import TOOL_DEFINITIONS

from typing import Any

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


class ToolRegistry:
    """Registry and executor for agent tools.

    Maps tool names to their implementations and provides OpenAI-formatted
    function definitions for the LLM.
    """

    def __init__(self, vector_store: VectorStore | NullVectorStore | None = None, on_status=None):
        """Initialize the registry with tools and their dependencies.

        Args:
            vector_store: Optional vector store instance. Defaults to a new VectorStore.
            on_status: Optional status callback for progress display.
        """
        # 初始化嵌入客戶端；向量儲存延遲到 retrieve 真正被呼叫時才建立，
        # 避免 eval/子代理在停用 retrieve 時仍開啟 ChromaDB/SQLite。
        self.store = vector_store
        self.embeddings = EmbeddingClient()
        self._on_status = on_status
        # 註冊工具名稱與對應實作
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
        """Return the names of all registered tools."""
        return {d["function"]["name"] for d in self.get_definitions()}

    def get_definitions(self) -> list[dict]:
        """Return the OpenAI function calling definitions for all registered tools.

        Returns:
            list[dict]: Tool definitions for the LLM.
        """
        return TOOL_DEFINITIONS

    async def execute(self, name: str, arguments: dict[str, Any], file_search_path: str | None = None) -> str:
        """Execute a tool by name with the given arguments.

        Args:
            name: The name of the tool to execute.
            arguments: Dictionary of keyword arguments for the tool.
            file_search_path: Optional base path override for file tools.

        Returns:
            str: The output of the tool execution, or an error message.
        """
        # 依名稱取得工具實作
        fn = self._tools.get(name)
        if not fn:
            return f"Error: unknown tool '{name}'"

        # 為檔案類工具注入 base_path
        if name in ("list_files", "read_file", "read_table", "file_search", "tree", "get_base_path", "markitdown"):
            arguments["base_path"] = file_search_path
        # file_search 相容 query 參數
        if name == "file_search" and "pattern" not in arguments and "query" in arguments:
            arguments["pattern"] = arguments.pop("query")
        # decompose 工具注入額外參數
        if name == "decompose":
            arguments["file_search_path"] = file_search_path
            arguments["on_status"] = self._on_status
            arguments.setdefault("allow_web_search", False)
            arguments.setdefault("max_steps", None)
            arguments.setdefault("spec", None)
        # retrieve 是唯一需要向量庫的工具；延遲建立，避免無關路徑碰 ChromaDB。
        if name == "retrieve" and self.store is None:
            self.store = VectorStore()

        try:
            # 執行工具並回傳結果
            return await fn(**arguments)
        except Exception as e:
            # 捕捉例外並回傳錯誤訊息
            return f"Error executing {name}: {e}"


ToolRegistry.calculator = staticmethod(calculator.calculator)
ToolRegistry.list_files = staticmethod(list_files.list_files)
ToolRegistry.tree = staticmethod(tree.tree)
ToolRegistry.set_base_path = staticmethod(set_base_path.set_base_path)
ToolRegistry.get_base_path = staticmethod(get_base_path.get_base_path)
ToolRegistry.ask_user = staticmethod(ask_user.ask_user)
ToolRegistry.add_to_queue = staticmethod(add_to_queue.add_to_queue)
ToolRegistry.read_file = staticmethod(read_file.read_file)
ToolRegistry.read_table = staticmethod(read_table.read_table)
ToolRegistry.web_search = staticmethod(web_search.web_search)
ToolRegistry.retrieve = _retrieve.retrieve
ToolRegistry.file_search = staticmethod(_file_search.file_search)
ToolRegistry.markitdown = staticmethod(markitdown.markitdown)
ToolRegistry.decompose = staticmethod(decompose.decompose)
