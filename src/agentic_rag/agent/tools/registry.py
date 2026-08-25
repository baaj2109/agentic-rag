from __future__ import annotations

from typing import Any

from agentic_rag.agent.tools import calculator, decompose, list_files, markitdown, read_file, web_search, tree, set_base_path, get_base_path, ask_user, add_to_queue

from agentic_rag.agent.tools import file_search as _file_search
from agentic_rag.agent.tools import retrieve as _retrieve
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.storage.vector_store import VectorStore


class ToolRegistry:
    """Registry and executor for agent tools.

    Maps tool names to their implementations and provides OpenAI-formatted
    function definitions for the LLM.
    """

    def __init__(self, vector_store: VectorStore | None = None, on_status=None):
        """Initialize the registry with tools and their dependencies.

        Args:
            vector_store: Optional vector store instance. Defaults to a new VectorStore.
            on_status: Optional status callback for progress display.
        """
        self.store = vector_store or VectorStore()
        self.embeddings = EmbeddingClient()
        self._on_status = on_status
        self._tools: dict[str, Any] = {
            "retrieve": self.retrieve,
            "file_search": self.file_search,
            "calculator": self.calculator,
            # "web_search": self.web_search,
            "list_files": self.list_files,
            "read_file": self.read_file,
            "tree": self.tree,
            "set_base_path": self.set_base_path,
            "get_base_path": self.get_base_path,
            "ask_user": self.ask_user,
            "add_to_queue": self.add_to_queue,
            "markitdown": self.markitdown,
            "decompose": self.decompose,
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
                    "description": "Search indexed documents (PDFs, markdown, text) by SEMANTIC meaning — finds concepts, summaries, explanations. Use for questions like 'what is X', 'how does Y work', 'summarize Z'. NOT suitable for finding code structure, route definitions, class/function signatures, or API endpoints — use file_search instead. Batch: call once per query; combine multiple semantic aspects in a single query string.",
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
                    "description": "Search file contents using ripgrep (regex supported). This is the RIGHT tool for BOTH code and factual text lookups. Use it as your FIRST step for factual questions — e.g. a person's mother, maiden name, birth date, or any specific fact in a Wikipedia/article text file. It returns every matching line WITH its line number and 2 lines of surrounding context, which usually contains the answer directly, so you often do NOT need to read the whole file afterward. Examples: file_search('Harriet Lane mother'), file_search('Garfield Ballou'), file_search('def get_'). Batch: call once per keyword; do NOT combine multiple unrelated keywords in one pattern.",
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
                    "description": "List all files in a directory of the project. Defaults to the project root. Specify a subdirectory (e.g. 'src', 'docs') to list its contents. Use this BEFORE file_search when you don't know exact filenames — it reveals the directory structure so you can pick the right file to search in.",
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
            # {
            #     "type": "function",
            #     "function": {
            #         "name": "web_search",
            #         "description": "Search the web for current information when local files are insufficient",
            #         "parameters": {
            #             "type": "object",
            #             "properties": {
            #                 "query": {
            #                     "type": "string",
            #                     "description": "Web search query",
            #                 }
            #             },
            #             "required": ["query"],
            #         },
            #     },
            # },
            {
                "type": "function",
                "function": {
                    "name": "decompose",
                    "description": "Break a multi-hop question into independent sub-questions, answer each with a dedicated mini-agent, and return all results. Use this when the question requires multiple separate facts (e.g. 'find X and Y, then combine'). Each sub-question gets its own isolated agent — no cross-contamination, no confusion. Pass sub-questions as a JSON array of strings or one per line. After decompose returns, combine the results and call submit_answer immediately — do NOT re-search individually.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "questions": {
                                "type": "string",
                                "description": "JSON array of sub-question strings, e.g. [\"What is the 15th first lady's mother's first name?\", \"What is Garfield's mother's maiden name?\"]",
                            },
                        },
                        "required": ["questions"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Provide the final answer. Call this when you have enough information. NEVER return a summary or overview — only concrete facts (names, dates, numbers, short phrases). If the question asks 'who is X', the answer is a name, not a biography.",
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
                    "name": "set_base_path",
                    "description": "Change the base directory for all file operations. Use this when you need to explore a different project or if the user explicitly asks to switch directories. You must call `ask_user` first to confirm, then call this tool to perform the switch.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Absolute path to the new base directory.",
                            }
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_user",
                    "description": "Ask the user a question to get permission, clarification, or missing information. Use this before performing sensitive operations like switching project directories. When asking for path-switching permission, also pass the target directory as the `path` parameter. Can provide a list of options for the user to select.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "The question to ask the user.",
                            },
                            "options": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional list of choices for the user to select from.",
                            },
                            "allow_other": {
                                "type": "boolean",
                                "description": "Whether to allow the user to input a custom response if options are provided.",
                            },
                            "path": {
                                "type": "string",
                                "description": "When asking for permission to switch directories, pass the target absolute path here.",
                            },
                        },
                        "required": ["question"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_base_path",
                    "description": "Get the current base directory used for file-based tool calls. CALL THIS whenever the user asks for the current path or directory. DO NOT attempt to find this information by reading source files like settings.py or config files.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_to_queue",
                    "description": "Add a new task to the agent's input queue for sequential processing. Use this if you have multiple tasks and want to queue them up.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task": {
                                "type": "string",
                                "description": "The task description to be added to the queue.",
                            }
                        },
                        "required": ["task"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read specific lines of a file. Prefer file_search first — it returns line numbers and context that usually already contain the answer. Only use read_file when you need more context than file_search provided. ALWAYS set 'offset' to the line number reported by file_search to jump straight to the relevant section; NEVER read a file from line 1 sequentially (files can be thousands of lines long). Batch: read multiple sections of the same file by calling once per section with different offsets.",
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
            {
                "type": "function",
                "function": {
                    "name": "markitdown",
                    "description": "Convert a non-text file (PDF, DOCX, XLSX, PPTX, image, HTML, etc.) to Markdown using MarkItDown and save it to the temp folder. Use this ONLY when read_file fails with a UTF-8 decode error — try read_file first.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Absolute or relative path to the file to convert",
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
        ]

    async def execute(self, name: str, arguments: dict[str, Any], file_search_path: str | None = None) -> str:
        """Execute a tool by name with the given arguments.

        Args:
            name: The name of the tool to execute.
            arguments: Dictionary of keyword arguments for the tool.
            file_search_path: Optional base path override for file tools.

        Returns:
            str: The output of the tool execution, or an error message.
        """
        fn = self._tools.get(name)
        if not fn:
            return f"Error: unknown tool '{name}'"

        if name in ("list_files", "read_file", "file_search", "tree", "get_base_path", "markitdown"):
            arguments["base_path"] = file_search_path
        if name == "decompose":
            arguments["file_search_path"] = file_search_path
            arguments["on_status"] = self._on_status

        try:
            return await fn(**arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"


ToolRegistry.calculator = staticmethod(calculator.calculator)
ToolRegistry.list_files = staticmethod(list_files.list_files)
ToolRegistry.tree = staticmethod(tree.tree)
ToolRegistry.set_base_path = staticmethod(set_base_path.set_base_path)
ToolRegistry.get_base_path = staticmethod(get_base_path.get_base_path)
ToolRegistry.ask_user = staticmethod(ask_user.ask_user)
ToolRegistry.add_to_queue = staticmethod(add_to_queue.add_to_queue)
ToolRegistry.read_file = staticmethod(read_file.read_file)
# ToolRegistry.web_search = staticmethod(web_search.web_search)
ToolRegistry.retrieve = _retrieve.retrieve
ToolRegistry.file_search = staticmethod(_file_search.file_search)
ToolRegistry.markitdown = staticmethod(markitdown.markitdown)
ToolRegistry.decompose = staticmethod(decompose.decompose)
