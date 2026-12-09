from __future__ import annotations

TOOL_DEFINITIONS = [
            {
                "type": "function",
                "function": {
                    "name": "retrieve",
                    "description": "Semantic search of indexed documents. For concepts, summaries, explanations. NOT for code/structure — use file_search.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string", "description": "Semantic search query"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "file_search",
                    "description": "Regex search of file contents (ripgrep). Returns matching lines with line numbers + context. Use for factual lookups and code search. Search by SPECIFIC KEYWORD (e.g. 'Harriet Lane'), not long phrases. DO NOT use glob — it filters by extension and may return zero results. After finding matches, use read_file(offset=N) to read context around the matching line.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {
                                "type": "string",
                                "description": "Regex pattern (e.g. 'def get_', 'Harriet Lane')",
                            }
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tree",
                    "description": "Show directory structure as a tree. Use first when exploring a new codebase.",
                    "parameters": {
                        "type": "object",
                        "properties": {"directory": {"type": "string", "description": "Subdirectory (optional)"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "Evaluate a math expression",
                    "parameters": {
                        "type": "object",
                        "properties": {"expression": {"type": "string", "description": "Math expression, e.g. '2+2'"}},
                        "required": ["expression"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files in a directory. Use before file_search when unsure of filenames.",
                    "parameters": {
                        "type": "object",
                        "properties": {"directory": {"type": "string", "description": "Subdirectory (optional)"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "decompose",
                    "description": "Split multi-hop question into independent sub-questions, answer each with isolated mini-agent. After results return, combine and call submit_answer.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "questions": {
                                "type": "string",
                                "description": 'JSON array of sub-questions, e.g. ["question1", "question2"]',
                            }
                        },
                        "required": ["questions"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web (DuckDuckGo) for facts not present in the local files. Use ONLY after ~2 failed local searches. Returns short snippets.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string", "description": "Search query"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit final answer. Only concrete facts (names, dates, numbers). NEVER summaries.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {"type": "string", "description": "Final answer"},
                            "sources": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Sources referenced",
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
                    "description": "Change base directory for file operations. Call ask_user first to confirm.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string", "description": "Absolute path to new directory"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_user",
                    "description": "Ask user a question for permission or clarification. Use before switching directories.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "Question to ask"},
                            "options": {"type": "array", "items": {"type": "string"}, "description": "Choice options"},
                            "allow_other": {"type": "boolean", "description": "Allow custom input"},
                            "path": {"type": "string", "description": "Target directory for path-switch permission"},
                        },
                        "required": ["question"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_base_path",
                    "description": "Get current base directory.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_to_queue",
                    "description": "Queue a task for sequential processing.",
                    "parameters": {
                        "type": "object",
                        "properties": {"task": {"type": "string", "description": "Task description"}},
                        "required": ["task"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read file lines. Prefer file_search first — use read_file only for more context. Set 'offset' to the line number from file_search results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "File path"},
                            "max_lines": {"type": "integer", "description": "Max lines (default 1000)"},
                            "offset": {"type": "integer", "description": "Start line (0-indexed)"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_table",
                    "description": "Extract a readable table from an HTML file. Use for ranking/list questions (e.g. tallest buildings, top 200). Returns matching rows with context.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "File path"},
                            "keyword": {"type": "string", "description": "Keyword to locate relevant rows"},
                            "max_rows": {"type": "integer", "description": "Max rows to return (default 20)"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "markitdown",
                    "description": "Convert binary file (PDF/DOCX/etc) to Markdown. Only if read_file fails with decode error.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string", "description": "File path"}},
                        "required": ["path"],
                    },
                },
            },
]
