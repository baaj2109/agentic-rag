from __future__ import annotations

# 工具定義列表：暴露給模型的可用工具 schema（名稱、描述、參數）
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "retrieve",  # 語義搜索已索引文檔（概念/摘要/解釋）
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
            "name": "file_search",  # 正則搜索文件內容（ripgrep），返回匹配行+上下文
            "description": "Regex search of file contents (ripgrep). Returns matching lines with line numbers + context. Use for factual lookups and code search. Search by SPECIFIC KEYWORD (e.g. 'Harriet Lane'), not long phrases. DO NOT use glob — it filters by extension and may return zero results. After finding matches, use read_file(offset=N) to read context around the matching line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern (e.g. 'def get_', 'Harriet Lane')"}
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tree",  # 以樹形展示目錄結構，探索新代碼庫時優先使用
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
            "name": "calculator",  # 計算數學表達式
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
            "name": "list_files",  # 列出目錄文件，不確定文件名時先用此工具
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
            "name": "decompose",  # 將多跳問題拆分爲獨立子問題，用隔離 mini-agent 各自回答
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
            "name": "web_search",  # 網絡搜索（本地搜索失敗約2次後才使用）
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
            "name": "submit_answer",  # 提交最終答案（僅具體事實，非摘要）
            "description": "Submit final answer. Only concrete facts (names, dates, numbers). NEVER summaries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "Final answer"},
                    "sources": {"type": "array", "items": {"type": "string"}, "description": "Sources referenced"},
                },
                "required": ["answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_base_path",  # 切換文件操作的基礎目錄（需先 ask_user 確認）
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
            "name": "ask_user",  # 向用戶提問以獲取權限或澄清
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
            "name": "get_base_path",  # 獲取當前基礎目錄
            "description": "Get current base directory.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_queue",  # 將任務加入隊列順序處理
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
            "name": "read_file",  # 讀取文件行（優先先 file_search，再讀上下文）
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
            "name": "read_table",  # 從 HTML 文件提取可讀表格（排名/列表問題）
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
            "name": "markitdown",  # 二進制文件（PDF/DOCX 等）轉 Markdown
            "description": "Convert binary file (PDF/DOCX/etc) to Markdown. Only if read_file fails with decode error.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path"}},
                "required": ["path"],
            },
        },
    },
]
