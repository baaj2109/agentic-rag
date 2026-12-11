from __future__ import annotations

import json
from pathlib import Path

# from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient

# 生成 prompt：要求 LLM 根據目錄結構與關鍵檔案內容產出 QA pair
GENERATE_PROMPT = """You are a benchmark dataset generator for an Agentic RAG system.
You are given the directory tree and key file contents of a project.
Your job is to create challenging, realistic QA pairs that test the agent's ability
to explore code, search files, retrieve information, and combine tools.

Project directory tree:
{tree}

Key file contents:
{key_files}

Generate QA pairs covering the following categories. You must produce
**at least {per_category} questions per category**:

1. **code_exploration** — Test the agent's ability to navigate directories, find files, read code.
   Question archetypes: "What directories exist?", "Which file defines X?", "How many .py files are there?"

2. **semantic_search** — Test retrieval-based conceptual understanding.
   Question archetypes: "What is X?", "How does the project handle Y?", "Explain the architecture of Z"

3. **math** — Test calculator tool usage and arithmetic reasoning.
   Question archetypes: "Compute X", "If A and B, what is the total?", "What percentage of Z?"

4. **mixed** — Require combining multiple tools (e.g. retrieve + calculator, file_search + read_file).
   Question archetypes: "Find X and then calculate Y", "Compare A and B using tools", "First retrieve then search"

5. **edge_cases** — Empty queries, nonexistent paths, permission errors, repeated calls.
   Question archetypes: "", "Search for a nonexistent pattern", "Repeat the same tool call", "Access a forbidden path"

For each QA pair, output one JSON object per line in this exact format:
{{
  "question": "...",
  "category": "code_exploration|semantic_search|math|mixed|edge_cases",
  "difficulty": "basic|intermediate|advanced",
  "expected_tools": ["tool1", "tool2", ...],
  "expected_answer_contains": ["keyword1", "keyword2", ...],
  "notes": "..."
}}

Rules:
1. Questions must be answerable using only the tools available: list_files, read_file, file_search, tree, retrieve, web_search, calculator, ask_user, set_base_path, get_base_path, markitdown, add_to_queue, submit_answer
2. expected_tools should list tools in the order the agent should use them
3. expected_answer_contains should list keywords/concepts that MUST appear in a correct answer
4. Vary difficulty: some basic (1-2 tool calls), some advanced (3+ tool calls)
5. Questions must be in Traditional Chinese (繁體中文)
6. Do NOT generate questions that require external knowledge (only use what's visible in the tree/file contents)
7. Each JSON object must be on a single line
8. Vary question types: do NOT all be "which file defines X" — include structure questions, conceptual questions, comparison questions, multi-step reasoning, and edge cases

Output one JSON object per line — nothing else."""


def _get_key_files(root: Path, max_files: int = 15) -> str:
    """Auto-detect and read the most important files from any project.

    Detection strategy (language-agnostic):
      1. Root-level meta files (README*, config files, build files).
      2. Source code directories (src/ → lib/ → app/), pick the first that exists.
      3. Within the source directory, select the largest files by size.

    Args:
        root: Project root directory.
        max_files: Maximum number of files to include.

    Returns:
        Concatenated file excerpts with path and character-count headers.
    """
    parts: list[str] = []  # 儲存各檔案內容片段的清單

    # Phase 1: 根目錄常見的專案描述與設定檔案
    root_patterns = [
        "README*",
        "readme*",
        "Readme*",
        "pyproject.toml",
        "package.json",
        "Cargo.toml",
        "go.mod",
        "go.sum",
        "Makefile",
        "makefile",
        "GNUmakefile",
        "Dockerfile",
        "docker-compose*",
        "compose*",
        "setup.py",
        "setup.cfg",
        "*.cfg",
        "*.ini",
        ".env.example",
        ".env.sample",
        "CMakeLists.txt",
        "Cargo.toml",
        "build.gradle*",
        "package-lock.json",
        "yarn.lock",
        "uv.lock",
        "poetry.lock",
        "Gemfile",
        "Podfile",
    ]
    seen: set[Path] = set()  # 記錄已處理檔案，避免重複收錄
    for pat in root_patterns:
        for fp in root.glob(pat):
            if fp in seen:
                continue
            seen.add(fp)
            try:
                text = fp.read_text(encoding="utf-8", errors="replace")
                parts.append(f"=== {fp.name} ({len(text)} chars) ===\n{text[:2000]}")
            except Exception:
                pass
            if len(parts) >= max_files:
                return "\n\n".join(parts)

    # Phase 2: 自動偵測源碼目錄，依檔案大小取最重要的檔案
    for src_dir in ("src", "lib", "app", "source", "core", "main"):
        src_path = root / src_dir
        if src_path.is_dir():
            src_files: list[Path] = []  # 收集源碼目錄下的原始碼檔案
            for ext in ("*.py", "*.js", "*.ts", "*.rs", "*.go", "*.java", "*.rb", "*.php", "*.c", "*.cpp", "*.h"):
                src_files.extend(src_path.rglob(ext))
            # 依檔案大小降序排列（越大通常越重要）
            src_files.sort(key=lambda p: p.stat().st_size, reverse=True)
            for fp in src_files[:max_files]:
                if fp in seen:
                    continue
                seen.add(fp)
                try:
                    rel = fp.relative_to(root)
                    text = fp.read_text(encoding="utf-8", errors="replace")
                    parts.append(f"=== {rel} ({len(text)} chars) ===\n{text[:2000]}")
                except Exception:  # nosec B110
                    pass
                if len(parts) >= max_files:
                    break
            break  # 只取第一個找到的源碼目錄

    return "\n\n".join(parts)


def _get_directory_tree(root: Path, max_depth: int = 3) -> str:
    """Build an indented text representation of the directory structure.

    Args:
        root: Project root directory.
        max_depth: Maximum recursion depth for subdirectories.

    Returns:
        Multi-line string with indented tree layout.
    """

    def _render(path: Path, depth: int) -> list[str]:
        """遞迴渲染目錄樹，超過 max_depth 則以「...」省略"""
        if depth > max_depth:
            return [f"{'  ' * depth}..."]
        lines = []
        try:
            entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name))
        except PermissionError:
            return [f"{'  ' * depth}[permission denied]"]
        for entry in entries:
            name = entry.name
            # 跳過隱藏目錄與 __pycache__
            if name.startswith(".") or name == "__pycache__":
                continue
            if entry.is_dir():
                lines.append(f"{'  ' * depth}{name}/")
                lines.extend(_render(entry, depth + 1))
            else:
                lines.append(f"{'  ' * depth}{name}")
        return lines

    return "\n".join(_render(root, 0))


async def generate_benchmark(directory: str, output_path: str, per_category: int = 10) -> list[dict]:
    """Generate QA pairs via LLM by scanning a project directory.

    Steps:
      1. Validate the target directory exists.
      2. Build directory tree and read key files.
      3. Assemble prompt and call LLM.
      4. Parse JSON lines from LLM response.
      5. Write valid items to the output JSONL file.

    Args:
        directory: Target project directory to scan.
        output_path: Destination path for the generated JSONL file.
        per_category: Minimum QA pairs to generate per category.

    Returns:
        List of parsed QA dicts (each with question, category, difficulty, etc.).
    """
    root = Path(directory).expanduser().resolve()  # 解析並正規化目標目錄路徑
    if not root.is_dir():  # 驗證目標目錄是否存在
        raise ValueError(f"Directory does not exist: {root}")

    # 掃描目錄結構與關鍵檔案
    tree = _get_directory_tree(root)  # 建立目錄樹文字表示
    key_files = _get_key_files(root)  # 讀取關鍵檔案內容

    # 組裝 prompt 並呼叫 LLM 生成
    prompt = GENERATE_PROMPT.format(tree=tree, key_files=key_files, per_category=per_category)  # 組裝生成 prompt

    llm = LLMClient()  # 建立 LLM 客戶端
    result = await llm.generate(
        [{"role": "system", "content": prompt}], temperature=0.7, max_tokens=4096
    )  # 呼叫 LLM 生成 QA pairs
    content = result.text  # 取得 LLM 回應文字

    # 逐行解析 JSON，跳過空白行與程式碼圍欄標記
    items = []  # 儲存解析後的 QA 項目
    for line in content.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("```"):
            continue
        try:
            parsed = json.loads(line)  # 解析單行 JSON
            if "question" in parsed and parsed["question"].strip():  # 僅保留含有效 question 的項目
                items.append(parsed)  # 加入有效項目
        except json.JSONDecodeError:
            continue

    # 寫入輸出檔案（每行一個 JSON object）
    with open(output_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")  # 寫入單筆 JSON

    return items
