from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from agentic_rag.agent.tools.registry import ToolRegistry
from agentic_rag.llm.client import LLMClient

FINDER_SYSTEM_PROMPT = """You find ONE specific fact by searching local text files.

Available tools: file_search, read_file, list_files, submit_answer.

Rules:
1. First, call `file_search` with the person's FULL NAME (e.g. "Harriet Lane" or "James A. Garfield").
2. file_search returns file:line:content with line numbers and 2 lines of context.
   PICK the file with the MOST matches — that is the person's article.
3. Read the EARLY LIFE section: use `read_file` offset=0, max_lines=40.
4. If you don't see the answer, search within that file using `file_search` with
   specific fact keywords (e.g. "mother", "maiden", "born", "daughter", "son").
5. **Searching for a RELATIVE (mother/father/wife/daughter)**:
   a) After reading context around a file_search match, verify the relationship
      — "mother of [person]" vs "wife of [person]" are DIFFERENT people. Do NOT
      confuse them.
   b) If "mother" / "maiden" / "born" searches return no explicit answer, try
      **broader fallback searches**: the mother's first name (e.g. "Eliza") or
      family surname ("Ballou"). A sibling mentioned with a surname strongly
      implies the person shares that surname.
6. **BEFORE giving up after 3+ searches**: Call `list_files()` to see exact
   filenames, pick the correct article, then `file_search` from scratch.
7. Found the fact? Call `submit_answer` with ONLY the concrete answer (name/date/number).
8. Keep answers concise. Answer in English."""


class SubAgent:
    """A focused mini agent that answers ONE sub-question.

    Has its own LLM client and tool registry. Runs a simple loop:
    LLM → tool calls → execute → LLM → ... → answer.
    No reflect, no plan, no structured envelope — just find the fact.
    """

    def __init__(
        self,
        file_search_path: str | None = None,
        on_status: Callable[[str], Awaitable[None]] | None = None,
        label: str = "",
    ):
        self.llm = LLMClient()
        self.tools = ToolRegistry()
        self.file_search_path = file_search_path
        self.on_status = on_status
        self.label = label

    async def _status(self, msg: str):
        if self.on_status:
            await self.on_status(msg)
            # prefix = f"[{self.label}] " if self.label else ""
            # await self.on_status(f"{prefix}{msg}")

    async def run(self, question: str, max_steps: int = 8) -> str:
        """Run a mini agent session to answer a single sub-question.

        Args:
            question: The sub-question to answer.
            max_steps: Maximum LLM calls before giving up.

        Returns:
            The answer string, or an error/empty message.
        """
        await self._status(f"Starting: {question[:80]}...")

        messages: list[dict] = [
            {"role": "system", "content": FINDER_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        tool_defs = self.tools.get_definitions()

        for step in range(max_steps):
            result = await self.llm.generate(messages, tools=tool_defs)
            content = result.get("content", "").strip()
            tool_calls = result.get("tool_calls", [])

            if not tool_calls and content:
                if "submit_answer" in content.lower():
                    parsed = self._parse_submit_answer(content)
                    if parsed:
                        await self._status(f"Answer: {parsed}")
                        return parsed
                await self._status(f"Answer: {content[:100]}")
                return content

            if not tool_calls:
                messages.append({
                    "role": "user",
                    "content": "Call a tool (file_search, read_file, or list_files) to find the answer, then call submit_answer.",
                })
                continue

            messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
            tool_results: list[dict] = []

            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                try:
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        arguments = json.loads(raw_args)
                    else:
                        arguments = raw_args
                except json.JSONDecodeError:
                    arguments = {}

                if name == "submit_answer":
                    answer = arguments.get("answer", "") or content
                    await self._status(f"Answer: {answer[:100]}")
                    return answer.strip()

                await self._status(f"Calling {name}...")
                output = await self.tools.execute(name, arguments, file_search_path=self.file_search_path)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"sub_{step}_{name}"),
                    "content": str(output)[:3000],
                    "name": name,
                })

            messages.extend(tool_results)

        last_content = messages[-3]["content"] if len(messages) >= 3 else ""
        result = last_content.strip() or "(no answer found within step limit)"
        await self._status(f"Exhausted steps: {result[:100]}")
        return result

    @staticmethod
    def _parse_submit_answer(content: str) -> str | None:
        m = __import__("re").search(r'"answer"\s*:\s*"([^"]*)"', content)
        if m:
            return m.group(1)
        return None
