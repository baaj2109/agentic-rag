from __future__ import annotations

import json
from pathlib import Path

from agentic_rag.agent.tools.registry import ToolRegistry
from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient

SUB_AGENT_SYSTEM_PROMPT = """You are a focused fact-finding agent. You answer ONE specific question by searching local text files.

Rules:
1. Call `file_search` with the most specific entity keyword. For a person, search their name.
2. `file_search` returns matching lines with line numbers and context — this usually contains the answer. Only use `read_file` if you need more context, and use the line number from `file_search` as `offset`.
3. If `file_search` returns "No matches found", call `list_files()` to see available filenames, pick the one matching your entity, and search again.
4. When you find the answer, call `submit_answer` with ONLY the requested fact (a name, date, number, or short phrase).
5. NEVER answer from your own knowledge. Every fact must come from a tool result.
6. Respond in English. Keep answers concise."""

FINDER_SYSTEM_PROMPT = """You find ONE specific fact by searching local text files.

Available tools: file_search, read_file, list_files, submit_answer.

Rules:
1. Call `file_search` with the most specific entity keyword (e.g. a person's name).
2. It returns matching lines with line numbers — the answer is usually in the context. Only `read_file` if you need more.
3. No matches? Call `list_files()` to see filenames, pick the right one, search again.
4. Found the fact? Call `submit_answer` with ONLY the concrete answer (name/date/number).
5. Never guess from your own knowledge. Every fact must come from a tool result.
6. Keep answers concise. Answer in English."""


class SubAgent:
    """A focused mini agent that answers ONE sub-question.

    Has its own LLM client and tool registry. Runs a simple loop:
    LLM → tool calls → execute → LLM → ... → answer.
    No reflect, no plan, no structured envelope — just find the fact.
    """

    def __init__(self, file_search_path: str | None = None):
        self.llm = LLMClient()
        self.tools = ToolRegistry()
        self.file_search_path = file_search_path

    async def run(self, question: str, max_steps: int = 8) -> str:
        """Run a mini agent session to answer a single sub-question.

        Args:
            question: The sub-question to answer (e.g. "What was Garfield's mother's maiden name?").
            max_steps: Maximum LLM calls before giving up.

        Returns:
            The answer string, or an error/empty message.
        """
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
                # No tool calls + has content = final answer
                if "submit_answer" in content.lower():
                    # Try to extract from submit_answer format
                    parsed = self._parse_submit_answer(content)
                    if parsed:
                        return parsed
                return content

            if not tool_calls:
                # Empty response — nudge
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
                    return answer.strip()

                output = await self.tools.execute(name, arguments, file_search_path=self.file_search_path)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"sub_{step}_{name}"),
                    "content": str(output)[:3000],
                    "name": name,
                })

            messages.extend(tool_results)

        # Max steps exhausted — return last assistant content or empty
        last_content = messages[-3]["content"] if len(messages) >= 3 else ""
        return last_content.strip() or "(no answer found within step limit)"

    @staticmethod
    def _parse_submit_answer(content: str) -> str | None:
        """Extract answer text from a submit_answer tool call in prose."""
        m = __import__("re").search(r'"answer"\s*:\s*"([^"]*)"', content)
        if m:
            return m.group(1)
        return None
