from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from agentic_rag.agent.prompts import SYSTEM_PROMPT
from agentic_rag.agent.tools.registry import ToolRegistry
from agentic_rag.agent.tools.response import ToolResponse
from agentic_rag.llm.client import LLMClient


class SubAgent:
    """A focused mini agent that answers ONE sub-question.

    Uses the same SYSTEM_PROMPT and tools as the original agent, preserving
    its understanding of domain terminology and search strategy. This ensures
    "holder" (defending champion) is not confused with "host" (host nation).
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
        self._tool_defs = self._build_tools()

    async def _status(self, msg: str):
        if self.on_status:
            await self.on_status(msg)

    def _build_tools(self) -> list[dict]:
        """Build tool definitions — full set matching the original agent."""
        all_defs = self.tools.get_definitions()
        # Keep tools relevant for sub-question answering
        allowed = {"file_search", "read_file", "markitdown", "retrieve", "list_files", "tree", "calculator", "submit_answer"}
        return [t for t in all_defs if t["function"]["name"] in allowed]

    async def run(self, question: str, max_steps: int = 10) -> str:
        """Run a mini agent session to answer a single sub-question.

        Uses the full SYSTEM_PROMPT and tools, just like the original agent.
        This preserves understanding of domain-specific terms (e.g. "holder"
        in football = defending champion, not host).

        Args:
            question: The sub-question to answer.
            max_steps: Maximum LLM calls before giving up.

        Returns:
            The answer string, or an error/empty message.
        """
        await self._status(f"Starting: {question[:80]}...")

        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        tool_defs = self._tool_defs

        for step in range(max_steps):
            result = await self.llm.generate(messages, tools=tool_defs)
            content = result.text.strip()
            tool_calls = result.tool_calls

            if content.startswith("[LLM API error"):
                messages.append({"role": "user", "content": "The previous call failed. Try again with a valid tool call."})
                continue

            # Agent called submit_answer — extract and return
            if tool_calls:
                for tc in tool_calls:
                    if tc.name == "submit_answer":
                        try:
                            raw_args = tc.arguments
                            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except json.JSONDecodeError:
                            args = {}
                        answer = args.get("answer", "") or content
                        await self._status(f"Answer: {answer[:100]}")
                        return answer.strip()

                # Other tool calls — execute them and continue
                for tc in tool_calls:
                    try:
                        resp = await self.tools.execute(
                            tc.name,
                            json.loads(tc.arguments) if isinstance(tc.arguments, str) else tc.arguments,
                            file_search_path=self.file_search_path,
                        )
                        output = resp.text if isinstance(resp, ToolResponse) else str(resp)
                    except Exception as e:
                        output = f"Error: {e}"

                    messages.append(result.model_dump())
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": str(output)[:3000],
                        "name": tc.name,
                    })
                continue

            # No tool call but has text — agent might be done
            if content:
                # Check if it looks like a final answer (short, factual)
                if len(content.split()) <= 30:
                    await self._status(f"Answer: {content[:100]}")
                    return content
                # Long text without tool call — prompt to use tools
                messages.append(result.model_dump())
                messages.append({
                    "role": "user",
                    "content": "You must call a tool. Use file_search to find the answer, then submit_answer with the specific fact."
                })
                continue

            # Neither tool call nor text — prompt again
            messages.append({
                "role": "user",
                "content": "Call submit_answer with your answer.",
            })

        # Exhausted steps — try to extract from last assistant message
        last_content = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                last_content = msg["content"].strip()
                if last_content:
                    break
        if last_content and len(last_content.split()) <= 50:
            return last_content
        return "(not found within step limit)"
