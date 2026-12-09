from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable

from agentic_rag.agent.prompts import SYSTEM_PROMPT
from agentic_rag.agent.graph_spec import GraphSpec, apply_tool_policy, resolve_spec
from agentic_rag.agent.tools.registry import ToolRegistry
from agentic_rag.agent.tools.response import tool_text
from agentic_rag.llm.client import LLMClient

# 思考型模型（qwen3.5 / gemma / gpt-oss 系）有時把 channel 標記或推理片段
# 當成 content 回傳；這些不是答案，不能當成 sub-question 的結果。
_JUNK_ANSWER = re.compile(
    r"<\|?\s*(?:channel|im_start|im_end|think|tool_call|endoftext)\s*\|?>"
    r"|<\s*/?\s*(?:think|thinking|reasoning|tool_call|tool_calls)\s*>",
    re.IGNORECASE,
)
_META_ANSWERS = {
    "thought",
    "thinking",
    "thoughts",
    "analysis",
    "reasoning",
    "ok",
    "okay",
    "sure",
    "yes",
    "no",
    "done",
    "answer",
    "n/a",
    "na",
    "none",
    "null",
    "tool",
    "tool_call",
    "toolcall",
    "function",
    "final",
    "final answer",
}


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
        allow_web_search: bool = False,
        spec: "GraphSpec | None" = None,
    ):
        self.llm = LLMClient()
        self.tools = ToolRegistry()
        self.file_search_path = file_search_path
        self.on_status = on_status
        self.label = label
        self.allow_web_search = allow_web_search
        self.spec = spec or resolve_spec()
        self._tool_defs = self._build_tools()
        self._system_prompt = apply_tool_policy(
            SYSTEM_PROMPT, self.spec.disabled_tools, {t["function"]["name"] for t in self._tool_defs}
        )

    async def _status(self, msg: str):
        if self.on_status:
            await self.on_status(msg)

    def _build_tools(self) -> list[dict]:
        """Build tool definitions — full set matching the original agent."""
        all_defs = self.tools.get_definitions()
        # Keep tools relevant for sub-question answering
        allowed = {
            "file_search",
            "read_file",
            "markitdown",
            "retrieve",
            "list_files",
            "tree",
            "calculator",
            "submit_answer",
        }
        if self.allow_web_search:
            allowed.add("web_search")
        # The spec's disabled_tools win over the sub-agent allowlist, so a
        # benchmark can strip a tool globally without editing this file.
        return [
            t for t in all_defs if t["function"]["name"] in allowed and self.spec.is_tool_enabled(t["function"]["name"])
        ]

    @staticmethod
    def _is_usable_answer(text: str) -> bool:
        """Whether *text* can be trusted as the answer to the sub-question.

        Rejects empty output, raw reasoning/channel markup, and bare meta words
        ("thought", "ok", ...) — accepting those would silently poison the
        decompose result and every placeholder filled from it.
        """
        stripped = (text or "").strip()
        if len(stripped) < 2:
            return False
        if _JUNK_ANSWER.search(stripped):
            return False
        if stripped.strip(" .:!?*_`\"'").lower() in _META_ANSWERS:
            return False
        return True

    async def run(self, question: str, max_steps: int = 10, known_facts: str = "") -> str:
        """Run a mini agent session to answer a single sub-question.

        Uses the full SYSTEM_PROMPT and tools, just like the original agent.
        This preserves understanding of domain-specific terms (e.g. "holder"
        in football = defending champion, not host).

        Args:
            question: The sub-question to answer.
            max_steps: Maximum LLM calls before giving up.
            known_facts: Answers already collected from earlier sub-questions.
                Supplied when a placeholder in *question* could not be filled,
                so the sub-agent can bridge the gap instead of failing outright.

        Returns:
            The answer string, or an error/empty message.
        """
        await self._status(f"Starting: {question[:80]}...")

        if known_facts:
            user_content = (
                "Facts already established from earlier sub-questions — use them, "
                "do not re-derive them:\n"
                f"{known_facts}\n\n"
                f"Now answer this sub-question: {question}"
            )
        else:
            user_content = question

        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_content},
        ]
        tool_defs = self._tool_defs
        api_errors = 0

        for step in range(max_steps):
            result = await self.llm.generate(messages, tools=tool_defs)
            content = (result.text or "").strip()
            tool_calls = result.tool_calls

            if content.startswith("[LLM API error"):
                api_errors += 1
                await self._status(f"  ! LLM error ({api_errors}/{max_steps}): {content[:160]}")
                if api_errors >= 2:
                    # 同一份 history 連續失敗兩次：再重試只是燒步數，直接回報失敗
                    return f"(sub-agent LLM error: {content[:200]})"
                messages.append(
                    {"role": "user", "content": "The previous call failed. Try again with a valid tool call."}
                )
                continue

            # Agent called submit_answer — extract and return
            if tool_calls:
                rejected: dict[str, str] = {}
                for tc in tool_calls:
                    if tc.name == "submit_answer":
                        try:
                            raw_args = tc.arguments
                            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except json.JSONDecodeError:
                            args = {}
                        answer = (args.get("answer") or "").strip()
                        if self._is_usable_answer(answer):
                            await self._status(f"Answer: {answer[:100]}")
                            return answer
                        # 提交的是思考片段／空字串，不算答案：退回繼續搜尋
                        await self._status(f"  ! submit_answer got unusable answer ({answer[:60]!r}) — keep searching")
                        rejected[tc.id] = (
                            "Rejected: that was not a concrete answer. Use the tool results above "
                            "to find the specific fact (name / year / number), then call "
                            "submit_answer again with only that fact."
                        )

                # Other tool calls — execute them and continue.
                # 組裝順序必須是 assistant → tool(1) → tool(2)…；assistant 訊息
                # 只能 append 一次，且每個 tool_call 都要有對應的 tool 回覆，
                # 否則 OpenAI 相容 API 會因訊息序列不合法而報錯。
                messages.append(result.model_dump())
                for tc in tool_calls:
                    if tc.name == "submit_answer":
                        # submit_answer 不是真的工具（registry 沒註冊），只回駁回訊息
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": rejected.get(tc.id, "Rejected."),
                                "name": tc.name,
                            }
                        )
                        continue
                    try:
                        args = json.loads(tc.arguments) if isinstance(tc.arguments, str) else (tc.arguments or {})
                    except json.JSONDecodeError:
                        args = {}
                    await self._status(f"  ↳ {tc.name}({str(args)[:120]})")
                    try:
                        resp = await self.tools.execute(tc.name, args, file_search_path=self.file_search_path)
                        output = tool_text(resp)
                    except Exception as e:
                        output = f"Error: {e}"

                    await self._status(f"  ← {tc.name}: {' '.join(output.split())[:240] or '(empty)'}")
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": output[:3000], "name": tc.name})
                continue

            # No tool call but has text — agent might be done
            if content:
                if not self._is_usable_answer(content):
                    # 思考/頻道殘留，不是答案
                    await self._status(f"  ! non-answer text ({content[:60]!r}) — forcing a tool call")
                    messages.append(result.model_dump())
                    messages.append(
                        {
                            "role": "user",
                            "content": "Your last message was not an answer. Call a tool now (file_search / read_file), then call submit_answer with the specific fact.",
                        }
                    )
                    continue
                # Check if it looks like a final answer (short, factual)
                if len(content.split()) <= 30:
                    await self._status(f"Answer: {content[:100]}")
                    return content
                # Long text without tool call — prompt to use tools
                messages.append(result.model_dump())
                messages.append(
                    {
                        "role": "user",
                        "content": "You must call a tool. Use file_search to find the answer, then submit_answer with the specific fact.",
                    }
                )
                continue

            # Neither tool call nor text — prompt again
            messages.append({"role": "user", "content": "Call submit_answer with your answer."})

        # Exhausted steps — try to extract from last assistant message
        last_content = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                last_content = msg["content"].strip()
                if last_content:
                    break
        if last_content and self._is_usable_answer(last_content) and len(last_content.split()) <= 50:
            return last_content
        return "(not found within step limit)"
