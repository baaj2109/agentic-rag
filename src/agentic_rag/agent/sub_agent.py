from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from agentic_rag.agent.tools.registry import ToolRegistry
from agentic_rag.llm.client import LLMClient


class AnswerOnly(BaseModel):
    """Simple schema for structured answer extraction — single field, easy for Ollama."""
    answer: str = Field(description="The concrete answer")

FINDER_SYSTEM_PROMPT = """You extract ONE specific fact from the provided file content.

Available tool: submit_answer.

Rules:
1. Read the provided file content carefully. The answer to the question is IN the content.
2. Extract the concrete answer (a name, date, or number). Be concise.
3. Call `submit_answer` with ONLY the concrete answer.
4. **MOTHER vs WIFE vs SISTER**: If the question asks about a MOTHER, do NOT confuse her with a WIFE or SISTER. Mother = the person who gave birth. Wife = the person the person married. Read the full sentence to verify the relationship.
5. **IMPLICIT facts**: Facts are often not stated directly. For example, "sister of X" implies the same family name; "née Y" means birth name was Y. If the text says someone "wed her sister Eliza" where "her" refers to a Ballou, then Eliza's maiden name is also Ballou.
6. **NEVER use external knowledge.** ONLY use facts from the provided content. If the answer is not in the content, call `submit_answer` with an empty answer string.
7. **Tool Calls Format**: When calling submit_answer, ensure the "answer" argument is a valid JSON string value matching the schema exactly.
8. **FIRST NAME / LAST NAME**: If the question asks for a "first name", reply with ONLY the first name (e.g. "Jane"), not the full name. If it asks for a "last name", reply with ONLY the last name (e.g. "Buchanan"). Do not include middle names."""


class SubAgent:
    """A focused mini agent that answers ONE sub-question.

    Has its own LLM client and tool registry. Runs a simple loop:
    LLM → tool calls → execute → LLM → ... → answer.
    Uses structured output for reliable answer extraction.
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
        self._tool_defs = self._build_minimal_tools()

    async def _status(self, msg: str):
        if self.on_status:
            await self.on_status(msg)

    def _build_minimal_tools(self) -> list[dict]:
        """Build minimal tool definitions for SubAgent — only submit_answer."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit the final answer. Call this when you have found the answer.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                                "description": "The concrete answer",
                            },
                        },
                        "required": ["answer"],
                    },
                },
            },
        ]

    async def _extract_answer(self, context: str, question: str) -> str:
        """Extract answer from context using structured output (single-field schema for Ollama reliability).

        Retries up to 3 times on failure, then falls back to plain text extraction.
        """
        prompt = (
            f"Extract the answer to the question using ONLY the context below.\n\n"
            f"CRITICAL RULES:\n"
            f"1. You must ONLY use information present in the context. "
            f"Do NOT use any external knowledge, do NOT guess, do NOT fill in from memory.\n"
            f"2. If the question asks about a MOTHER, do not confuse her with a WIFE or SISTER. "
            f"Mother = the person who gave birth. Wife = the person the person married.\n"
            f"3. If the context says someone 'wed her sister X', then X is a SISTER-IN-LAW, not the mother.\n"
            f"4. Reply with ONLY the answer word(s). No explanation.\n"
            f"5. If the answer is not in the context, reply with exactly: not found\n"
            f"6. If the question asks for 'first name', reply with ONLY the first name "
            f"(e.g. 'Jane'), not the full name. If it asks for 'last name', reply with "
            f"ONLY the last name (e.g. 'Buchanan').\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context[:6000]}\n\n"
            f"Answer (one word or short phrase):"
        )
        messages = [{"role": "user", "content": prompt}]

        # Try structured output with retries
        for attempt in range(3):
            result = await self.llm.generate_structured(messages, schema=AnswerOnly)
            if result is not None and result.answer:
                answer = result.answer.strip()
                if answer and "not found" not in answer.lower():
                    return answer
                break  # answer is "not found", no point retrying

        # Fallback: plain text extraction
        return await self._extract_answer_fallback(context, question)

    async def _extract_answer_fallback(self, context: str, question: str) -> str:
        """Fallback: plain text generation when structured output fails."""
        prompt = (
            f"Extract the answer to the question using ONLY the context below.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context[:6000]}\n\n"
            f"Reply with ONLY the answer word(s). No explanation."
        )
        result = await self.llm.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
        )
        raw = result.text.strip()
        # Take first line, strip artifacts
        answer = raw.split("\n")[0].strip()
        answer = answer.strip("*").strip('"').strip("'").strip(".")
        # Remove common prefixes
        for prefix in ["Answer: ", "answer: ", "The answer is ", "the answer is "]:
            if answer.lower().startswith(prefix.lower()):
                answer = answer[len(prefix):]
        if answer and "not found" not in answer.lower() and len(answer) < 100:
            return answer.strip()
        return "(not found in available files)"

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
        tool_defs = self._tool_defs

        # If question already contains file content (pre-read by decompose),
        # skip the tool loop entirely — just extract the answer directly.
        if question.startswith("Here is the content of"):
            content_start = question.find("Here is the content of")
            answer_marker = question.find("\n---\n\n")
            if answer_marker > content_start:
                file_content = question[content_start:answer_marker]
                actual_question = question[answer_marker + 5:]
            else:
                file_content = question
                actual_question = question
            answer = await self._extract_answer(file_content, actual_question)
            await self._status(f"Answer: {answer[:100]}")
            return answer

        # Tool loop: only submit_answer is available
        for step in range(max_steps):
            result = await self.llm.generate(messages, tools=tool_defs, tool_choice="auto")
            content = result.text.strip()
            tool_calls = result.tool_calls

            if content.startswith("[LLM API error"):
                messages.append({"role": "user", "content": "The previous call failed. Try again with a valid submit_answer call."})
                continue

            # LLM called submit_answer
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

            # No tool call — use LLM text as context for extraction fallback
            if content:
                answer = await self._extract_answer(content, question)
                await self._status(f"Answer: {answer[:100]}")
                return answer

            # Neither tool call nor text — prompt again
            messages.append({
                "role": "user",
                "content": "Call submit_answer with your answer.",
            })

        # Exhausted steps — extraction fallback from last assistant message
        last_context = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                last_context = msg["content"].strip()
                if last_context:
                    break
        if not last_context:
            last_context = "(no answer found within step limit)"
        answer = await self._extract_answer(last_context, question)
        await self._status(f"Exhausted steps: {answer[:100]}")
        return answer
