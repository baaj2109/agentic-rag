from __future__ import annotations

import time

from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient

REWRITE_PROMPT = """You are a query expansion specialist. 
Rewrite the following question to improve retrieval and tool selection.

Rules:
1. **Maintain Context**: Use the conversation history to resolve pronouns ("it", "they") or context.
2. **Handle System Queries**: If the question is about the agent's current state, location, tools, or search path (e.g., "Where are we?", "Current path?"), DO NOT turn it into a general technical tutorial. Keep it focused on the agent's internal state.
3. **Be Specific**: Expand technical terms or project-specific jargon if context allows.
4. **Output Only**: Return ONLY the rewritten text. No preamble.

Conversation History:
{history}

Original Question: {question}
Rewritten Question:"""


async def rewrite_question(question: str, history: str = "", llm: LLMClient | None = None) -> str:
    """Rewrite a user question for better semantic retrieval.

    Args:
        question: Original user question.
        history: Formatted conversation history.
        llm: Optional LLM client instance.

    Returns:
        str: Rewritten question.
    """
    start = time.time()
    if llm is None:
        llm = LLMClient()

    if settings.debug:
        print(f"\n─── [rewrite] ───")
        print(f"  in.question = {question[:200]}")
        if history:
            print(f"  in.history_len = {len(history)}")

    result = await llm.generate(
        [{"role": "user", "content": REWRITE_PROMPT.format(question=question, history=history or "(no history)")}],
    )
    rewritten = (result.get("content") or "").strip()
    if not rewritten:
        rewritten = question

    if settings.debug:
        print(f"  out.rewritten = {rewritten[:200]}")

    return rewritten
