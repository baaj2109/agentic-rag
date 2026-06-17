from __future__ import annotations

import time

from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient

REWRITE_PROMPT = """Rewrite the following question for better semantic search.
Expand abbreviations, clarify ambiguous terms, and make it specific for retrieval.
If conversation history is provided, use it to resolve anaphora (like "it", "this", "that") and maintain context.
Keep the original language. Output ONLY the rewritten question, nothing else.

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
