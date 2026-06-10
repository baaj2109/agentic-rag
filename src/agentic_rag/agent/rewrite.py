from __future__ import annotations

from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient

REWRITE_PROMPT = """Rewrite the following question for better semantic search.
Expand abbreviations, clarify ambiguous terms, and make it specific for retrieval.
Keep the original language. Output ONLY the rewritten question, nothing else.

Original: {question}
Rewritten:"""


async def rewrite_question(question: str, llm: LLMClient | None = None) -> str:
    if llm is None:
        llm = LLMClient()

    if settings.debug:
        print(f"\n─── [rewrite] ───")
        print(f"  in.question = {question[:200]}")

    result = await llm.generate(
        [{"role": "user", "content": REWRITE_PROMPT.format(question=question)}],
        temperature=0.0,
        max_tokens=200,
    )
    rewritten = (result.get("content") or "").strip()
    if not rewritten:
        rewritten = question

    if settings.debug:
        print(f"  out.rewritten = {rewritten[:200]}")

    return rewritten
