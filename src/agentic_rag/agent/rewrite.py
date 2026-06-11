from __future__ import annotations

import time

from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.tracing import get_tracer

REWRITE_PROMPT = """Rewrite the following question for better semantic search.
Expand abbreviations, clarify ambiguous terms, and make it specific for retrieval.
Keep the original language. Output ONLY the rewritten question, nothing else.

Original: {question}
Rewritten:"""


async def rewrite_question(question: str, llm: LLMClient | None = None, **kwargs) -> str:
    """Rewrite a user question for better semantic retrieval.

    Args:
        question: Original user question.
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

    result = await llm.generate(
        [{"role": "user", "content": REWRITE_PROMPT.format(question=question)}],
    )
    rewritten = (result.get("content") or "").strip()
    if not rewritten:
        rewritten = question

    if result.usage:
        usage = {
            "input": result.usage.prompt_tokens,
            "output": result.usage.completion_tokens,
        }

    if settings.debug:
        print(f"  out.rewritten = {rewritten[:200]}")

            # 紀錄 Langfuse LLM generation
    trace = get_tracer().start_trace(
        "rewrite", input=question, metadata=kwargs,
    )
    if trace:
        trace.generation(
            name="chat_completion",
            model=kwargs.get("model",""),
            input={"question": question},
            output=rewritten,
            usage=usage,
            metadata={"latency_ms": int((time.time() - start) * 1000)},
        )
        trace.end()

    return rewritten
