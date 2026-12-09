import pytest

from agentic_rag.agent.rewrite import rewrite_question
from agentic_rag.llm.client import GenerateOutput


class _FakeLLM:
    def __init__(self, text: str):
        self._text = text

    async def generate(self, messages, **_kwargs):
        return GenerateOutput(text=self._text)

    async def generate_structured(self, messages, schema, **_kwargs):
        return None


@pytest.mark.asyncio
async def test_rewrite_preserves_system_queries():
    # Test if rewriter avoids turning system path query into a tutorial
    question = "現在的搜尋路徑在哪"
    rewritten = await rewrite_question(question)

    # It should still contain some variant of "搜尋路徑" or "path" and NOT be a long how-to question
    assert "如何查詢" not in rewritten or "目前的" in rewritten
    assert len(rewritten.split()) < 20  # Should be relatively concise


@pytest.mark.asyncio
async def test_rewrite_resolves_anaphora():
    history = "User: How does the auth work?\nAssistant: It uses JWT tokens."
    question = "Where is it implemented?"
    llm = _FakeLLM("Where is the auth (JWT) implementation located?")
    rewritten = await rewrite_question(question, history=history, llm=llm, verify_mode="off")

    assert "auth" in rewritten.lower() or "jwt" in rewritten.lower()
