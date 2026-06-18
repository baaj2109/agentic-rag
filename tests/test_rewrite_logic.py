import pytest
import asyncio
from agentic_rag.agent.rewrite import rewrite_question

@pytest.mark.asyncio
async def test_rewrite_preserves_system_queries():
    # Test if rewriter avoids turning system path query into a tutorial
    question = "現在的搜尋路徑在哪"
    rewritten = await rewrite_question(question)
    
    # It should still contain some variant of "搜尋路徑" or "path" and NOT be a long how-to question
    assert "如何查詢" not in rewritten or "目前的" in rewritten
    assert len(rewritten.split()) < 20 # Should be relatively concise

@pytest.mark.asyncio
async def test_rewrite_resolves_anaphora():
    history = "User: How does the auth work?\nAssistant: It uses JWT tokens."
    question = "Where is it implemented?"
    rewritten = await rewrite_question(question, history=history)
    
    assert "auth" in rewritten.lower() or "jwt" in rewritten.lower()
