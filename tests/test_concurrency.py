from __future__ import annotations

import asyncio
from unittest.mock import patch, AsyncMock
import pytest
from agentic_rag.agent.graph import AgentGraph

@pytest.mark.asyncio
async def test_concurrent_queries_isolation():
    """Test that multiple concurrent queries maintain their own state."""
    # Mock LLM and rewrite_question to avoid real API calls and hangs
    async def mock_generate(*args, **kwargs):
        await asyncio.sleep(0.1)
        return {
            "role": "assistant", 
            "content": "I am a mock assistant.",
            "tool_calls": [{"id": "1", "type": "function", "function": {"name": "submit_answer", "arguments": '{"answer": "Mocked response"}'}}]
        }

    with patch("agentic_rag.llm.client.LLMClient.generate", side_effect=mock_generate), \
         patch("agentic_rag.agent.graph.rewrite_question", side_effect=lambda q, **kwargs: q):
        
        graph = AgentGraph()
        
        questions = [
            "Hello, who are you?",
            "What is 2+2?",
            "List files in the root directory.",
        ]
        
        async def run_query(q, tid):
            return await graph.query(q, thread_id=tid)
            
        tasks = [
            run_query(questions[0], "thread_1"),
            run_query(questions[1], "thread_2"),
            run_query(questions[2], "thread_3"),
        ]
        
        results = await asyncio.gather(*tasks)
        
        assert len(results) == 3
        for res in results:
            assert res.answer is not None
            assert len(res.messages) > 0
            
        # Check that thread_1 doesn't have messages from thread_2
        # This is handled by LangGraph's checkpointer
        state1 = await graph._graph.aget_state({"configurable": {"thread_id": "thread_1"}})
        state2 = await graph._graph.aget_state({"configurable": {"thread_id": "thread_2"}})
        
        assert state1.values["question"] == questions[0]
        assert state2.values["question"] == questions[1]
