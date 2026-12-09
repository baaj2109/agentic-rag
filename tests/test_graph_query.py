from unittest.mock import AsyncMock
import pytest
from agentic_rag.agent.graph import AgentGraph
from agentic_rag.models.schemas import AgentState


@pytest.mark.asyncio
async def test_query_handles_dict_return():
    graph = AgentGraph()
    # Mock the internal graph's ainvoke method to return a dict, simulating LangGraph behavior
    mock_state_dict = {
        "question": "test question",
        "messages": [{"role": "assistant", "content": "mocked answer"}],
        "retrieved_chunks": [],
        "answer": "",
        "finished": False,
        "remaining_steps": 10,
    }
    graph._graph.ainvoke = AsyncMock(return_value=mock_state_dict)

    result = await graph.query("test question")

    assert isinstance(result, AgentState)
    assert result.answer == "mocked answer"
    assert result.question == "test question"
