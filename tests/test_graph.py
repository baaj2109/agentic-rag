from __future__ import annotations

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.models.schemas import AgentState


def test_route_ends_when_finished():
    graph = AgentGraph()
    state = AgentState(question="test", finished=True)
    assert graph._route(state) == "__end__"


def test_route_ends_when_answer_present():
    graph = AgentGraph()
    state = AgentState(question="test", answer="the answer")
    assert graph._route(state) == "__end__"


def test_route_ends_when_max_steps_zero():
    graph = AgentGraph()
    state = AgentState(question="test", max_steps=0)
    assert graph._route(state) == "__end__"


def test_route_execute_tool():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        messages=[{"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "retrieve", "arguments": "{}"}}]}],
    )
    assert graph._route(state) == "execute_tool"


def test_route_routes_content_to_execute_tool():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        messages=[{"role": "assistant", "content": "I think..."}],
    )
    assert graph._route(state) == "execute_tool"


def test_route_ends_when_empty_messages():
    graph = AgentGraph()
    state = AgentState(question="test")
    assert graph._route(state) == "__end__"


def test_route_finished_takes_priority_over_tool_calls():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        finished=True,
        messages=[{"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "retrieve", "arguments": "{}"}}]}],
    )
    assert graph._route(state) == "__end__"


def test_route_max_steps_zero_with_tool_calls():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        max_steps=0,
        messages=[{"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "retrieve", "arguments": "{}"}}]}],
    )
    assert graph._route(state) == "__end__"
