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


def test_route_ends_when_remaining_steps_zero():
    graph = AgentGraph()
    state = AgentState(question="test", remaining_steps=0)
    assert graph._route(state) == "__end__"


def test_route_execute_tool():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        messages=[{"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "retrieve", "arguments": "{}"}}]}],
    )
    assert graph._route(state) == "execute_tool"


def test_route_routes_content_to_reflect():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        messages=[{"role": "assistant", "content": "I think..."}],
    )
    assert graph._route(state) == "reflect"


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


def test_route_remaining_steps_zero_with_tool_calls():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        remaining_steps=0,
        messages=[{"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "retrieve", "arguments": "{}"}}]}],
    )
    assert graph._route(state) == "__end__"


def _plan_state(plan, plan_index=0, step_results=None, current_step_worked=False):
    return AgentState(
        question="test",
        plan=plan,
        plan_index=plan_index,
        step_results=step_results or [],
        current_step_worked=current_step_worked,
    )


def test_step_done_advances_when_step_worked():
    graph = AgentGraph()
    state = _plan_state(["search A", "search B"], plan_index=0, current_step_worked=True)
    idx, results, worked, nudge = graph._advance_plan_on_step_done(
        state, "Found A is 42 [STEP_DONE]", had_tool=False
    )
    assert idx == 1
    assert nudge is None
    assert worked is False
    assert results[0] == "Found A is 42"


def test_step_done_blocked_without_tool_action():
    graph = AgentGraph()
    state = _plan_state(["search A", "search B"], plan_index=0, current_step_worked=False)
    idx, results, worked, nudge = graph._advance_plan_on_step_done(
        state, "I guess A is 42 [STEP_DONE]", had_tool=False
    )
    assert idx == 0
    assert worked is False
    assert nudge is not None
    assert results == []


def test_step_done_uses_tool_call_this_turn():
    graph = AgentGraph()
    state = _plan_state(["search A"], plan_index=0, current_step_worked=False)
    idx, results, worked, nudge = graph._advance_plan_on_step_done(
        state, "got it [STEP_DONE]", had_tool=True
    )
    assert idx == 1
    assert nudge is None
    assert results[0] == "got it"


def test_step_done_caps_result_length():
    graph = AgentGraph()
    state = _plan_state(["search A"], plan_index=0, current_step_worked=True)
    long_text = "x" * 500 + " [STEP_DONE]"
    idx, results, worked, nudge = graph._advance_plan_on_step_done(state, long_text, had_tool=False)
    assert len(results[0]) == 200


def test_step_done_no_signal_unchanged():
    graph = AgentGraph()
    state = _plan_state(["search A", "search B"], plan_index=0, current_step_worked=True)
    idx, results, worked, nudge = graph._advance_plan_on_step_done(state, "still working", had_tool=True)
    assert idx == 0
    assert nudge is None
    assert worked is True
    assert results == []
