from __future__ import annotations

import asyncio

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


# --- KV Cache prefix stability tests ---

def test_agent_state_has_plan_hash_fields():
    state = AgentState(question="test")
    assert state.last_plan_hash == ""
    assert state.last_system_content_hash == ""


def test_agent_state_plan_hash_fields_custom():
    state = AgentState(question="test", last_plan_hash="abc123", last_system_content_hash="def456")
    assert state.last_plan_hash == "abc123"
    assert state.last_system_content_hash == "def456"


def test_build_state_update_accepts_plan_hash_fields():
    graph = AgentGraph()
    state = AgentState(question="test")
    update = graph._build_state_update(state, {
        "last_plan_hash": "hash1",
        "last_system_content_hash": "hash2",
    })
    assert update["last_plan_hash"] == "hash1"
    assert update["last_system_content_hash"] == "hash2"


def test_plan_clears_plan_hash():
    graph = AgentGraph()
    state = AgentState(
        question="test",
        plan=["old step 1", "old step 2"],
        plan_index=2,
        step_results=["done1", "done2"],
        last_plan_hash="old_hash",
    )
    from unittest.mock import AsyncMock, MagicMock

    graph.llm = MagicMock()
    graph.llm.generate = AsyncMock(return_value=MagicMock(text="1. New step A\n2. New step B"))
    graph._current_trace = MagicMock()
    graph._current_trace.span.return_value = MagicMock()

    result = asyncio.run(graph._plan(state))
    assert result["last_plan_hash"] == ""
    assert result["plan"] == ["New step A", "New step B"]


def test_compact_messages_preserves_prefix():
    """After compaction, positions 0 (system) and 1 (first user) are preserved."""
    graph = AgentGraph()
    system_msg = {"role": "system", "content": "System prompt"}
    question_msg = {"role": "user", "content": "What is X?"}
    messages = [system_msg, question_msg]

    for i in range(25):
        messages.append({"role": "assistant", "content": f"step {i}"})
        messages.append({"role": "tool", "content": f"result {i}"})

    from unittest.mock import AsyncMock, MagicMock

    graph.llm = MagicMock()
    graph.llm.generate = AsyncMock(return_value=MagicMock(text="Summary of findings."))

    result = asyncio.run(graph._compact_messages(messages))

    assert result[0] is system_msg
    assert result[1] is question_msg
    assert "[Technical Findings Summary]" in result[2]["content"]
    assert "Summary of findings." in result[2]["content"]


def test_compact_messages_no_compact_under_threshold():
    graph = AgentGraph()
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    for i in range(10):
        messages.append({"role": "assistant", "content": f"msg {i}"})

    result = asyncio.run(graph._compact_messages(messages))
    assert result == messages


def test_compact_messages_includes_existing_summary_in_prompt():
    """When re-compacting, the existing summary is passed as context."""
    graph = AgentGraph()
    system_msg = {"role": "system", "content": "System prompt"}
    question_msg = {"role": "user", "content": "What is X?"}
    old_summary = {"role": "system", "content": "[Technical Findings Summary]\nPrevious findings."}
    messages = [system_msg, question_msg, old_summary]

    for i in range(25):
        messages.append({"role": "assistant", "content": f"step {i}"})

    from unittest.mock import AsyncMock, MagicMock

    graph.llm = MagicMock()

    captured_prompt = None
    async def capture_generate(msgs, **kwargs):
        nonlocal captured_prompt
        captured_prompt = msgs[0]["content"]
        return MagicMock(text="Updated summary.")

    graph.llm.generate = capture_generate

    result = asyncio.run(graph._compact_messages(messages))

    assert "Previous findings." in captured_prompt
    assert "Updated summary." in result[2]["content"]
