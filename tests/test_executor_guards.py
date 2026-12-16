"""Unit tests for the extracted ``ExecutorMixin`` guards and parsers.

These cover the pure/deterministic helpers that ``_execute_tool`` delegates
to: tool-call shape parsing, argument parsing, repeat-call blocking,
ranking-question detection, web_search denial, decompose caching, and the
submit_answer / direct-response branches.
"""

from __future__ import annotations

import pytest

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.models.schemas import AgentState


@pytest.fixture
def graph() -> AgentGraph:
    return AgentGraph()


# === tool call shape parsing ===


def test_tool_call_name_args_openai_format(graph):
    tc = {"id": "c1", "function": {"name": "retrieve", "arguments": '{"query": "q"}'}}
    name, args = graph._tool_call_name_args(tc)
    assert name == "retrieve"
    assert args == '{"query": "q"}'


def test_tool_call_name_args_flat_dict(graph):
    tc = {"id": "c1", "name": "read_file", "arguments": {"path": "a.txt"}}
    name, args = graph._tool_call_name_args(tc)
    assert name == "read_file"
    assert args == {"path": "a.txt"}


def test_tool_call_name_args_object(graph):
    from types import SimpleNamespace

    tc = SimpleNamespace(id="c9", name="list_files", arguments="{}")
    name, args = graph._tool_call_name_args(tc)
    assert name == "list_files"
    assert args == "{}"


def test_tool_call_id_and_message(graph):
    tc = {"id": "call_42", "function": {"name": "x", "arguments": "{}"}}
    assert graph._tool_call_id(tc) == "call_42"
    msg = graph._tool_message(tc, "x", "output text")
    assert msg == {"role": "tool", "tool_call_id": "call_42", "content": "output text", "name": "x"}


# === argument parsing ===


def test_parse_tool_arguments_empty_defaults_to_dict(graph):
    args, err = graph._parse_tool_arguments("", "read_file")
    assert args == {}
    assert err is None
    args, err = graph._parse_tool_arguments(None, "read_file")
    assert args == {}


def test_parse_tool_arguments_json_string(graph):
    args, err = graph._parse_tool_arguments('{"path": "a.txt", "n": 3}', "read_file")
    assert err is None
    assert args == {"path": "a.txt", "n": 3}


def test_parse_tool_arguments_dict_passthrough(graph):
    args, err = graph._parse_tool_arguments({"a": 1}, "x")
    assert err is None
    assert args == {"a": 1}


def test_parse_tool_arguments_invalid_json_errors(graph):
    args, err = graph._parse_tool_arguments("{not json", "read_file")
    assert args is None
    assert err is not None and "Invalid JSON" in err


def test_parse_tool_arguments_non_object_json_errors(graph):
    args, err = graph._parse_tool_arguments("[1, 2, 3]", "read_file")
    assert args is None
    assert err is not None and "Invalid JSON" in err


# === repeat-call blocking ===


def _state_with_tool_calls(calls: list[dict]) -> AgentState:
    return AgentState(question="t", messages=[{"role": "assistant", "tool_calls": calls}])


def test_should_block_repeat_after_two_identical_calls(graph):
    call = {"function": {"name": "list_files", "arguments": "{}"}}
    state = _state_with_tool_calls([call, dict(call)])
    assert graph._should_block_repeat(state, "list_files", {}) is True


def test_should_not_block_first_or_different_args(graph):
    call = {"function": {"name": "list_files", "arguments": "{}"}}
    state = _state_with_tool_calls([call])
    assert graph._should_block_repeat(state, "list_files", {}) is False
    state2 = _state_with_tool_calls([call, dict(call)])
    assert graph._should_block_repeat(state2, "list_files", {"path": "sub"}) is False


def test_submit_answer_never_blocked(graph):
    call = {"function": {"name": "submit_answer", "arguments": '{"answer": "x"}'}}
    state = _state_with_tool_calls([call, dict(call), dict(call)])
    assert graph._should_block_repeat(state, "submit_answer", {"answer": "x"}) is False


# === ranking question / web_search denial ===


@pytest.mark.parametrize(
    "q", ["what is the tallest building", "show the ranking table", "top 200 list", "rank of the team"]
)
def test_is_ranking_question_positive(graph, q):
    assert graph._is_ranking_question(q) is True


def test_is_ranking_question_negative(graph):
    assert graph._is_ranking_question("who wrote the book") is False


def test_web_search_denied_when_disabled(graph):
    state = AgentState(question="anything", allow_web_search=False)
    denial = graph._web_search_denial(state, "web_search", {"query": "q"})
    assert denial is not None and "disabled" in denial


def test_web_search_denied_for_ranking_question(graph):
    state = AgentState(question="what is the tallest building in the world", allow_web_search=True)
    denial = graph._web_search_denial(state, "web_search", {"query": "tallest building height"})
    assert denial is not None and "ranking" in denial


def test_web_search_allowed_for_dewey_lookup_on_ranking_question(graph):
    state = AgentState(question="what is the tallest building ranking", allow_web_search=True)
    denial = graph._web_search_denial(state, "web_search", {"query": "dewey decimal 823 classification"})
    assert denial is None


def test_web_search_allowed_normally(graph):
    state = AgentState(question="who is the author", allow_web_search=True)
    assert graph._web_search_denial(state, "web_search", {"query": "author name"}) is None
    # non-web_search tools are never denied here
    assert graph._web_search_denial(state, "file_search", {}) is None


# === decompose caching ===


def test_decompose_completed_output_returns_cached(graph):
    messages = [{"role": "assistant", "content": "ok"}, {"role": "tool", "name": "decompose", "content": "Sub 1: done"}]
    out = graph._decompose_completed_output(messages)
    assert out is not None and "already completed" in out and "Sub 1: done" in out


def test_decompose_completed_output_none_when_not_run(graph):
    assert graph._decompose_completed_output([{"role": "assistant", "content": "hi"}]) is None


# === direct response (no tool calls) ===


def test_direct_response_empty_content_noop(graph):
    state = AgentState(question="q", messages=[{"role": "assistant", "content": "  "}])
    assert graph._handle_direct_response(state) == {}


def test_direct_response_filler_gets_nudge(graph):
    state = AgentState(
        question="real question",
        messages=[{"role": "assistant", "content": "I am ready to proceed with the base directory."}],
    )
    update = graph._handle_direct_response(state)
    assert "answer" not in update
    assert update["messages"][-1]["role"] == "user"
    assert "did NOT answer" in update["messages"][-1]["content"]


def test_direct_response_text_becomes_pending_answer(graph):
    state = AgentState(question="q", messages=[{"role": "assistant", "content": "The capital is Paris."}])
    update = graph._handle_direct_response(state)
    assert update["answer"] == "The capital is Paris."
    assert update["finished"] is False
    assert update["awaiting_verification"] is True


def test_direct_response_filler_not_nudged_when_answer_exists(graph):
    state = AgentState(
        question="q", answer="already have one", messages=[{"role": "assistant", "content": "ready to proceed"}]
    )
    update = graph._handle_direct_response(state)
    # answer already set -> treated as a normal answer update, not a nudge
    assert update.get("answer") == "ready to proceed"
