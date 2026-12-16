"""Unit tests for ``LLMClient._parse_action_envelope`` and its helpers.

The action envelope is the deterministic control signal that replaced the
fragile ``[STEP_DONE]`` prose token, so parsing must be tolerant (code fences,
surrounding prose, legacy ``tool_call`` shape) yet strict enough to ignore
unrelated JSON objects.
"""

from __future__ import annotations

from agentic_rag.llm.client import LLMClient, _balanced_json_objects, _json_candidates, _normalize_action_data


def test_empty_content_returns_none():
    assert LLMClient._parse_action_envelope("") is None
    assert LLMClient._parse_action_envelope(None) is None  # type: ignore[arg-type]


def test_step_envelope_parsed():
    content = '{"stage": "step", "tool": "file_search", "args": {"pattern": "tapestry"}, "rationale": "find file"}'
    env = LLMClient._parse_action_envelope(content)
    assert env == {
        "stage": "step",
        "step_index": None,
        "tool": "file_search",
        "args": {"pattern": "tapestry"},
        "done": False,
        "answer": None,
        "rationale": "find file",
    }


def test_answer_envelope_parsed():
    env = LLMClient._parse_action_envelope('{"stage": "answer", "answer": "Jens Kidman", "done": true}')
    assert env["stage"] == "answer"
    assert env["answer"] == "Jens Kidman"
    assert env["done"] is True


def test_blocked_stage_accepted_unknown_stage_falls_back_to_step():
    blocked = LLMClient._parse_action_envelope('{"stage": "blocked", "rationale": "cannot proceed"}')
    assert blocked["stage"] == "blocked"
    weird = LLMClient._parse_action_envelope('{"stage": "explode", "tool": "x"}')
    assert weird["stage"] == "step"


def test_args_json_string_is_decoded():
    env = LLMClient._parse_action_envelope(
        '{"stage": "step", "tool": "read_file", "args": "{\\"path\\": \\"a.txt\\"}"}'
    )
    assert env["args"] == {"path": "a.txt"}


def test_args_non_dict_becomes_empty():
    env = LLMClient._parse_action_envelope('{"stage": "step", "tool": "x", "args": [1, 2]}')
    assert env["args"] == {}
    env2 = LLMClient._parse_action_envelope('{"stage": "step", "tool": "x", "args": "not json"}')
    assert env2["args"] == {}


def test_answer_and_step_index_coercion():
    env = LLMClient._parse_action_envelope('{"stage": "answer", "answer": 42, "step_index": "3"}')
    assert env["answer"] == "42"
    assert env["step_index"] == 3
    env2 = LLMClient._parse_action_envelope('{"stage": "answer", "answer": "x", "step_index": "abc"}')
    assert env2["step_index"] is None


def test_legacy_tool_call_shape_becomes_step():
    env = LLMClient._parse_action_envelope('{"tool_call": {"name": "retrieve", "arguments": {"query": "q"}}}')
    assert env["stage"] == "step"
    assert env["tool"] == "retrieve"
    assert env["args"] == {"query": "q"}
    assert env["done"] is False


def test_legacy_tool_call_with_string_arguments_dropped():
    env = LLMClient._parse_action_envelope('{"tool_call": {"name": "x", "arguments": "raw string"}}')
    assert env["args"] == {}


def test_json_without_action_signals_is_ignored():
    assert LLMClient._parse_action_envelope('{"foo": 1, "bar": "baz"}') is None
    assert LLMClient._parse_action_envelope("just some prose, no json") is None


def test_code_fence_wrapped_envelope():
    content = 'Here is my action:\n```json\n{"stage": "step", "tool": "list_files", "args": {}}\n```\nDone.'
    env = LLMClient._parse_action_envelope(content)
    assert env["tool"] == "list_files"


def test_envelope_with_surrounding_prose():
    content = 'I will search now. {"stage": "step", "tool": "file_search", "args": {"pattern": "a"}} That is the plan.'
    env = LLMClient._parse_action_envelope(content)
    assert env["tool"] == "file_search"


def test_nested_braces_in_args():
    content = '{"stage": "step", "tool": "x", "args": {"outer": {"inner": 1}}}'
    env = LLMClient._parse_action_envelope(content)
    assert env["args"] == {"outer": {"inner": 1}}


def test_first_valid_envelope_wins():
    content = '{"foo": 1} then {"stage": "answer", "answer": "real"}'
    env = LLMClient._parse_action_envelope(content)
    assert env["answer"] == "real"


# === module-level helpers ===


def test_balanced_json_objects_extracts_pairs():
    blobs = _balanced_json_objects('pre {"a": {"b": 1}} mid {"c": 2} post')
    assert '{"a": {"b": 1}}' in blobs
    assert '{"c": 2}' in blobs
    # inner object is also yielded (depth returns to 0 only for outermost... verify)
    assert any('"b": 1' in b for b in blobs)


def test_json_candidates_include_fence_balanced_and_raw():
    content = '```json\n{"stage": "step"}\n``` tail {"x": 1}'
    candidates = _json_candidates(content)
    assert '{"stage": "step"}' in candidates
    assert content.strip() in candidates


def test_normalize_action_data_returns_none_for_non_action_dict():
    assert _normalize_action_data({"unrelated": True}) is None
    assert _normalize_action_data({"stage": "step"}) is not None  # stage alone is a signal
