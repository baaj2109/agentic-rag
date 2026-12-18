"""Offline tests for the declarative graph configuration.

No LLM or network access: everything here exercises :class:`GraphSpec` and the
bypass wiring in :class:`AgentGraph` directly.
"""

from __future__ import annotations

import pytest

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.agent.graph_spec import NODE_NAMES, GraphSpec, resolve_spec
from agentic_rag.agent.prompts import PLANNER_PROMPT, SYSTEM_PROMPT
from agentic_rag.models.schemas import AgentState


# === Validation ===


def test_unknown_node_is_rejected_with_the_valid_names():
    with pytest.raises(ValueError) as exc:
        GraphSpec.from_dict({"disabled_nodes": "discover"})
    assert "unknown node" in str(exc.value)
    for name in NODE_NAMES:
        assert name in str(exc.value)


def test_required_nodes_cannot_be_disabled():
    with pytest.raises(ValueError) as exc:
        GraphSpec.from_dict({"disabled_nodes": ["agent", "execute_tool"]})
    assert "required node" in str(exc.value)


def test_csv_and_list_forms_are_equivalent():
    assert (
        GraphSpec.from_dict({"disabled_nodes": "reflect,planner"}).disabled_nodes
        == GraphSpec.from_dict({"disabled_nodes": ["reflect", "planner"]}).disabled_nodes
    )


# === Layering ===


def test_merged_layers_only_add_restrictions():
    base = GraphSpec.from_dict({"disabled_nodes": ["reflect"]})
    merged = base.merged({"disabled_tools": ["ask_user"]}, disabled_nodes=["planner"])
    assert merged.disabled_nodes == frozenset({"reflect", "planner"})
    assert merged.disabled_tools == frozenset({"ask_user"})


def test_empty_overlay_does_not_erase_earlier_layers():
    base = GraphSpec.from_dict({"disabled_tools": ["web_search"]})
    assert base.merged(GraphSpec(name="other")).disabled_tools == frozenset({"web_search"})


def test_merged_overrides_scalars():
    assert GraphSpec().merged(max_steps=12).max_steps == 12
    assert GraphSpec().merged({"rewrite_enabled": False}).rewrite_enabled is False


def test_from_env_reads_settings(tmp_path):
    spec = GraphSpec.from_env(
        {
            "agent_disabled_nodes": "reflect",
            "agent_disabled_tools": "ask_user, web_search",
            "agent_rewrite_enabled": "false",
            "agent_profile": "",
        }
    )
    assert spec.disabled_nodes == frozenset({"reflect"})
    assert spec.disabled_tools == frozenset({"ask_user", "web_search"})
    assert spec.rewrite_enabled is False


def test_rewrite_verify_defaults_to_on():
    """Drift verification is a safety feature, so it is opt-out not opt-in."""
    assert GraphSpec().rewrite_verify == "verify"
    assert GraphSpec().rewrite_verify_retries == 1


def test_rewrite_verify_from_env():
    spec = GraphSpec.from_env({"agent_rewrite_verify": "heuristic", "agent_rewrite_verify_retries": "3"})
    assert spec.rewrite_verify == "heuristic"
    assert spec.rewrite_verify_retries == 3


def test_rewrite_verify_rejects_unknown_mode():
    with pytest.raises(ValueError):
        GraphSpec(rewrite_verify="sometimes")


def test_rewrite_verify_retries_are_bounded():
    with pytest.raises(ValueError):
        GraphSpec(rewrite_verify_retries=9)


def test_from_env_profile_then_inline_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    profile = profiles / "myprof.yaml"
    profile.write_text("name: myprof\ndisabled_tools: [web_search]\n", encoding="utf-8")

    spec = GraphSpec.from_env(
        {
            "agent_profile": "myprof",
            "agent_disabled_tools": "ask_user",
            "agent_rewrite_enabled": "true",
            "agent_disabled_nodes": "",
        }
    )
    assert spec.name == "myprof"
    assert spec.disabled_tools == frozenset({"web_search", "ask_user"})


def test_resolve_spec_accepts_dict_and_model():
    assert resolve_spec({"max_steps": 7}).max_steps == 7
    spec = GraphSpec(max_steps=9)
    assert resolve_spec(spec) is spec


# === Node bypasses ===


@pytest.mark.asyncio
async def test_disabled_reflect_accepts_the_answer_without_verification():
    graph = AgentGraph(spec=GraphSpec(disabled_nodes=["reflect"]))
    node = graph._node("reflect", graph._reflect)

    update = await node(AgentState(question="q", answer="Jane"))
    assert update["finished"] is True
    assert update["awaiting_verification"] is False


@pytest.mark.asyncio
async def test_disabled_reflect_does_nothing_without_an_answer():
    graph = AgentGraph(spec=GraphSpec(disabled_nodes=["reflect"]))
    node = graph._node("reflect", graph._reflect)
    assert await node(AgentState(question="q")) == {}


@pytest.mark.asyncio
async def test_disabled_planner_clears_the_plan():
    graph = AgentGraph(spec=GraphSpec(disabled_nodes=["planner"]))
    node = graph._node("planner", graph._plan)

    update = await node(AgentState(question="q", plan=["1. search"], plan_index=1))
    assert update["plan"] == []
    assert update["plan_index"] == 0
    assert update["step_results"] == []


@pytest.mark.asyncio
async def test_disabled_auto_decompose_is_a_noop():
    graph = AgentGraph(spec=GraphSpec(disabled_nodes=["auto_decompose"]))
    node = graph._node("auto_decompose", graph._auto_decompose)
    assert await node(AgentState(question="q")) == {}


def test_enabled_node_is_passed_through_untouched():
    graph = AgentGraph(spec=GraphSpec())
    assert graph._node("reflect", graph._reflect) == graph._reflect


def test_every_node_has_a_bypass_or_is_required():
    """A node without a documented bypass would silently run its real body."""
    from agentic_rag.agent.graph_spec import NODE_BYPASS, REQUIRED_NODES

    assert set(NODE_BYPASS) | REQUIRED_NODES == set(NODE_NAMES)
    assert not set(NODE_BYPASS) & REQUIRED_NODES


# === Routers honour the spec ===


def test_route_after_planner_skips_decompose_when_disabled():
    plan_state = AgentState(question="q", plan=["Sub-question 1: what year?", "Sub-question 2: who?"])
    enabled = AgentGraph(spec=GraphSpec())
    assert enabled._route_after_planner(plan_state) == "auto_decompose"

    disabled = AgentGraph(spec=GraphSpec(disabled_nodes=["auto_decompose"]))
    assert disabled._route_after_planner(plan_state) == "agent"


def test_route_after_reflect_honours_max_reflect_failures():
    state = AgentState(question="q", plan=["1. search"], reflect_failures=2, remaining_steps=10)
    assert AgentGraph(spec=GraphSpec(max_reflect_failures=3))._route_after_reflect(state) == "planner"
    assert AgentGraph(spec=GraphSpec(max_reflect_failures=2))._route_after_reflect(state) == "__end__"


def test_route_after_reflect_ends_when_planner_is_disabled():
    state = AgentState(question="q", plan=["1. search"], reflect_failures=2, remaining_steps=10)
    graph = AgentGraph(spec=GraphSpec(disabled_nodes=["planner"]))
    assert graph._route_after_reflect(state) == "__end__"


# === Tool policy ===


def test_disabled_tool_is_hidden_and_never_called():
    graph = AgentGraph(spec=GraphSpec(disabled_tools=["ask_user"]))
    names = [t["function"]["name"] for t in graph._build_tools(AgentState(question="q"))]
    assert "ask_user" not in names
    assert "submit_answer" in names


@pytest.mark.asyncio
async def test_execute_tool_refuses_a_disabled_tool():
    graph = AgentGraph(spec=GraphSpec(disabled_tools=["ask_user"]))
    state = AgentState(
        question="q",
        messages=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "ask_user", "arguments": '{"question": "switch?"}'}}],
            }
        ],
    )

    update = await graph._execute_tool(state)
    tool_msgs = [m for m in update["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "disabled" in tool_msgs[0]["content"]


def test_prompt_no_longer_advertises_a_disabled_tool():
    graph = AgentGraph(spec=GraphSpec(disabled_tools=["ask_user"]))
    system = graph._apply_tool_policy(SYSTEM_PROMPT)
    assert "ask_user" not in system
    # The rule survives but now describes the non-interactive switch.
    assert "set_base_path` directly" in system

    planner = graph._apply_tool_policy(PLANNER_PROMPT)
    assert "ask_user" not in planner


def test_prompt_keeps_lines_that_also_reference_enabled_tools():
    graph = AgentGraph(spec=GraphSpec(disabled_tools=["web_search"]))
    system = graph._apply_tool_policy(SYSTEM_PROMPT)
    # Rule 9 (file_search) is unrelated and must survive.
    assert "file_search usage" in system


def test_prompt_untouched_when_nothing_is_disabled():
    graph = AgentGraph(spec=GraphSpec())
    assert graph._apply_tool_policy(SYSTEM_PROMPT) == SYSTEM_PROMPT


# === SubAgent inherits the policy ===


def test_subagent_honours_disabled_tools():
    from agentic_rag.agent.sub_agent import SubAgent

    agent = SubAgent(spec=GraphSpec(disabled_tools=["web_search", "retrieve"]))
    names = [t["function"]["name"] for t in agent._tool_defs]
    assert "web_search" not in names
    assert "retrieve" not in names
    assert "file_search" in names


# === Recursion budget scales with the spec ===


def test_recursion_limit_follows_spec_max_steps():
    graph = AgentGraph(spec=GraphSpec(max_steps=60))
    assert graph._recursion_limit(graph.spec.max_steps) >= 3 * 60
