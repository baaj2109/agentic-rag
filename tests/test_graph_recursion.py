"""Step-budget regressions: the agent's loop must be bounded by ``remaining_steps``.

A weak model that keeps calling ``submit_answer`` before its plan is done used
to loop forever. The premature-submit branch of ``_execute_tool`` returned a
state update that never decremented ``remaining_steps``, and the tool-calling
branch of ``_call_agent`` did not either, so LangGraph's ``recursion_limit``
fired ("Recursion limit of 150 reached without hitting a stop condition")
instead of the agent's own step budget ending the run.
"""

from __future__ import annotations

import pytest

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.agent.graph_spec import GraphSpec
from agentic_rag.llm.client import GenerateOutput, ToolCall
from agentic_rag.models.schemas import AgentState

SPEC = GraphSpec()


def _submit_tool_call() -> dict:
    return {
        "id": "call_submit",
        "type": "function",
        "function": {"name": "submit_answer", "arguments": '{"answer": "Jane"}'},
    }


def _incomplete_plan_state(**overrides) -> AgentState:
    """State whose plan still needs a tool result, so every submit is premature.

    Step 0 asks to read a file and ``step_results`` is empty, so the
    ``plan_done`` check in ``_execute_tool`` is False and the premature-submit
    branch is taken.
    """
    defaults = dict(
        question="Who was the 15th first lady?",
        plan=["1. Read the file about the 15th first lady", "2. Submit the answer"],
        plan_index=0,
        step_results=[],
        remaining_steps=40,
        last_action={"answer": "Jane"},
        messages=[{"role": "assistant", "content": "", "tool_calls": [_submit_tool_call()]}],
    )
    defaults.update(overrides)
    return AgentState(**defaults)


@pytest.mark.asyncio
async def test_premature_submit_decrements_remaining_steps():
    """Regression: this branch used to return without touching remaining_steps."""
    graph = AgentGraph()
    state = _incomplete_plan_state()

    update = await graph._execute_tool(state)

    assert update["remaining_steps"] == state.remaining_steps - 1
    assert update["finished"] is False
    assert update["consecutive_premature_submits"] == 1


@pytest.mark.asyncio
async def test_premature_submit_loop_converges():
    """Regression: repeated premature submits must terminate, not loop forever.

    Simulates the exact cycle the live run hit — agent submits, execute_tool
    nudges, agent submits again — and asserts the loop is broken by
    ``SPEC.max_premature_submits`` and that every turn costs a step.
    """
    graph = AgentGraph()
    state = _incomplete_plan_state()
    steps_seen = []
    update: dict = {}

    for _turn in range(SPEC.max_premature_submits * 3):
        # The agent node emits a fresh submit_answer call each round.
        state = AgentState(**{
            **state.model_dump(),
            "messages": list(state.messages) + [
                {"role": "assistant", "content": "", "tool_calls": [_submit_tool_call()]}
            ],
        })
        update = await graph._execute_tool(state)
        steps_seen.append(update["remaining_steps"])
        # Fold the update back into the state the way LangGraph would.
        state = AgentState(**{**state.model_dump(), **update})
        if update.get("awaiting_verification"):
            break

    # The nudge stops after SPEC.max_premature_submits attempts and the answer is
    # handed to reflect instead.
    assert len(steps_seen) == SPEC.max_premature_submits + 1
    assert update["awaiting_verification"] is True
    assert update["consecutive_premature_submits"] == 0
    # No super-step may be free: the budget strictly decreases every turn.
    assert len(set(steps_seen)) == len(steps_seen)
    assert steps_seen[-1] < 40


@pytest.mark.asyncio
async def test_premature_submit_keeps_nudging_before_the_limit():
    graph = AgentGraph()
    state = _incomplete_plan_state(consecutive_premature_submits=SPEC.max_premature_submits - 1)

    update = await graph._execute_tool(state)

    assert update["remaining_steps"] == state.remaining_steps - 1
    assert update["consecutive_premature_submits"] == SPEC.max_premature_submits
    assert not update.get("awaiting_verification")


@pytest.mark.asyncio
async def test_agent_tool_call_turn_decrements_remaining_steps():
    """Regression: a tool-calling agent turn used to cost zero steps."""
    graph = AgentGraph()
    graph.llm = _ScriptedLLM([GenerateOutput(text="", tool_calls=[ToolCall(name="retrieve", arguments={})])])
    state = AgentState(question="test", remaining_steps=40)

    update = await graph._call_agent(state)

    assert update["remaining_steps"] == 39


def test_recursion_limit_scales_with_max_steps():
    """The graph budget must never be the binding constraint on the step budget."""
    assert AgentGraph._recursion_limit(30) >= 150
    assert AgentGraph._recursion_limit(40) > AgentGraph._recursion_limit(30)
    # 3 super-steps per agent turn, plus headroom.
    assert AgentGraph._recursion_limit(40) >= 3 * 40


class _ScriptedLLM:
    """Minimal stand-in for ``LLMClient`` that replays a fixed script."""

    def __init__(self, outputs: list[GenerateOutput]) -> None:
        self._outputs = list(outputs)
        self.calls = 0

    async def generate(self, *args, **kwargs) -> GenerateOutput:
        self.calls += 1
        if self._outputs:
            return self._outputs.pop(0)
        return GenerateOutput(text="")


# === End-to-end through the compiled graph ===


def _submit_answer_output() -> GenerateOutput:
    return GenerateOutput(
        text="",
        tool_calls=[ToolCall(name="submit_answer", arguments='{"answer": "Jane"}')],
    )


def _hermetic_graph(tmp_path, outputs) -> AgentGraph:
    """Graph wired for offline runs: no rewrite, no rewrite LLM call, empty search root."""
    graph = AgentGraph(spec=GraphSpec(rewrite_enabled=False, max_steps=12))
    graph.llm = _ScriptedLLM(outputs)
    return graph


@pytest.mark.asyncio
async def test_query_terminates_with_a_plain_answer(tmp_path):
    graph = _hermetic_graph(tmp_path, [
        GenerateOutput(text="1. Read the file about the 15th first lady\n2. Submit the answer"),
        GenerateOutput(text="Jane"),
    ])

    result = await graph.query(
        "Who was the 15th first lady of the United States?",
        file_search_path=str(tmp_path),
    )

    assert result.finished is True
    assert "Jane" in result.answer


@pytest.mark.asyncio
async def test_query_terminates_when_the_model_always_submits_early(tmp_path):
    """Regression for the live "Recursion limit of 150 reached" failure.

    A model that submits before its plan is done used to cycle agent →
    execute_tool → agent without ever spending a step, so the run died on
    LangGraph's recursion limit instead of returning an answer.
    """
    graph = _hermetic_graph(
        tmp_path,
        [
            GenerateOutput(text="1. Read the file about the 15th first lady\n2. Submit the answer"),
            _submit_answer_output(),
            _submit_answer_output(),
            _submit_answer_output(),
        ],
    )

    result = await graph.query(
        "Who was the 15th first lady of the United States?",
        file_search_path=str(tmp_path),
    )

    assert result.finished is True
    assert "Jane" in result.answer
    # The step budget, not the graph budget, is what stopped the run.
    assert result.remaining_steps >= 0


@pytest.mark.asyncio
async def test_step_budget_alone_stops_the_loop(tmp_path):
    """The nudge limit is a convenience; the step budget is the real backstop.

    With the premature-submit limit effectively removed, a run that never
    spends a step used to die with ``GraphRecursionError: Recursion limit of
    150 reached without hitting a stop condition``. Every turn must cost one
    step so ``remaining_steps`` alone can end the run.
    """
    graph = _hermetic_graph(
        tmp_path,
        [
            GenerateOutput(text="1. Read the file about the 15th first lady\n2. Submit the answer"),
            *[_submit_answer_output() for _ in range(60)],
        ],
    )
    graph.spec = graph.spec.merged(max_premature_submits=10**6)

    result = await graph.query(
        "Who was the 15th first lady of the United States?",
        file_search_path=str(tmp_path),
    )

    # Exhausted the step budget instead of the graph budget.
    assert result.remaining_steps <= 0
