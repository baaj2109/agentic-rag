"""Render the agentic_rag LangGraph flow as a Mermaid diagram.

This reconstructs the EXACT node/edge topology from
``agentic_rag.agent.graph.AgentGraph._build_graph`` using lightweight
placeholders, so it runs without any API keys, a vector store, or LLM client.

Outputs:
  - tmp/agent_flow.mmd        Mermaid source (text)
  - tmp/agent_flow.md         Markdown wrapper (renders on GitHub)
  - tmp/agent_flow.png        PNG (only if graphviz/pygraphviz is available)
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from langgraph.graph import END, StateGraph

from agentic_rag.models.schemas import AgentState

OUT = Path("tmp")
OUT.mkdir(exist_ok=True)


async def _noop(state: AgentState) -> dict:
    return {}


def _route(state: AgentState) -> str:
    return "execute_tool" if state.messages and state.messages[-1].get("tool_calls") else END


def _route_after_reflect(state: AgentState) -> str:
    if state.finished or state.remaining_steps <= 0:
        return END
    if state.reflect_failures >= 3:
        return END
    if state.plan and state.reflect_failures >= 2:
        return "planner"
    return "agent"


def build_graph() -> StateGraph:
    """Mirror AgentGraph._build_graph topology exactly."""
    workflow = StateGraph(AgentState)

    workflow.add_node("discover", _noop)
    workflow.add_node("planner", _noop)
    workflow.add_node("agent", _noop)
    workflow.add_node("execute_tool", _noop)
    workflow.add_node("reflect", _noop)

    workflow.set_entry_point("discover")
    workflow.add_edge("discover", "planner")
    workflow.add_edge("planner", "agent")

    workflow.add_conditional_edges("agent", _route, {
        "execute_tool": "execute_tool",
        END: END,
    })
    workflow.add_edge("execute_tool", "reflect")
    workflow.add_conditional_edges("reflect", _route_after_reflect, {
        "agent": "agent",
        "planner": "planner",
        END: END,
    })

    return workflow.compile()


def main() -> None:
    graph = build_graph()
    mermaid = graph.get_graph().draw_mermaid()

    (OUT / "agent_flow.mmd").write_text(mermaid)
    (OUT / "agent_flow.md").write_text(
        "# Agentic RAG — LangGraph Flow\n\n```mermaid\n" + mermaid + "\n```\n"
    )
    print("Wrote tmp/agent_flow.mmd and tmp/agent_flow.md")
    print("\n" + mermaid)

    # Optional PNG if a rendering backend is installed
    try:
        png = graph.get_graph().draw_mermaid_png()
        (OUT / "agent_flow.png").write_bytes(png)
        print("\nWrote tmp/agent_flow.png")
    except Exception as e:  # graphviz / pygraphviz missing
        print(f"\nPNG skipped (no graphviz/pygraphviz backend): {e}")


if __name__ == "__main__":
    main()
