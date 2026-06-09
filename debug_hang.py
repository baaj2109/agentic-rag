import asyncio
import sys
from agentic_rag.agent.graph import AgentGraph

async def trace_query():
    print("DEBUG: Initializing AgentGraph...", file=sys.stderr)
    try:
        graph = AgentGraph()
        print("DEBUG: AgentGraph initialized.", file=sys.stderr)
    except Exception as e:
        print(f"DEBUG: Error initializing AgentGraph: {e}", file=sys.stderr)
        return

    print("DEBUG: Calling graph.query...", file=sys.stderr)
    try:
        result = await graph.query("hi", thread_id="debug")
        print("DEBUG: graph.query completed.", file=sys.stderr)
        print(f"Result: {result.answer}")
    except Exception as e:
        print(f"DEBUG: Error in graph.query: {e}", file=sys.stderr)

if __name__ == "__main__":
    asyncio.run(trace_query())
