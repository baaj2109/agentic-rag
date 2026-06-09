from __future__ import annotations

import json

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agentic_rag.agent.tools import ToolRegistry
from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.models.schemas import AgentState
from agentic_rag.storage.vector_store import VectorStore

SYSTEM_PROMPT = """You are an intelligent research agent with access to a knowledge base, file search, and tools.

## Tools Overview

| Tool | When to Use |
|------|-------------|
| `retrieve` | Natural language / conceptual search — finds related content even with different wording |
| `file_search` | Exact keyword or pattern search — best for article numbers, function names, specific terms |
| `web_search` | Current or external information not in local files |
| `calculator` | Math expressions |

## How to Think

1. **Start with `retrieve`** for conceptual understanding
2. **Try `file_search`** if you need exact terms, article numbers, or specific phrases
3. If one keyword gives no results, try **synonyms** or **broader/narrower terms**
4. **Search the web** or **calculate** if local files are insufficient
5. **Synthesize** everything into a clear, well-structured answer
6. Call **final_answer** when you're done

## Guidelines

- Show your reasoning in text before each tool call
- Try different keywords if the first search returns nothing useful
- Cite sources when possible
- Be thorough — search multiple perspectives if needed"""


class AgentGraph:
    def __init__(self):
        self.store = VectorStore()
        self.llm = LLMClient()
        self.tools = ToolRegistry(vector_store=self.store)
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)

        workflow.add_node("agent", self._call_agent)
        workflow.add_node("execute_tool", self._execute_tool)

        workflow.set_entry_point("agent")
        workflow.add_conditional_edges("agent", self._route, {"execute_tool": "execute_tool", END: END})
        workflow.add_edge("execute_tool", "agent")

        checkpointer = self._build_checkpointer()
        return workflow.compile(checkpointer=checkpointer)

    def _build_checkpointer(self):
        if settings.checkpoint_type == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver
            checkpointer = PostgresSaver.from_conn_string(settings.postgres_uri)
            return checkpointer
        return MemorySaver()

    async def _call_agent(self, state: AgentState) -> dict:
        messages = list(state.messages)

        if not messages:
            doc_count = self.store.count()
            kb = (
                f"The knowledge base contains {doc_count} document chunks. Use `retrieve` to search them."
                if doc_count > 0
                else "The knowledge base is empty. Use `web_search` if you need external information."
            )
            messages = [
                {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{kb}"},
                {"role": "user", "content": state.question},
            ]

        result = await self.llm.generate(messages, tools=self.tools.get_definitions())
        return {"messages": messages + [result]}

    def _route(self, state: AgentState) -> str:
        if state.finished or state.answer:
            return END

        if state.max_steps <= 0:
            return END

        last = state.messages[-1] if state.messages else {}
        if last.get("tool_calls"):
            return "execute_tool"

        return END

    async def _execute_tool(self, state: AgentState) -> dict:
        last = state.messages[-1]
        tool_calls = last.get("tool_calls", [])
        
        # 只處理第一個工具呼叫，強制 Agent 回歸 LLM 推理以處理後續呼叫
        tc = tool_calls[0]
        fn = tc["function"]
        name = fn["name"]
        try:
            arguments = json.loads(fn["arguments"])
        except json.JSONDecodeError:
            arguments = {}

        if name == "final_answer":
            return {
                "answer": arguments.get("answer", ""),
                "finished": True,
            }

        output = await self.tools.execute(name, arguments)
        
        new_messages = list(state.messages)
        new_messages.append({
            "role": "tool",
            "tool_call_id": tc["id"],
            "content": output,
            "name": name,
        })
        
        updated_chunks = list(state.retrieved_chunks)
        if name == "retrieve":
            for chunk in self._chunks_from_output(output):
                if chunk not in updated_chunks:
                    updated_chunks.append(chunk)

        return {
            "messages": new_messages,
            "retrieved_chunks": updated_chunks,
            "max_steps": state.max_steps - 1,
        }

    def _chunks_from_output(self, output: str) -> list:
        from agentic_rag.models.schemas import Chunk
        chunks = []
        for block in output.split("\n\n---\n\n"):
            block = block.strip()
            if block and not block.startswith("No "):
                chunks.append(Chunk(content=block[:500], metadata={}))
        return chunks

    async def query(self, question: str, thread_id: str = "default") -> AgentState:
        initial = AgentState(question=question)
        config = {"configurable": {"thread_id": thread_id}}
        final = await self._graph.ainvoke(initial, config)

        if not final.get("answer") and final.get("messages"):
            for msg in reversed(final.get("messages")):
                if msg.get("role") == "assistant" and msg.get("content"):
                    final["answer"] = msg["content"]
                    break

        return AgentState(**final)
