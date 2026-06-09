from __future__ import annotations

import json

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agentic_rag.agent.tools import ToolRegistry
from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.models.schemas import AgentState
from agentic_rag.storage.vector_store import VectorStore

SYSTEM_PROMPT = """You are an intelligent MRKL-style research agent. You have access to a knowledge base, file search, calculation, and directory listing tools.

## MRKL Reasoning Framework

1. **Explore & Analyze**: 
   - Before searching, always use `list_files` to understand the directory structure if you don't know where the target files are.
   - Is it a math problem? Use `calculator`.
   - Is it looking for specific file contents, code, or exact terms? Use `file_search`.
   - Is it a conceptual or natural language question? Use `retrieve`.
   - Are local tools insufficient? Use `web_search`.

2. **Execute and Observe**: Use tools sequentially. Observe tool output to decide the next action.

3. **Synthesize**: When you have sufficient information, call `final_answer`.

## Tools Overview

| Tool | When to Use |
|------|-------------|
| `list_files` | List files in a directory to understand structure (Use this first to find paths!) |
| `file_search` | Exact keyword or pattern search within files |
| `retrieve` | Conceptual or semantic search (use for natural language questions) |
| `calculator` | Mathematical expressions |
| `web_search` | Current or external information not in local files |

## Guidelines

- **Reason First**: Explain your thought process before every tool call.
- **Tool Selection**: Choose the most precise tool for the task.
- **Be Thorough**: When file_search results say "Results were truncated" or "CONTINUE searching the remaining files", you MUST call file_search again with `glob='<filename>'` to search the next file. Repeat until you have searched all files or have enough info to answer. Do NOT stop after a truncated result.
- **Efficiency**: Use the file summary (file + match count) to decide which files are most important to search next. Ask yourself: "do I have enough info to answer, or should I search more files?"
- **Citations**: Cite sources when possible.
"""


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

        tools = self.tools.get_definitions()
        if not state.allow_web_search:
            tools = [t for t in tools if t["function"]["name"] != "web_search"]
        
        result = await self.llm.generate(messages, tools=tools)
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

    async def query(self, question: str, thread_id: str = "default", allow_web_search: bool = True) -> AgentState:
        initial = AgentState(question=question, allow_web_search=allow_web_search)
        config = {"configurable": {"thread_id": thread_id}}
        final = await self._graph.ainvoke(initial, config)

        if not final.get("answer") and final.get("messages"):
            for msg in reversed(final.get("messages")):
                if msg.get("role") == "assistant" and msg.get("content"):
                    final["answer"] = msg["content"]
                    break

        return AgentState(**final)
