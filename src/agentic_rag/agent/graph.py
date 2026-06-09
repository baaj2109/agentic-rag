from __future__ import annotations

import json
import re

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

## CRITICAL: Use the `submit_answer` tool

You MUST call the `submit_answer` tool to submit your answer. Simply explaining what you found in text does NOT count as an answer. Always end your response by calling `submit_answer` with your complete, well-structured answer."""

REFLECT_PROMPT = """Evaluate whether the agent's response adequately answers the user's question.

Focus on: does the response directly address the question with specific, relevant information?
Do NOT penalize for missing "evidence" — the agent may have used tools (file_search, web_search) whose results are not shown here.

Question: {question}

Agent's response: {answer}

Available knowledge-base chunks (may be empty if agent used other tools):
{chunks}

Reply with exactly one line beginning with SUFFICIENT or INSUFFICIENT:
- SUFFICIENT — the response is a proper answer that addresses the question
- INSUFFICIENT: <the specific information that is still missing or what makes the response inadequate>"""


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
        workflow.add_node("reflect", self._reflect)

        workflow.set_entry_point("agent")
        workflow.add_conditional_edges("agent", self._route, {"execute_tool": "execute_tool", END: END})
        workflow.add_edge("execute_tool", "reflect")
        workflow.add_conditional_edges("reflect", self._route_after_reflect, {"agent": "agent", END: END})

        checkpointer = self._build_checkpointer()
        return workflow.compile(checkpointer=checkpointer)

    def _build_checkpointer(self):
        if settings.checkpoint_type == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver #type: ignore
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
        if state.finished:
            return END
        if state.max_steps <= 0:
            return END
        last = state.messages[-1] if state.messages else {}
        if last.get("tool_calls"):
            return "execute_tool"
        return END

    def _route_after_reflect(self, state: AgentState) -> str:
        if state.finished:
            return END
        if state.max_steps <= 0:
            return END
        return "agent"

    async def _reflect(self, state: AgentState) -> dict:
        if not (state.finished and state.answer):
            return {}
        if not self._last_tool_was(state, "submit_answer"):
            return {}
        return await self._verify_and_route(
            state, state.answer, state.question,
        )

    async def _verify_and_route(
        self, state: AgentState, candidate_answer: str, question: str,
    ) -> dict:
        chunks_text = "\n\n".join(
            f"[{i+1}] {c.content[:600]}"
            for i, c in enumerate(state.retrieved_chunks[-8:])
        )

        prompt = REFLECT_PROMPT.format(
            question=question,
            answer=candidate_answer,
            chunks=chunks_text or "(none retrieved)",
        )

        result = await self.llm.generate(
            [{"role": "system", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
        )
        content = result.get("content", "")

        if "SUFFICIENT" in content.upper()[:60]:
            return {"answer": candidate_answer, "finished": True}

        feedback = content
        for prefix in ["INSUFFICIENT:", "INSUFFICIENT"]:
            idx = feedback.upper().find(prefix.upper())
            if idx >= 0:
                feedback = feedback[idx + len(prefix):].strip()
                break
        if not feedback or len(feedback) < 10:
            feedback = f"the answer did not fully address: {question}"

        new_messages = list(state.messages)
        new_messages.append({
            "role": "system",
            "content": (
                f"[Self-Reflection Review]\n"
                f"The answer was rejected because: {feedback}\n\n"
                f"Please search for more specific information to improve the answer, "
                f"then call submit_answer again with a corrected version."
            ),
        })

        return {
            "messages": new_messages,
            "answer": "",
            "finished": False,
            "max_steps": state.max_steps - 1,
        }

    @staticmethod
    def _last_tool_was(state: AgentState, name: str) -> bool:
        for tc in (state.messages[-1].get("tool_calls", []) if state.messages else []):
            if tc["function"]["name"] == name:
                return True
        return False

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

        if name == "submit_answer":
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
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 50,
        }
        final = await self._graph.ainvoke(initial, config)

        state = AgentState(**final)

        # Fallback: grab last assistant text if no answer was produced via submit_answer
        if not state.answer and state.messages:
            for msg in reversed(state.messages):
                if msg.get("role") == "assistant" and msg.get("content"):
                    state.answer = msg["content"]
                    break

        # Clean up text that looks like a raw function call
        state.answer = self._extract_answer_text(state.answer)

        # Post-hoc self-refinement: the graph-level reflection only fires when
        # submit_answer is called as a tool. If the agent texted the answer instead
        # (common with smaller LLMs), we verify it here.
        if state.answer and not state.finished:
            result = await self._verify_and_route(state, state.answer, question)
            if result.get("finished"):
                state.answer = result.get("answer", state.answer)
                state.finished = True

        return state

    @staticmethod
    def _extract_answer_text(raw: str) -> str:
        text = raw.strip()
        # Match: submit_answer({"answer": "..."}) or submit_answer({"answer":"..."})
        m = re.search(r'submit_answer\s*\(\s*\{.*?"answer"\s*:\s*"(.*?)"\s*.*?\)', text, re.DOTALL)
        if m:
            return m.group(1)
        return text
