from __future__ import annotations

import json
import re

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agentic_rag.agent.tools import ToolRegistry
from agentic_rag.config import settings
from agentic_rag.dspy_module import DSPyAgentCaller, DSPyReflector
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
   - Found a README, docs, or config file with `list_files`? Use `read_file` to inspect it directly.

2. **Execute and Observe**: Use tools sequentially. Observe tool output to decide the next action.

3. **Synthesize**: When you have sufficient information, call `final_answer`.

## Tools Overview

| Tool | When to Use |
|------|-------------|
| `list_files` | List files in a directory to understand structure (Use this first!) |
| `read_file` | Read full contents of a specific file (use after list_files) |
| `file_search` | Exact keyword or pattern search within files |
| `retrieve` | Conceptual or semantic search (use for natural language questions) |
| `calculator` | Mathematical expressions |
| `web_search` | Current or external information not in local files |

## Guidelines

- **Reason First**: Explain your thought process before every tool call.
- **Tool Selection**: Choose the most precise tool for the task.
- **Be Thorough**: When file_search results say "Results were truncated" or "CONTINUE searching the remaining files", you MUST call file_search again with `glob='<filename>'` to search the next file. Repeat until you have searched all files or have enough info to answer. Do NOT stop after a truncated result.
- **Efficiency**: Use the file summary (file + match count) to decide which files are most important to search next. Ask yourself: "do I have enough info to answer, or should I search more files?"
- **Cite sources**: When you read a file, mention its path as a source.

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
    """LangGraph-based ReAct loop for the research agent.

    Nodes
    -----
    * **agent** — calls the LLM to decide the next action (tool call or final answer).
    * **execute_tool** — runs the selected tool and appends the result to the message list.
    * **reflect** — after ``submit_answer``, verifies answer quality and either
      accepts it or sends feedback back to the agent for refinement.
    """

    def __init__(self):
        self.store = VectorStore()
        self.llm = LLMClient()
        self.tools = ToolRegistry(vector_store=self.store)
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Construct the LangGraph state machine with agent → tool → reflect edges.

        Returns:
            StateGraph: Compiled LangGraph with checkpointer.
        """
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
        """Build the state checkpointer per settings.

        Returns:
            MemorySaver | PostgresSaver: The configured checkpointer.
        """
        if settings.checkpoint_type == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver #type: ignore
            checkpointer = PostgresSaver.from_conn_string(settings.postgres_uri)
            return checkpointer
        return MemorySaver()

    async def _call_agent(self, state: AgentState) -> dict:
        """Invoke the LLM (or DSPy agent) with the current message list and tools.

        On the first call (empty messages) builds a system prompt enriched with
        knowledge-base status and web-search availability.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated ``messages`` list with the new assistant message.
        """
        messages = list(state.messages)

        if not messages:
            doc_count = self.store.count()
            if doc_count > 0:
                kb = f"The knowledge base contains {doc_count} document chunks. Use `retrieve` to search them."
                search_instruction = ""
            elif state.allow_web_search:
                kb = "The knowledge base is empty. Use `web_search` if you need external information."
                search_instruction = ""
            else:
                kb = "The knowledge base is empty. Use `file_search` to search local files."
                search_instruction = (
                    "IMPORTANT: Web search is disabled. You must use `file_search` and `list_files` to find information locally.\n"
                    "If the PDF/text content isn't indexed in the knowledge base, search source code files with `file_search`."
                )

            system_content = SYSTEM_PROMPT
            if not state.allow_web_search:
                system_content = system_content.replace("| `web_search` | Current or external information not in local files |", "")
                lines = system_content.split("\n")
                lines = [l for l in lines if "Use `web_search`" not in l and "Are local tools insufficient?" not in l]
                system_content = "\n".join(lines)
                system_content = system_content.replace(
                    "Use `file_search` to discover what APIs and routes are available.",
                    "Use `file_search` and `list_files` to discover available files and APIs."
                )

            full_content = f"{system_content}\n\n{kb}"
            if search_instruction:
                full_content += f"\n\n{search_instruction}"

            messages = [
                {"role": "system", "content": full_content},
                {"role": "user", "content": state.question},
            ]

        tools = self.tools.get_definitions()
        if not state.allow_web_search:
            tools = [t for t in tools if t["function"]["name"] != "web_search"]

        if settings.dspy_enabled:
            caller = DSPyAgentCaller()
            result = await caller.call(messages, tools)
        else:
            result = await self.llm.generate(messages, tools=tools)

        return {"messages": messages + [result]}

    def _route(self, state: AgentState) -> str:
        """After the agent node: route to ``execute_tool`` or ``END``.

        Goes to ``execute_tool`` when the last message contains ``tool_calls``,
        otherwise terminates.

        Args:
            state: Current agent state.

        Returns:
            str: ``"execute_tool"`` or ``END``.
        """
        if state.finished:
            return END
        if state.max_steps <= 0:
            return END
        last = state.messages[-1] if state.messages else {}
        if last.get("tool_calls"):
            return "execute_tool"
        return END

    def _route_after_reflect(self, state: AgentState) -> str:
        """After the reflect node: route back to ``agent`` for refinement or ``END``.

        Args:
            state: Current agent state.

        Returns:
            str: ``"agent"`` or ``END``.
        """
        if state.finished:
            return END
        if state.max_steps <= 0:
            return END
        return "agent"

    async def _reflect(self, state: AgentState) -> dict:
        """Entry point for the reflect node — only acts when ``submit_answer`` was just called.

        Args:
            state: Current agent state (must have ``finished=True`` and an ``answer``).

        Returns:
            dict: Updated state with acceptance or rejection of the answer.
        """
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
        """Check answer quality via DSPyReflector or REFLECT_PROMPT.

        Returns ``finished=True`` when the answer is deemed sufficient.
        Otherwise injects feedback into the message list and sends the agent
        back for another iteration.

        Args:
            state: Current agent state.
            candidate_answer: The answer to verify.
            question: The original user question.

        Returns:
            dict: Updated state with answer acceptance or rejection + feedback.
        """
        chunks_text = "\n\n".join(
            f"[{i+1}] {c.content[:600]}"
            for i, c in enumerate(state.retrieved_chunks[-8:])
        )

        if settings.dspy_enabled:
            reflector = DSPyReflector()
            is_sufficient, feedback = await reflector.call(
                question, candidate_answer, chunks_text,
            )
            if is_sufficient:
                return {"answer": candidate_answer, "finished": True}
            content = f"INSUFFICIENT: {feedback}"
        else:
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
            "answer": candidate_answer,
            "finished": False,
            "max_steps": state.max_steps - 1,
        }

    @staticmethod
    def _last_tool_was(state: AgentState, name: str) -> bool:
        """Check whether the last message contains a ``tool_call`` with the given name.

        Args:
            state: Agent state to inspect.
            name: Tool name to match.

        Returns:
            bool: True if the last message has a matching tool call.
        """
        for tc in (state.messages[-1].get("tool_calls", []) if state.messages else []):
            if tc["function"]["name"] == name:
                return True
        return False

    async def _execute_tool(self, state: AgentState) -> dict:
        """Run the first tool call in the last message and return the result.

        Special-cases:
        * ``submit_answer`` — marks the state as finished.
        * ``web_search`` when disallowed — returns a polite refusal instead.

        Args:
            state: Current agent state (last message must contain tool_calls).

        Returns:
            dict: Updated state with tool result appended.
        """
        last = state.messages[-1]
        tool_calls = last.get("tool_calls", [])
        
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

        if name == "web_search" and not state.allow_web_search:
            return {
                "messages": list(state.messages) + [{
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": "Web search is disabled. Use `retrieve` or `file_search` to find local information.",
                    "name": "web_search",
                }],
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
        """Parse the formatted retrieve output back into Chunk objects.

        Args:
            output: Raw tool output string from a retrieve call.

        Returns:
            list[Chunk]: Extracted chunks.
        """
        from agentic_rag.models.schemas import Chunk
        chunks = []
        for block in output.split("\n\n---\n\n"):
            block = block.strip()
            if block and not block.startswith("No "):
                chunks.append(Chunk(content=block[:500], metadata={}))
        return chunks

    async def query(self, question: str, thread_id: str = "default", allow_web_search: bool = True) -> AgentState:
        """Run a full agentic RAG query from question to answer.

        Builds the initial agent state, invokes the compiled LangGraph, then
        applies post-processing: fallback answer extraction, text cleanup, and
        optional post-hoc self-refinement for answers that were not submitted
        via the ``submit_answer`` tool.

        Args:
            question: The user's question.
            thread_id: Conversation thread identifier for checkpointing.
            allow_web_search: Whether the agent may use the ``web_search`` tool.

        Returns:
            AgentState: Final state including the answer and trace data.
        """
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
        """Strip ``submit_answer({"answer": "..."})`` wrappers if present.

        Args:
            raw: Raw answer text, possibly containing a function-call wrapper.

        Returns:
            str: Cleaned answer text.
        """
        text = raw.strip()
        m = re.search(r'submit_answer\s*\(\s*\{.*?"answer"\s*:\s*"(.*?)"\s*.*?\)', text, re.DOTALL)
        if m:
            return m.group(1)
        return text
