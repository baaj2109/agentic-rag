from __future__ import annotations

import json
import re
import uuid

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agentic_rag.agent.prompts import PROMPT_COMPACTION
from agentic_rag.agent.rewrite import rewrite_question
from agentic_rag.agent.tools import ToolRegistry
from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.models.schemas import AgentState
from agentic_rag.storage.vector_store import VectorStore
from agentic_rag.tracing import get_tracer

_TOOL_CALL_RE = re.compile(
    r'<\|tool_call\|>\s*call\s*:\s*(\w+)\s*\{([^}]*)\}\s*<\|tool_call\|>',
)
_TOOL_CALL_ARG_RE = re.compile(r'(\w+)\s*:\s*<\|"\|\>\s*([^<]+?)\s*<\|"\|\>')

SYSTEM_PROMPT = """You are an intelligent MRKL-style research agent. You have access to a knowledge base, file search, calculation, and directory listing tools.

## Language

Always respond in Traditional Chinese (繁體中文). If the user writes in English, respond in English.

## CRITICAL RULES

1. **You MUST call a tool in EVERY response** — never just describe what you will do. Every response MUST include at least one tool call (except when calling `submit_answer`). Do NOT say "I will use list_files" — actually call `list_files`.

2. **NO general knowledge answers** — This project is a specific codebase at /Users/kehwaweng/Documents/ragflow. Do NOT answer based on your training data. You MUST explore the actual files using tools before answering. If you haven't called any tools, your answer is wrong.

3. **ALWAYS end with `submit_answer`** — Never submit an answer by just writing text. Always call the `submit_answer` tool.

## Step-by-Step Directory Exploration

Always start with `list_files()` to see the root structure. Then call `list_files(directory="subdir_name")` on every relevant subdirectory to discover its contents **before** diving into any individual file. For example: `list_files(directory="api")` → `list_files(directory="api/apps")` → `list_files(directory="api/apps/restful_apis")`. Only after listing all files should you start reading them one by one with `read_file`. Do NOT use `file_search` as a substitute for directory exploration.

## Search Techniques

- Use `file_search` with **regex patterns** to find exact code structures (e.g., `manager\\.route`, `@app\\.route`, `def \\w+`)
- Use the `glob` parameter to narrow searches to specific file types: `glob="*.py"`, `glob="*.md"`
- When `file_search` returns too many files, add a more specific `glob` pattern to narrow down
- When reading files, always return absolute paths when citing sources

## Exhaustive Exploration for Comprehensive Questions

When the user asks for ALL items, a complete list, or an exhaustive summary (e.g., "列出所有", "有哪些", "all", "every", "全部", "每個"), you MUST explore every relevant source before answering:
1. Use `list_files` to discover ALL files in the relevant directories
2. Read EACH file to extract the items — do NOT stop after finding the first result
3. Only call `submit_answer` after you have covered ALL available sources
4. If you are unsure whether you found everything, search more

## MRKL Reasoning Framework

1. **Explore & Analyze**: 
   - Start with `list_files()` to see the root structure.
   - Then drill into subdirectories: `list_files(directory="api")`, `list_files(directory="api/apps")`, etc.
   - Is it a math problem? Use `calculator`.
   - Is it looking for specific file contents, code, or exact terms? Use `file_search`.
   - Is it a conceptual or natural language question? Use `retrieve`.
   - Are local tools insufficient? Use `web_search`.
   - Found a README, docs, or config file with `list_files`? Use `read_file` to inspect it directly.

2. **Execute and Observe**: Use tools sequentially. Observe tool output to decide the next action.

3. **Synthesize**: When you have sufficient information, call `submit_answer`.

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

- **Tool Selection**: Choose the most precise tool for the task.
- **Be Thorough**: When file_search results say "Results were truncated" or "CONTINUE searching the remaining files", you MUST call file_search again with `glob='<filename>'` to search the next file. Repeat until you have searched all files or have enough info to answer. Do NOT stop after a truncated result.
- **Efficiency**: Use the file summary (file + match count) to decide which files are most important to search next. Ask yourself: "do I have enough info to answer, or should I search more files?"
- **Cite sources**: When you read a file, mention its path as a source.
"""

REFLECT_PROMPT = """Evaluate whether the agent's response adequately answers the user's question.

Focus on: does the response directly address the question with specific, relevant information?
Do NOT penalize for missing "evidence" — the agent may have used tools (file_search, web_search) whose results are not shown here.

For questions asking for ALL items (APIs, routes, endpoints, functions, etc.), check that the answer
is COMPREHENSIVE. If the question uses words like "有哪些", "all", "全部", "list all", "every" and the
answer only lists a subset, reply INSUFFICIENT with what is missing.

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

    _checkpointer = None

    def __init__(self):
        # 初始化向量儲存、LLM 客戶端和工具註冊表
        self.store = VectorStore()
        self.llm = LLMClient()
        self.tools = ToolRegistry(vector_store=self.store)
        self._graph = self._build_graph()
        self._tracer = get_tracer()
        self._current_trace = None  # Langfuse trace for the current query

    def _debug_log(self, node: str, input_data, output_data):
        """Log node execution details if debug mode is enabled.

        Args:
            node: Name of the graph node.
            input_data: Data passed into the node.
            output_data: Data returned from the node.
        """
        if not settings.debug:
            return
        print(f"\n─── [{node}] ───")
        if isinstance(input_data, dict):
            for k, v in input_data.items():
                s = str(v)
                print(f"  in.{k} = {s[:200]}{'…' if len(s) > 200 else ''}")
        if isinstance(output_data, dict):
            for k, v in output_data.items():
                s = str(v)
                print(f"  out.{k} = {s[:200]}{'…' if len(s) > 200 else ''}")

    def _build_graph(self) -> StateGraph:
        """Construct the LangGraph state machine with agent → tool → reflect edges.

        Returns:
            StateGraph: Compiled LangGraph with checkpointer.
        """
        workflow = StateGraph(AgentState)

        # 註冊三個核心節點
        workflow.add_node("agent", self._call_agent)
        workflow.add_node("execute_tool", self._execute_tool)
        workflow.add_node("reflect", self._reflect)

        # agent → 有 tool call 就執行工具，否則結束
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges("agent", self._route, {
            "execute_tool": "execute_tool",
            END: END,
        })
        # 工具執行完後進反思節點
        workflow.add_edge("execute_tool", "reflect")
        # 反思後：通過就結束，不通過就回 agent 重試
        workflow.add_conditional_edges("reflect", self._route_after_reflect, {"agent": "agent", END: END})

        checkpointer = self._build_checkpointer()
        return workflow.compile(checkpointer=checkpointer)

    def _build_checkpointer(self):
        if AgentGraph._checkpointer is not None:
            return AgentGraph._checkpointer
        if settings.checkpoint_type == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver #type: ignore
            AgentGraph._checkpointer = PostgresSaver.from_conn_string(settings.postgres_uri)
        else:
            AgentGraph._checkpointer = MemorySaver()
        return AgentGraph._checkpointer

    def _format_history(self, messages: list[dict]) -> str:
        """Format a list of chat messages into a readable string for compaction.

        Args:
            messages: List of message dictionaries.

        Returns:
            str: Formatted history string.
        """
        parts = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    parts.append(f"[{role}] tool_call: {tc['function']['name']}({tc['function']['arguments']})")
            elif role == "tool":
                parts.append(f"[{role}] result: {str(content)[:300]}")
            elif content:
                parts.append(f"[{role}] {str(content)[:500]}")
        return "\n".join(parts)

    async def _compact_messages(self, messages: list[dict]) -> list[dict]:
        """Summarize old messages to keep the context window manageable.

        Args:
            messages: Full list of messages.

        Returns:
            list[dict]: Compacted list of messages with a summary.
        """
        COMPACT_THRESHOLD = 15
        KEEP_LATEST = 4
        if len(messages) <= COMPACT_THRESHOLD:
            return messages

        system = messages[0] if messages and messages[0].get("role") == "system" else None
        # 保留最新的Ｎ筆資料
        latest = messages[-KEEP_LATEST:] if KEEP_LATEST else []
        # 總結前Ｎ筆資料
        to_compact = messages[1:-KEEP_LATEST] if system else messages[:-KEEP_LATEST]

        history = self._format_history(to_compact)
        prompt = f"{PROMPT_COMPACTION}\n\n<previous-summary>\n(no previous summary)\n</previous-summary>\n\n## Conversation History\n{history}\n\n## Output\nSummary:"
        result = await self.llm.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1024,
        )
        summary = (result.get("content") or "").strip()
        if not summary:
            return messages

        compacted = []
        if system:
            compacted.append(system)
        compacted.append({"role": "system", "content": f"[Previous conversation summary]\n{summary}"})
        compacted.extend(latest)

        if settings.debug:
            print("\n─── [compaction] ───")
            print(f"  before: {len(messages)} messages")
            print(f"  after:  {len(compacted)} messages")
            print(f"  summary: {summary[:200]}…")

        return compacted

    async def _call_agent(self, state: AgentState) -> dict:
        """Agent node: decides the next action based on current state.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated state with the assistant's response.
        """
        self._debug_log("agent_node", {
            "question": state.question,
            "rewritten_question": state.rewritten_question or "(not used)",
            "max_steps": state.max_steps,
            "finished": state.finished,
            "answer": state.answer,
            "msg_count": len(state.messages),
            "last_msg_role": state.messages[-1].get("role") if state.messages else None,
        }, {})
        if state.max_steps <= 0:
            return {"messages": list(state.messages) + [{
                "role": "assistant",
                "content": "I have exhausted my available steps without finding a sufficient answer. Please rephrase your question or try a different approach.",
            }]}

        messages = list(state.messages)

        if not messages:
            # --- 首次呼叫：組裝 system prompt ---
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
            if settings.llm_provider not in ("openai", "anthropic"):
                system_content += (
                    "\n\n## Tool Call Format (No native function calling)\n"
                    "Your model does not support OpenAI-style `tool_calls`. "
                    "Use this format to call tools:\n"
                    "<|tool_call|>call:tool_name{arg1: <|\"|\"value1<|\"|\">}<|tool_call|>\n"
                    "For example: <|tool_call|>call:list_files{directory: <|\"|\">.<|\"|\">}<|tool_call|>\n"
                )
            # 如果 web search 被禁用，從 system prompt 中移除相關內容
            if not state.allow_web_search:
                system_content = system_content.replace("| `web_search` | Current or external information not in local files |", "")
                lines = system_content.split("\n")
                lines = [line for line in lines if "Use `web_search`" not in line and "Are local tools insufficient?" not in line]
                system_content = "\n".join(lines)
                system_content = system_content.replace(
                    "Use `file_search` to discover what APIs and routes are available.",
                    "Use `file_search` and `list_files` to discover available files and APIs."
                )

            full_content = f"{system_content}\n\n{kb}"
            if search_instruction:
                full_content += f"\n\n{search_instruction}"

            user_question = state.rewritten_question or state.question
            messages = [
                {"role": "system", "content": full_content},
                {"role": "user", "content": user_question},
            ]

        # 如果歷史訊息過長，壓縮舊的對話
        messages = await self._compact_messages(messages)

        # 取得工具定義，按權限過濾 web_search
        tools = self.tools.get_definitions()
        if not state.allow_web_search:
            tools = [t for t in tools if t["function"]["name"] != "web_search"]

        # 根據設定選擇使用 DSPy 或直接 LLM
        if settings.dspy_enabled:
            from agentic_rag.dspy_module import DSPyAgentCaller
            caller = DSPyAgentCaller()
            result = await caller.call(messages, tools)
        else:
            result = await self.llm.generate(messages, tools=tools)

        if not result.get("content", "").strip() and not result.get("tool_calls"):
            self._debug_log("agent_node", {}, {"retry": "empty response, forcing tool call"})
            fmt_hint = ""
            if settings.llm_provider not in ("openai", "anthropic"):
                fmt_hint = " Use format: <|tool_call|>call:tool_name{arg: <|\"|\">value<|\"|\">}<|tool_call|>"
            retry_messages = list(messages) + [
                {"role": "user", "content": f"You MUST call a tool now. Do NOT respond with just text. Choose the most appropriate tool and call it.{fmt_hint}"},
            ]
            result = await self.llm.generate(retry_messages, tools=tools)

        if not result.get("content", "").strip() and not result.get("tool_calls"):
            self._debug_log("agent_node", {}, {"retry": "empty again, falling back to text-only generation"})
            result = await self.llm.generate(messages, tools=None, temperature=0.5)

        if not result.get("tool_calls") and result.get("content"):
            parsed = self._parse_custom_tool_calls(result["content"])
            if parsed:
                result["tool_calls"] = parsed
                result["content"] = _TOOL_CALL_RE.sub("", result["content"]).strip()

        # 紀錄 Langfuse span：agent 思考步驟
        if self._current_trace:
            tc_info = result.get("tool_calls")
            self._current_trace.span(
                "agent_think",
                input={"messages_count": len(messages)},
                output={
                    "content_preview": result.get("content", "")[:200],
                    "tool_calls": [t["function"]["name"] for t in tc_info] if tc_info else None,
                },
            )

        self._debug_log("agent_node", {}, {
            "content_preview": result.get("content", "")[:200],
            "tool_calls": [t["function"]["name"] for t in result.get("tool_calls", [])],
        })
        return {"messages": messages + [result]}

    def _route(self, state: AgentState) -> str:
        if state.finished:
            return END
        if state.max_steps <= 0:
            return END
        last = state.messages[-1] if state.messages else {}
        if last.get("tool_calls"):
            return "execute_tool"
        if last.get("content", "").strip():
            return "execute_tool"
        return END

    def _route_after_reflect(self, state: AgentState) -> str:
        """After the reflect node: route back to ``agent`` for refinement or ``END``.

        Args:
            state: Current agent state.

        Returns:
            str: ``"agent"`` or ``END``.
        """
        # 反思通過就結束，否則回 agent 重試（直到用完 max_steps）
        if state.finished:
            return END
        if state.max_steps <= 0:
            return END
        return "agent"

    async def _reflect(self, state: AgentState) -> dict:
        self._debug_log("reflect", {"answer": state.answer, "finished": state.finished}, {})
        if not (state.finished and state.answer):
            self._debug_log("reflect", {}, {"skipped": "no answer"})
            return {}
        last = state.messages[-1] if state.messages else {}
        if last.get("tool_calls") and not self._last_tool_was(state, "submit_answer"):
            self._debug_log("reflect", {}, {"skipped": "last tool not submit_answer"})
            return {}
        result = await self._verify_and_route(
            state, state.answer, state.question,
        )
        self._debug_log("reflect", {}, result)
        return result

    async def _verify_and_route(
        self, state: AgentState, candidate_answer: str, question: str,
    ) -> dict:
        if self._contains_tool_call_pattern(candidate_answer):
            return {
                "messages": list(state.messages) + [{
                    "role": "system",
                    "content": "[Self-Reflection Review]\nThe answer contains raw tool call syntax instead of a real answer. Please execute the necessary tools first and only call submit_answer with the final result.",
                }],
                "answer": "",
                "finished": False,
                "max_steps": state.max_steps - 1,
            }

        chunks_text = "\n\n".join(
            f"[{i+1}] {c.content[:600]}"
            for i, c in enumerate(state.retrieved_chunks[-8:])
        )

        if settings.dspy_enabled:
            from agentic_rag.dspy_module import DSPyReflector
            reflector = DSPyReflector()
            is_sufficient, feedback = await reflector.call(
                question, candidate_answer, chunks_text,
            )
            if is_sufficient:
                return {"answer": candidate_answer, "finished": True}
            content = f"INSUFFICIENT: {feedback}"
        else:
            # 傳統方式：用 LLM 自身做驗證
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

        # 紀錄 Langfuse span：反思驗證
        if self._current_trace:
            self._current_trace.span(
                "reflect",
                input={"question": question},
                output={"verdict": "SUFFICIENT" if "SUFFICIENT" in content.upper()[:60] else "INSUFFICIENT"},
            )

        # 檢查 LLM 是否認為答案足夠（只取前 60 字元，忽略後面可能有的解釋）
        if "SUFFICIENT" in content.upper()[:60]:
            return {"answer": candidate_answer, "finished": True}

        # 解析 INSUFFICIENT 後的具體 feedback
        feedback = content
        for prefix in ["INSUFFICIENT:", "INSUFFICIENT"]:
            idx = feedback.upper().find(prefix.upper())
            if idx >= 0:
                # 去除前綴關鍵字，只保留具體原因
                feedback = feedback[idx + len(prefix):].strip()
                break
        # feedback 太短或空白代表 LLM 給的內容無意義，用預設訊息代替
        if not feedback or len(feedback) < 10:
            feedback = f"the answer did not fully address: {question}"

        # 把 feedback 寫入訊息列表，讓 agent 能在下一輪看到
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

    @staticmethod
    def _parse_custom_tool_calls(content: str) -> list[dict]:
        calls: list[dict] = []
        for m in _TOOL_CALL_RE.finditer(content):
            name = m.group(1)
            raw_args = m.group(2)
            args: dict[str, str] = {}
            for am in _TOOL_CALL_ARG_RE.finditer(raw_args):
                args[am.group(1)] = am.group(2)
            calls.append({
                "id": str(uuid.uuid4()),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args),
                },
            })
        return calls

    @staticmethod
    def _contains_tool_call_pattern(text: str) -> bool:
        return bool(_TOOL_CALL_RE.search(text))

    async def _execute_tool(self, state: AgentState) -> dict:
        last = state.messages[-1]
        tool_calls = last.get("tool_calls", [])

        if not tool_calls:
            content = last.get("content", "").strip()
            if content:
                if self._contains_tool_call_pattern(content):
                    return {"messages": list(state.messages) + [{
                        "role": "tool",
                        "tool_call_id": str(uuid.uuid4()),
                        "content": "The tool call format is incorrect. Use the exact format specified in the tool definitions.",
                        "name": "_parse_error",
                    }], "max_steps": state.max_steps - 1}
                return {"answer": content, "finished": True}
            return {}

        new_messages = list(state.messages)
        updated_chunks = list(state.retrieved_chunks)

        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            self._debug_log("execute_tool", {"tool": name, "finished": state.finished, "max_steps": state.max_steps}, {})
            try:
                arguments = json.loads(fn["arguments"])
            except json.JSONDecodeError:
                arguments = {}

            if name == "submit_answer":
                result = {"answer": arguments.get("answer", ""), "finished": True}
                self._debug_log("execute_tool", {}, result)
                return result

            if name == "web_search" and not state.allow_web_search:
                new_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": "Web search is disabled. Use `retrieve` or `file_search` to find local information.",
                    "name": "web_search",
                })
                continue

            output = await self.tools.execute(name, arguments)

            if self._current_trace:
                self._current_trace.span(
                    f"tool_{name}",
                    input={"arguments": arguments},
                    output={"result_preview": output[:300]},
                )

            new_messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": output,
                "name": name,
            })

            if name == "retrieve":
                for chunk in self._chunks_from_output(output):
                    if chunk not in updated_chunks:
                        updated_chunks.append(chunk)

        result = {
            "messages": new_messages,
            "retrieved_chunks": updated_chunks,
            "max_steps": state.max_steps - 1,
        }
        return result

    def _chunks_from_output(self, output: str) -> list:
        """Parse the formatted retrieve output back into Chunk objects.

        Args:
            output: Raw tool output string from a retrieve call.

        Returns:
            list[Chunk]: Extracted chunks.
        """
        from agentic_rag.models.schemas import Chunk
        chunks = []
        # 用 "---" 分隔線拆分每個 chunk 區塊
        for block in output.split("\n\n---\n\n"):
            block = block.strip()
            # 跳過空白區塊和 "No relevant documents" 這類無效訊息
            if block and not block.startswith("No "):
                chunks.append(Chunk(content=block[:500], metadata={}))
        return chunks

    async def query(self, question: str, thread_id: str = "default", allow_web_search: bool = True) -> AgentState:
        metadata = {"thread_id": thread_id, "allow_web_search": allow_web_search}
        self._current_trace = self._tracer.start_trace(
            "agent_query",
            input=question,
            metadata=metadata,
        )

        try:
            rewritten = await rewrite_question(question, llm=self.llm)

            config = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 150,
            }

            try:
                snapshot = await self._graph.aget_state(config)
                resume = snapshot and snapshot.values
            except Exception:
                resume = None

            if resume:
                state_dict = dict(snapshot.values)
                state_dict["question"] = question
                state_dict["rewritten_question"] = rewritten
                state_dict["answer"] = ""
                state_dict["finished"] = False
                state_dict["max_steps"] = 30
                state_dict.setdefault("messages", []).append({"role": "user", "content": question})
                initial = state_dict
            else:
                initial = AgentState(question=question, rewritten_question=rewritten, allow_web_search=allow_web_search).model_dump()

            final = await self._graph.ainvoke(initial, config)

            state = AgentState(**final)

            if not state.answer and state.messages:
                for msg in reversed(state.messages):
                    if msg.get("role") == "assistant" and msg.get("content"):
                        state.answer = msg["content"]
                        break

            state.answer = self._extract_answer_text(state.answer)

            if state.answer and not state.finished:
                result = await self._verify_and_route(state, state.answer, question)
                if result.get("finished"):
                    state.answer = result.get("answer", state.answer)
                    state.finished = True

            if self._current_trace:
                self._current_trace.end(output=state.answer)

            if state.answer:
                state.answer = _TOOL_CALL_RE.sub("", state.answer).strip()
                state.answer = re.sub(r'<\|"\|\>', "", state.answer).strip()

            return state
        finally:
            self._current_trace = None

    @staticmethod
    def _extract_answer_text(raw: str) -> str:
        """Strip ``submit_answer({"answer": "..."})`` wrappers if present.

        Args:
            raw: Raw answer text, possibly containing a function-call wrapper.

        Returns:
            str: Cleaned answer text.
        """
        text = raw.strip()
        # 用 regex 匹配 submit_answer({"answer": "..."}) 並只提取 answer 內容
        m = re.search(r'submit_answer\s*\(\s*\{.*?"answer"\s*:\s*"(.*?)"\s*.*?\)', text, re.DOTALL)
        if m:
            return m.group(1)
        return text
