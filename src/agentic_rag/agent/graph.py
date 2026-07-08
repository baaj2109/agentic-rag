from __future__ import annotations

import asyncio
import json
import re
from typing import Callable, Awaitable
from pathlib import Path

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agentic_rag.agent.prompts import SYSTEM_PROMPT, REFLECT_PROMPT, PROMPT_COMPACTION, PLANNER_PROMPT
from agentic_rag.agent.rewrite import rewrite_question
from agentic_rag.agent.tools import ToolRegistry
from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.models.schemas import AgentState
from agentic_rag.storage.vector_store import VectorStore
from agentic_rag.tracing import get_tracer


def _parse_reflect_json(content: str) -> dict | None:
    """Try to extract a JSON object from LLM reflect output.

    Tries (in order):
      1. Top-level JSON object in the string (``{...}``).
      2. JSON code fence (`````json...`````).
    Returns parsed dict or *None*.
    """
    # Try finding a top-level JSON object anywhere in the string
    m = re.search(r"\{[^{}]*\}", content, re.DOTALL)
    if m:
        candidate = m.group()
        try:
            parsed = json.loads(candidate)
            if all(k in parsed for k in ("correctness", "completeness", "verdict")):
                return parsed
        except json.JSONDecodeError:
            pass

    # Try code-fenced block
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", content, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(1).strip())
            if all(k in parsed for k in ("correctness", "completeness", "verdict")):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


class AgentGraph:
    """LangGraph-based Plan-and-Execute agent.

    Nodes
    -----
    * **planner** — generates or regenerates a step-by-step plan for the query.
    * **agent** — calls the LLM to decide the next action (tool call or final answer).
    * **execute_tool** — runs the selected tool and appends the result to the message list.
    * **reflect** — after ``submit_answer``, verifies answer quality and either
      accepts it or sends feedback back to the agent for refinement.
    """

    _checkpointer = None

    def __init__(self,
                on_ask_user: Callable[[str], Awaitable[str]] | None = None,
                on_status: Callable[[str], Awaitable[None]] | None = None):
        # 初始化向量儲存、LLM 客戶端和工具註冊表
        self.store = VectorStore()
        self.llm = LLMClient()
        self.tools = ToolRegistry(vector_store=self.store)
        self.on_ask_user = on_ask_user
        self._graph = self._build_graph()
        self._tracer = get_tracer()
        self._current_trace = None  # Langfuse trace for the current query
        self.on_status = on_status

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

        # 註冊三個核心節點 + 規劃節點
        workflow.add_node("planner", self._plan)
        workflow.add_node("agent", self._call_agent)
        workflow.add_node("execute_tool", self._execute_tool)
        workflow.add_node("reflect", self._reflect)

        # planner → agent
        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "agent")

        # agent → 有 tool call 就執行工具，否則結束
        workflow.add_conditional_edges("agent", self._route, {
            "execute_tool": "execute_tool",
            END: END,
        })
        # 工具執行完後進反思節點
        workflow.add_edge("execute_tool", "reflect")
        # 反思後：通過就結束，不通過就回 agent 重試或回 planner 重新規劃
        workflow.add_conditional_edges("reflect", self._route_after_reflect, {
            "agent": "agent",
            "planner": "planner",
            END: END,
        })

        checkpointer = self._build_checkpointer()
        return workflow.compile(checkpointer=checkpointer)

    def _build_checkpointer(self):
        """Initialise and return the appropriate LangGraph checkpointer.

        Supports both PostgreSQL-based and in-memory persistence depending on
        the application settings.

        Returns:
            BaseCheckpointSaver: The configured checkpointer.
        """
        if AgentGraph._checkpointer is not None:
            return AgentGraph._checkpointer
        if settings.checkpoint_type == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver #type: ignore
            AgentGraph._checkpointer = PostgresSaver.from_conn_string(settings.postgres_uri)
        else:
            AgentGraph._checkpointer = MemorySaver()
        return AgentGraph._checkpointer
    def _build_state_update(self, state: AgentState, updates: dict) -> dict:
        unknown = set(updates) - {
            "messages","answer","finished","remaining_steps","plan",
            "plan_index","reflect_failures","file_search_path",
            "input_queue","retrieved_chunks","allow_web_search",
            "path_confirmed_for",
        }
        if unknown:
            self._debug_log("state_update", {}, {"unknown_fields": list(unknown)})
        self._debug_log("state_update", {"fields": list(updates.keys())}, updates)
        return updates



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
        # 訊息量不多時不需要壓縮
        if len(messages) <= COMPACT_THRESHOLD:
            return messages

        system = messages[0] if messages and messages[0].get("role") == "system" else None
        # 始終保留最初的使用者問題，這是核心意圖
        first_user = None
        for m in messages:
            if m.get("role") == "user":
                first_user = m
                break

        # 保留最新的Ｎ筆資料，確保 agent 還記得最近發生的事
        latest = messages[-KEEP_LATEST:] if KEEP_LATEST else []
        # 將中間的歷史訊息取出進行總結
        to_compact = messages[1:-KEEP_LATEST] if system else messages[:-KEEP_LATEST]
        # 排除已保留的 first_user
        if first_user and first_user in to_compact:
            to_compact = [m for m in to_compact if m is not first_user]

        # 嘗試尋找上一次的摘要，用於累加知識
        prev_summary = "(no previous summary)"
        for m in reversed(messages):
            if m.get("role") == "system" and "[Technical Findings Summary]" in (m.get("content") or ""):
                prev_summary = m["content"].replace("[Technical Findings Summary]\n", "").strip()
                break

        history = self._format_history(to_compact)
        prompt = f"{PROMPT_COMPACTION}\n\n<previous-summary>\n{prev_summary}\n</previous-summary>\n\n## Conversation History\n{history}\n\n## Output\nSummary:"

        # 呼叫 LLM 進行總結
        result = await self.llm.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1024,
        )
        summary = (result.get("content") or "").strip()
        if not summary:
            return messages

        # 組裝壓縮後的訊息列表：系統提示 + 初始意圖 + 歷史總結 + 最新對話
        compacted = []
        if system:
            compacted.append(system)
        if first_user:
            compacted.append(first_user)
        compacted.append({"role": "system", "content": f"[Technical Findings Summary]\n{summary}"})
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

        if self.on_status:
            await self.on_status("Agent thinking...")

        self._debug_log("agent_node", {
            "question": state.question,
            "rewritten_question": state.rewritten_question or "(not used)",
            "remaining_steps": state.remaining_steps,
            "finished": state.finished,
            "answer": state.answer,
            "msg_count": len(state.messages),
            "last_msg_role": state.messages[-1].get("role") if state.messages else None,
        }, {})
        # 步數用盡時強制結束
        if state.remaining_steps <= 0:
            return self._build_state_update(state,{"messages": list(state.messages) + [{
                "role": "assistant",
                "content": "I have exhausted my available steps without finding a sufficient answer. Please rephrase your question or try a different approach.",
            }]})

        messages = list(state.messages)

        # 處理待處理任務隊列
        updated_queue = list(state.input_queue)
        if updated_queue:
            next_task = updated_queue.pop(0)
            messages.append({"role": "user", "content": f"New task from queue: {next_task}"})
            # state.input_queue = updated_queue

        # 1. 準備基礎 System Prompt (包含工具定義與策略)
        system_content = SYSTEM_PROMPT
        if not state.allow_web_search:
            system_content = system_content.replace("| `web_search` | Current or external information not in local files |", "")
            lines = system_content.split("\n")
            lines = [line for line in lines if "Use `web_search`" not in line and "Are local tools insufficient?" not in line]
            system_content = "\n".join(lines)
            system_content = system_content.replace(
                "Use `file_search` to discover what APIs and routes are available.",
                "Use `file_search` and `list_files` to discover available files and APIs."
            )

        # 2. 動態注入當前搜尋路徑
        if state.file_search_path:
            system_content += f"\n\nCURRENT_SEARCH_PATH: {state.file_search_path}\nAll file-related tool calls must be relative to this path."

        # 3. 組裝訊息 (處理首次呼叫與後續維護)
        if not messages:
            # --- 首次呼叫：組裝知識庫提示 ---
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

            full_content = f"{system_content}\n\n{kb}"
            if search_instruction:
                full_content += f"\n\n{search_instruction}"

            user_question = state.rewritten_question or state.question
            messages = [
                {"role": "system", "content": full_content},
                {"role": "user", "content": user_question},
            ]
        elif messages[0]["role"] == "system":
            # --- 後續呼叫：確保 System Prompt 更新為最新 ---
            # 保留原有 KB/search_instruction 結構，僅更新 system_content 部分
            old_system = messages[0]["content"]
            # 這是簡易的替換，假設 SYSTEM_PROMPT 是前綴
            new_system = old_system.replace(SYSTEM_PROMPT.split("##")[0], system_content.split("##")[0])
            messages[0]["content"] = new_system

        # 如果歷史訊息過長，進行壓縮摘要
        messages = await self._compact_messages(messages)

        # 注入當前 plan 狀態到 system message（包含動態 marker）
        if state.plan and messages and messages[0].get("role") == "system":
            import re as _re
            messages[0]["content"] = _re.sub(
                r"\n+## Current Plan\n.*", "",
                messages[0]["content"], flags=_re.DOTALL,
            ).rstrip()
            messages[0]["content"] += self._format_plan_section(state.plan, state.plan_index)

        # 取得工具定義，按權限過濾 web_search
        tools = self.tools.get_definitions()
        if not state.allow_web_search:
            tools = [t for t in tools if t["function"]["name"] != "web_search"]

        # 在 LLM 呼叫前建立 Langfuse span
        think_span = self._current_trace.span("agent_think", input={"messages_count": len(messages)}) if self._current_trace else None

        # 根據設定選擇使用 DSPy 或直接 LLM
        if settings.dspy_enabled:
            from agentic_rag.dspy_module import DSPyAgentCaller
            caller = DSPyAgentCaller()
            result = await caller.call(messages, tools)
        else:
            result = await self.llm.generate(messages, tools=tools)

        # 防呆機制：如果 LLM 回傳空內容或沒有呼叫工具，強制要求它呼叫工具
        if not result.get("content", "").strip() and not result.get("tool_calls"):
            self._debug_log("agent_node", {}, {"retry": "empty response, forcing tool call"})
            fmt_hint = ""
            if settings.llm_provider not in ("openai", "anthropic"):
                fmt_hint = ' Use JSON format: {"tool_call": {"name": "tool_name", "arguments": {...}}}'
            retry_messages = list(messages) + [
                {"role": "user", "content": f"You MUST call a tool now. Do NOT respond with just text. Choose the most appropriate tool and call it.{fmt_hint}"},
            ]
            result = await self.llm.generate(retry_messages, tools=tools)

        # 二次防呆：如果還是空，退回到純文字生成（不帶 tools）
        if not result.get("content", "").strip() and not result.get("tool_calls"):
            self._debug_log("agent_node", {}, {"retry": "empty again, falling back to text-only generation"})
            result = await self.llm.generate(messages, tools=None, temperature=0.5)

        # 如果有文字內容但沒有 tool_calls，嘗試解析自定義格式
        if not result.get("tool_calls") and result.get("content"):
            content, parsed = self.llm._parse_raw_content(result["content"])
            if parsed:
                result["tool_calls"] = parsed
                result["content"] = content

        # 結束 Langfuse span
        if think_span:
            tc_info = result.get("tool_calls")
            think_span.end(output={
                "content_preview": result.get("content", "")[:200],
                "tool_calls": [t["function"]["name"] for t in tc_info] if tc_info else None,
            })

        # 偵測 STEP_DONE 信號，推進 plan_index
        new_plan_index = state.plan_index
        content = result.get("content", "")
        if "[STEP_DONE]" in content and state.plan and state.plan_index < len(state.plan):
            new_plan_index = min(state.plan_index + 1, len(state.plan))
            result["content"] = content.replace("[STEP_DONE]", "").strip()

        self._debug_log("agent_node", {}, {
            "content_preview": result.get("content", "")[:200],
            "tool_calls": [t["function"]["name"] for t in result.get("tool_calls", [])],
            "plan_index": new_plan_index,
        })

        return self._build_state_update(state, {
            "messages": messages + [result],
            "input_queue": state.input_queue,
            "plan_index": new_plan_index
        })

    def _route(self, state: AgentState) -> str:
        """Route from the agent node to either tool execution or termination.

        Args:
            state: Current agent state.

        Returns:
            str: Next node name (``"execute_tool"``) or ``END``.
        """
        if state.finished:
            return END
        if state.remaining_steps <= 0:
            return END

        last = state.messages[-1] if state.messages else {}

        # 1. 檢查是否有顯式 tool_calls (JSON 解析後的)
        if last.get("tool_calls"):
            return "execute_tool"

        # 2. 檢查是否有內容
        content = last.get("content", "").strip()
        if content:
            # 判斷是否為最終答案：如果內容包含 submit_answer 關鍵字，則結束
            if "submit_answer" in content:
                return END

            # 偵測無 tool call 意圖的長篇自介文字，直接結束（不進 execute_tool）
            if self._looks_like_self_intro(content):
                return END

            # 若不是最終回答，為了兼容現有 React 邏輯與測試，
            # 任何包含內容但沒有顯式 tool_calls 的回答，我們暫時預設它可能含有未解析的工具調用，
            # 因此導向 execute_tool，讓它嘗試解析。
            return "execute_tool"

        return END

    @staticmethod
    def _looks_like_self_intro(content: str) -> bool:
        """偵測長篇自介文字，避免進入 execute_tool 觸發 think-reflect 循環。"""
        if len(content) < 50:
            return False
        if re.search(r'\{.*?\}|"name"|"arguments"', content):
            return False
        intro_starters = ["為了", "首先", "我將", "我需要", "我先", "讓我", "我是一個",
                          "I will", "I need to", "I am", "Let me", "First,",
                          "作為一個", "作為一名", "我會從"]
        for starter in intro_starters:
            if content.strip().startswith(starter):
                return True
        return False

    def _route_after_reflect(self, state: AgentState) -> str:
        """After the reflect node: route back to ``agent`` for refinement or ``END``.

        Args:
            state: Current agent state.

        Returns:
            str: ``"agent"``, ``"planner"`` or ``END``.
        """
        if state.finished:
            return END
        if state.remaining_steps <= 0:
            return END
        # 失敗 3 次以上，強制結束（避免 think-reflect 無限循環）
        if state.reflect_failures >= 3:
            return END
        # 失敗 2 次且已有計畫 → 重新規劃（不一定有用，但比繼續重試好）
        if state.plan and state.reflect_failures >= 2:
            return "planner"
        return "agent"

    @staticmethod
    def _parse_plan(text: str) -> list[str]:
        """Parse LLM's numbered-list output into a list of step strings.

        Args:
            text: Raw LLM output containing a numbered list.

        Returns:
            list[str]: Extracted steps.
        """
        steps: list[str] = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            # Match "1. step", "1) step", "- step"
            m = re.match(r"^\d+[\.\)]\s*(.*)", line)
            if m:
                step = m.group(1).strip()
                if step:
                    steps.append(step)
                continue
            m = re.match(r"^-\s*(.*)", line)
            if m:
                step = m.group(1).strip()
                if step:
                    steps.append(step)
        return steps

    async def _plan(self, state: AgentState) -> dict:
        """Planner node: generate or regenerate a step-by-step plan.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated state with a new plan and plan_index=0.
        """
        if state.plan and state.plan_index < len(state.plan):
            return {}

        if self.on_status:
            await self.on_status("Agent planning...")
        context = ""
        if state.plan:
            done = [f"✓ {s}" for i, s in enumerate(state.plan) if i < state.plan_index]
            if done:
                context = "\n\nCompleted so far:\n" + "\n".join(done)
            context += "\n\nThe previous plan was not sufficient. Create a better plan."

        prompt = PLANNER_PROMPT.format(
            question=state.rewritten_question or state.question,
        ) + context


        plan_span = self._current_trace.span("plan", input={"message": prompt}) if self._current_trace else None

        result = await self.llm.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=512,
        )
        steps = self._parse_plan(result.get("content", ""))

        self._debug_log("plan", {}, {"result": result, "steps": steps})

        if plan_span:
            plan_span.end(output={"plan": steps})

        return self._build_state_update(state,{"plan": steps, "plan_index": 0})

    def _format_plan_section(self, plan: list[str], plan_index: int) -> str:
        """Build the plan section string with dynamic markers for the system prompt.

        Args:
            plan: List of plan steps.
            plan_index: Current step index.

        Returns:
            str: Formatted plan section to inject into the system message.
        """
        if not plan:
            return ""
        lines: list[str] = []
        for i, step in enumerate(plan):
            if i < plan_index:
                marker = "✓"
            elif i == plan_index:
                marker = "→"
            else:
                marker = " "
            lines.append(f"[{marker}] {step}")
        return (
            "\n\n## Current Plan\n"
            + "\n".join(lines)
            + "\n\nFollow the plan. Complete the current step (marked →), then include [STEP_DONE] in your next response to advance the plan. When all steps are done, call submit_answer."
        )

    async def _reflect(self, state: AgentState) -> dict:
        self._debug_log("reflect", {"message":state.messages,"answer": state.answer, "finished": state.finished}, {})

        if self.on_status:
            await self.on_status("Agent reflecting...")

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
        # 防呆：如果答案中包含工具調用特徵碼，說明 agent 還沒跑完工具就想結束
        _, parsed_tools = self.llm._parse_raw_content(candidate_answer)
        if parsed_tools:
            return {
                "messages": list(state.messages) + [{
                    "role": "system",
                    "content": "[Self-Reflection Review]\nThe answer contains raw tool call syntax instead of a real answer. Please execute the necessary tools first and only call submit_answer with the final result.",
                }],
                "answer": "",
                "finished": False,
                "reflect_failures": state.reflect_failures + 1,  # 累計失敗次數，用於中斷 think-reflect 循環
                "remaining_steps": state.remaining_steps - 1,
                "file_search_path": state.file_search_path,
            }

        # 如果 agent 沒檢索過任何 chunks，表示答案純靠初始 context，
        # 沒有參考資料可驗證，直接接受（避免 reflect 因空 chunks 而無限期重試）
        if not state.retrieved_chunks:
            return self._build_state_update(state, {
                "answer": candidate_answer,
                "finished": True,
                "reflect_failures": state.reflect_failures,
                "remaining_steps": state.remaining_steps,
            })

        # 整理最近檢索到的知識庫片段作為反思的參考依據
        chunks_text = "\n\n".join(
            f"[{i+1}] {c.content[:600]}"
            for i, c in enumerate(state.retrieved_chunks[-8:])
        )

        reflect_span = None
        if settings.dspy_enabled:
            from agentic_rag.dspy_module import DSPyReflector
            reflector = DSPyReflector()
            is_sufficient, feedback = await reflector.call(
                question, candidate_answer, chunks_text,
            )
            if is_sufficient:
                return self._build_state_update(state,{"answer": candidate_answer, "finished": True})
            content = f"INSUFFICIENT: {feedback}"
        else:
            # 傳統方式：用 LLM 自身做驗證，將問題、答案、參考資料丟給 LLM 判斷
            prompt = REFLECT_PROMPT.format(
                question=question,
                answer=candidate_answer,
                chunks=chunks_text or "(none retrieved)",
            )
            reflect_span = self._current_trace.span("reflect", input={"question": question}) if self._current_trace else None
            result = await self.llm.generate(
                [{"role": "system", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
            )
            self._debug_log("reflect_result", {}, result)
            content = result.get("content", "")

        # --- JSON structured parsing (primary) ---
        scores = _parse_reflect_json(content)
        if scores:
            correctness = scores.get("correctness", "").upper()
            completeness = scores.get("completeness", "").upper()
            specificity = scores.get("specificity", "").upper()
            safety = scores.get("safety", "").upper()
            verdict = scores.get("verdict", "").upper()
            feedback = scores.get("feedback", "")
            if reflect_span:
                reflect_span.end(output={"verdict": verdict, "mode": "json"})
        else:
            # --- Regex fallback ---
            def _parse_dimension(text: str, label: str) -> str | None:
                m = re.search(rf"^{label}:\s*(\S+)", text, re.MULTILINE)
                return m.group(1).upper() if m else None

            correctness = _parse_dimension(content, "CORRECTNESS")
            completeness = _parse_dimension(content, "COMPLETENESS")
            specificity = _parse_dimension(content, "SPECIFICITY")
            safety = _parse_dimension(content, "SAFETY")
            verdict = _parse_dimension(content, "VERDICT")
            feedback = ""

            m = re.search(r"^FEEDBACK:\s*(.*)", content, re.MULTILINE | re.DOTALL)
            if m:
                feedback = m.group(1).strip()

            if not verdict:
                verdict = "SUFFICIENT" if "SUFFICIENT" in content.upper()[:60] else "INSUFFICIENT"

            if reflect_span:
                reflect_span.end(output={"verdict": verdict, "mode": "regex"})

        # 如果有任一維度不及格 → INSUFFICIENT
        if correctness == "NO" or completeness == "INCOMPLETE" or specificity == "VAGUE" or safety == "UNSAFE":
            verdict = "INSUFFICIENT"
            if not feedback:
                failed = []
                if correctness == "NO":
                    failed.append("does not address the question")
                if completeness == "INCOMPLETE":
                    failed.append("missing requested items")
                if specificity == "VAGUE":
                    failed.append("lacks concrete details")
                if safety == "UNSAFE":
                    failed.append("contains unsafe content")
                feedback = "; ".join(failed)
        else:
            # 如果所有維度都及格 → SUFFICIENT
            verdict = "SUFFICIENT"
            return {"answer": candidate_answer, "finished": True, "file_search_path": state.file_search_path}

        # # 檢查 LLM 是否認為答案足夠（只取前 60 字元，忽略後面可能有的解釋）
        # if "SUFFICIENT" in content.upper()[:60]:
        #     return {"answer": candidate_answer, "finished": True, "file_search_path": state.file_search_path}

        # # 解析 INSUFFICIENT 後的具體 feedback
        # feedback = content
        # for prefix in ["INSUFFICIENT:", "INSUFFICIENT"]:
        #     idx = feedback.upper().find(prefix.upper())
        #     if idx >= 0:
        #         # 去除前綴關鍵字，只保留具體原因
        #         feedback = feedback[idx + len(prefix):].strip()
        #         break
        # # feedback 太短或空白代表 LLM 給的內容無意義，用預設訊息代替
        # if not feedback or len(feedback) < 10:
        #     feedback = f"the answer did not fully address: {question}"

        # 把 feedback 寫入訊息列表，讓 agent 能在下一輪看到並據此改進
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
            "reflect_failures": state.reflect_failures + 1,  # 累計失敗次數，用於中斷 think-reflect 循環
            "remaining_steps": state.remaining_steps - 1,
            "file_search_path": state.file_search_path,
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


    @staticmethod
    def _build_tool_status(name: str, arguments: dict) -> str:
        LABELS = {
            "retrieve":       "Searching knowledge base",
            "file_search":    "Searching files",
            "read_file":      "Reading",
            "list_files":     "Listing",
            "tree":           "Viewing directory tree",
            "calculator":     "Calculating",
            "web_search":     "Searching web",
            "ask_user":       "Asking you",
            "submit_answer":  "Preparing answer",
            "set_base_path":  "Switching to",
            "get_base_path":  "Getting base path",
            "add_to_queue":   "Adding to queue",
            "markitdown":     "Converting",
        }

        KEY_MAP = {
            "retrieve":      "query",
            "file_search":   "pattern",
            "read_file":     "path",
            "list_files":    "directory",
            "tree":          "directory",
            "calculator":    "expression",
            "web_search":    "query",
            "set_base_path": "path",
            "ask_user":      "question",
            "add_to_queue":  "task",
            "markitdown":    "path",
        }

        label = LABELS.get(name, f"Executing {name}")
        key = KEY_MAP.get(name)
        postfix = "..."
        if key and key in arguments:
            detail = str(arguments[key])
            if len(detail) > 80:
                detail = detail[:77] + postfix
            return f"{label}: {detail}{postfix}"
        return f"{label}{postfix}"


    async def _execute_tool(self, state: AgentState) -> dict:
        """Execute all tool calls in the last message and collect results.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated state with tool outputs and incremented step counter.
        """
        last = state.messages[-1]
        tool_calls = last.get("tool_calls", [])

        if not tool_calls:
            # 如果沒有明確的 tool_calls 但有內容，且內容不含工具格式，代表 agent 直接回覆了文字
            content = last.get("content", "").strip()
            if content:
                # 既然已經統一改為 JSON 解析，這裡若沒有 tool_calls 表示這就是回答
                return {"answer": content, "finished": True}
            return {}

        new_messages = list(state.messages)
        updated_chunks = list(state.retrieved_chunks)
        file_search_path = state.file_search_path
        input_queue = list(state.input_queue)
        path_confirmed_for = state.path_confirmed_for

        # 逐一執行 message 中的所有 tool_calls
        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            self._debug_log("execute_tool", {"tool": name, "finished": state.finished, "remaining_steps": state.remaining_steps}, {})

            try:
                raw_args = fn.get("arguments", "{}")
                if not raw_args:
                    raw_args = "{}"
                arguments = json.loads(raw_args)
            except json.JSONDecodeError as e:
                self._debug_log("execute_tool", {}, {"error": f"JSON decode error: {e}"})
                new_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": f"Error: Invalid JSON arguments for tool '{name}'. Please provide a valid JSON object. Error detail: {e}",
                    "name": name,
                })
                continue

            if self.on_status:
                status_msg = self._build_tool_status(name, arguments)
                await self.on_status(status_msg)

            # submit_answer 是特殊工具，直接設定答案並結束
            if name == "submit_answer":
                result = {"answer": arguments.get("answer", ""), "finished": True}
                self._debug_log("execute_tool", {}, result)
                return self._build_state_update(state,result)

            # 權限檢查：如果 web_search 被禁用則跳過
            if name == "web_search" and not state.allow_web_search:
                new_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": "Web search is disabled. Use `retrieve` or `file_search` to find local information.",
                    "name": "web_search",
                })
                continue

            # 硬性安全柵欄：切換路徑前必須有 ask_user 對該路徑明確同意
            if name == "set_base_path":
                target = str(Path(arguments.get("path", "")).expanduser().resolve())
                confirmed = state.path_confirmed_for

                if not confirmed or str(Path(confirmed).expanduser().resolve()) != target:
                    new_messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": (
                            f"Security Error: You cannot switch to '{target}' without "
                            f"explicit user confirmation. You MUST call the `ask_user` "
                            f"tool first to ask for permission to switch to this specific directory."
                        ),
                        "name": name,
                    })
                    continue

            # 在工具執行前建立 Langfuse span
            tool_span = self._current_trace.span(f"tool_{name}", input={"arguments": arguments}) if self._current_trace else None

            # 呼叫 ToolRegistry 執行具體工具邏輯
            if name == "ask_user" and self.on_ask_user:
                output = await self.on_ask_user(arguments.get("question", ""))
                # 從 ask_user 的 JSON arguments 中讀取 path 參數
                p = arguments.get("path")
                if p:
                    path_confirmed_for = str(Path(p).expanduser().resolve())
            else:
                output = await self.tools.execute(name, arguments, file_search_path=file_search_path)

            # 結束 Langfuse span
            if tool_span:
                tool_span.end(output={"result_preview": output[:300]})

            # 動態更新工作路徑
            if name == "set_base_path" and not output.startswith("Error"):
                file_search_path = str(Path(arguments["path"]).expanduser().resolve())
                self._debug_log("execute_tool", {"action": "path_updated"}, {"new_path": file_search_path})

            # 動態更新任務隊列
            if name == "add_to_queue" and not output.startswith("Error"):
                task = arguments.get("task")
                if isinstance(task, str) and task.strip():
                    input_queue.append(task)
                    self._debug_log("execute_tool", {"action": "queue_updated"}, {"queue": input_queue})

            new_messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": output,
                "name": name,
            })

            # 如果執行的是 retrieve，則將找回的 chunks 加入 state 中供後續反思節點使用
            if name == "retrieve":
                for chunk in self._chunks_from_output(output):
                    if chunk not in updated_chunks:
                        updated_chunks.append(chunk)

        return self._build_state_update(state, {
            "messages": new_messages,
            "retrieved_chunks": updated_chunks,
            "remaining_steps": state.remaining_steps - 1,
            "file_search_path": file_search_path,
            "input_queue": input_queue,
            "path_confirmed_for": path_confirmed_for,
        })

    def _chunks_from_output(self, output: str) -> list:
        """Parse the formatted retrieve output back into Chunk objects.

        Args:
            output: Raw tool output string from a retrieve call.

        Returns:
            list[Chunk]: Extracted chunks.
        """
        from agentic_rag.models.schemas import Chunk
        chunks = []
        # 用 "---" 分隔線拆分每個 chunk 區塊（對應 ToolRegistry 的格式化輸出）
        for block in output.split("\n\n---\n\n"):
            block = block.strip()
            # 跳過空白區塊和 "No relevant documents" 這類無效訊息
            if block and not block.startswith("No "):
                # 這裡目前只重建內容，metadata 等後續需要時再擴充
                chunks.append(Chunk(content=block[:500], metadata={}))
        return chunks

    async def query(self, question: str, thread_id: str = "default", allow_web_search: bool = True, file_search_path: str | None = None, initial_context: str | None = None) -> AgentState:
        """Execute a full agentic RAG query loop.

        Args:
            question: The user's input question.
            thread_id: Unique identifier for the conversation thread.
            allow_web_search: Whether the agent is permitted to use the web_search tool.
            file_search_path: Optional base path override for file tools.
            initial_context: Optional extra context injected into the user message before the question.

        Returns:
            AgentState: The final state of the agent after completion or exhaustion.
        """
        metadata = {"thread_id": thread_id, "allow_web_search": allow_web_search, "file_search_path": file_search_path, "initial_context": bool(initial_context)}
        self._current_trace = self._tracer.start_trace(
            "agent_query",
            input=question,
            metadata=metadata,
        )

        try:
            config = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 150,
            }

            # 2. 狀態恢復：嘗試從 checkpointer 中恢復之前的對話狀態
            try:
                snapshot = await self._graph.aget_state(config)
                resume = snapshot and snapshot.values
                if resume:
                    self._debug_log("query", {"action": "state_resumed"}, {"current_path": snapshot.values.get("file_search_path")})
            except Exception:
                resume = None
                snapshot = None

            # 1. 改寫問題：優化檢索效果
            # 提取最近的對話歷史用於改寫問題，幫助理解代名詞
            history_text = ""
            if resume and snapshot and "messages" in snapshot.values:
                history_text = self._format_history(snapshot.values["messages"][-5:])

            if self.on_status:
                await self.on_status("Rewriting question...")

            rewritten = await rewrite_question(question, history=history_text, llm=self.llm)
            if initial_context:
                rewritten = f"Here are the relevant Wikipedia articles:\n\n{initial_context}\n\nBased on the articles above, answer: {rewritten}"

            if resume:
                # 使用原子化 update_state 更新狀態，防止併發競爭
                existing_messages = snapshot.values.get("messages", []) if snapshot else []
                update_data = {
                    "question": question,
                    "rewritten_question": rewritten,
                    "answer": "",
                    "finished": False,
                    "remaining_steps": 30,
                    "messages": existing_messages + [{"role": "user", "content": question}],
                    "plan": [],
                    "plan_index": 0,
                    "reflect_failures": 0,  # 重置失敗次數，避免 carry over 到下一輪
                    "allow_web_search": allow_web_search,
                    "path_confirmed_for": None,  # 新 user message 清除之前的路徑確認
                }
                if file_search_path is not None:
                    update_data["file_search_path"] = file_search_path

                await self._graph.aupdate_state(config, update_data)
                initial = None # ainvoke 將從現有狀態繼續
            else:
                # 建立全新的 AgentState
                state_data = {
                    "question": question,
                    "rewritten_question": rewritten,
                    "allow_web_search": allow_web_search,
                }
                if file_search_path is not None:
                    state_data["file_search_path"] = file_search_path
                initial = AgentState(**state_data).model_dump()

            # 3. 執行圖任務：啟動 LangGraph 狀態機執行 agent → tool → reflect 循環
            try:
                final = await self._graph.ainvoke(initial, config)
            except asyncio.CancelledError:
                # 取消時重新保存乾淨的 state，確保下一輪能正確恢復上下文
                if resume:
                    await self._graph.aupdate_state(config, update_data)
                raise

            state = AgentState(**final)

            # 4. 後處理：如果沒有明確的 answer 欄位，從最後一則 assistant 訊息中提取
            if not state.answer and state.messages:
                for msg in reversed(state.messages):
                    if msg.get("role") == "assistant" and msg.get("content"):
                        state.answer = msg["content"]
                        break

            state.answer = self._extract_answer_text(state.answer)

            # 5. 二次驗證：如果 agent 提早結束但答案不充分，強制再跑一次驗證
            if state.answer and not state.finished:
                result = await self._verify_and_route(state, state.answer, question)
                if result.get("finished"):
                    state.answer = result.get("answer", state.answer)
                    state.finished = True

            if self._current_trace:
                self._current_trace.end(output=state.answer)
            await self._tracer.ashutdown()

            # 6. 清理：移除答案中殘留的特殊標籤或工具格式
            if state.answer:
                state.answer = state.answer.strip()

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
        # 支援多種引號格式 (", ') 以及 submit_answer: answer= 這種常見格式
        # 1. 匹配 submit_answer({"answer": "..."}) 或 submit_answer(answer="...")
        m = re.search(r'submit_answer\s*\(\s*\{?.*?"?answer"?\s*[:=]\s*["\'](.*?)["\']\s*.*?\}?\s*\)', text, re.DOTALL)
        if m:
            return m.group(1)
        # 2. 匹配 submit_answer: answer=...
        m = re.search(r'submit_answer\s*:\s*answer\s*=\s*(.*)', text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # 3. 如果答案包含 raw tool call 語法（<|tool_call|> 或 {"tool_call"），表示 agent 未完成，回退為空
        if re.search(r'<\|tool_call\||\{\s*"tool_call"', text):
            return ""
        return text
