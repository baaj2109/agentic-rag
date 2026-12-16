from __future__ import annotations

import asyncio
import logging
import hashlib
import json
import re
from typing import Any, Callable, Awaitable

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from pydantic import BaseModel, Field

from agentic_rag.agent.prompts import SYSTEM_PROMPT, PROMPT_COMPACTION
from agentic_rag.agent.graph_spec import NODE_BYPASS, GraphSpec, apply_tool_policy, resolve_spec
from agentic_rag.agent.executor import ExecutorMixin
from agentic_rag.agent.planner import PlannerMixin
from agentic_rag.agent.reflector import ReflectorMixin
from agentic_rag.agent.rewrite import rewrite_question
from agentic_rag.agent.rewrite_checks import looks_like_followup
from agentic_rag.agent.tools import ToolRegistry, DecomposeOutput
from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.models.schemas import AgentState, Chunk
from agentic_rag.storage.vector_store import NullVectorStore, VectorStore
from agentic_rag.text_utils import STOPWORDS, cjk_chars, content_words
from agentic_rag.tracing import get_tracer


class CombinedAnswer(BaseModel):
    """Structured output for combining decomposed sub-answers into a final answer."""

    answer: str = Field(
        description="The final combined answer (a name, number, or short phrase). Empty string if not enough info."
    )


logger = logging.getLogger(__name__)


class AgentGraph(PlannerMixin, ReflectorMixin, ExecutorMixin):
    """LangGraph-based Plan-and-Execute agent.

    Nodes
    -----
    * **planner** — generates or regenerates a step-by-step plan for the query,
      and runs deterministic file discovery to seed ``candidate_files``.
    * **auto_decompose** — answers a multi-hop plan's sub-questions with
      SubAgents and combines the results.
    * **agent** — calls the LLM to decide the next action (tool call or final answer).
    * **execute_tool** — runs the selected tool and appends the result to the message list.
    * **reflect** — after ``submit_answer``, verifies answer quality and either
      accepts it or sends feedback back to the agent for refinement.

    Which of these run is decided by :class:`~agentic_rag.agent.graph_spec.GraphSpec`;
    a disabled node stays registered but is bypassed (see ``_node``).
    """

    # Per-instance checkpointer cache. Previously a class attribute, which leaked
    _checkpointer = None

    # region Initialization & Spec
    def __init__(
        self,
        on_ask_user: Callable[[str], Awaitable[str]] | None = None,
        on_status: Callable[[str], Awaitable[None]] | None = None,
        on_rewrite: Callable[[str], Awaitable[None]] | None = None,
        spec: GraphSpec | dict | None = None,
        store: VectorStore | NullVectorStore | None = None,
    ):
        # 初始化向量儲存、LLM 客戶端和工具註冊表
        self.spec = resolve_spec(spec)
        self.store = store if store is not None else VectorStore()
        self.llm = LLMClient()
        self.on_status = on_status
        self.tools = ToolRegistry(vector_store=self.store, on_status=on_status)
        self.on_ask_user = on_ask_user
        self._graph = self._build_graph()
        self._tracer = get_tracer()
        self._current_trace = None
        self.on_rewrite = on_rewrite

    def _debug_log(self, node: str, input_data, output_data):
        """Log node execution details if debug mode is enabled.

        Args:
            node: Name of the graph node.
            input_data: Data passed into the node.
            output_data: Data returned from the node.
        """
        if not settings.debug:
            return
        logger.debug("\n─── [%s] ───", node)
        if isinstance(input_data, dict):
            for k, v in input_data.items():
                s = str(v)
                logger.debug("  in.%s = %s", k, f"{s[:200]}{'…' if len(s) > 200 else ''}")
        if isinstance(output_data, dict):
            for k, v in output_data.items():
                s = str(v)
                logger.debug("  out.%s = %s", k, f"{s[:200]}{'…' if len(s) > 200 else ''}")

    @staticmethod
    def _recursion_limit(max_steps: int) -> int:
        """Derive LangGraph's super-step budget from the agent's own step budget.

        A single agent turn costs at most 3 super-steps (agent → execute_tool →
        reflect → agent), so the graph budget must stay well above
        ``3 * max_steps``; otherwise a healthy run trips "Recursion limit
        reached" before ``remaining_steps`` is able to stop the loop.
        """
        return max(150, 10 + 4 * max_steps)

    @staticmethod
    def _is_new_task(question: str, task_question: str | None) -> bool:
        """Heuristic: whether *question* is a new task rather than a follow-up."""
        if not task_question or not question:
            return False
        q = question.strip()
        t = task_question.strip()
        if q == t:
            return False
        # 明確追問詞 → 不是新任務
        try:
            from agentic_rag.agent.rewrite import looks_like_followup

            if looks_like_followup(q):
                return False
        except Exception:
            return False

        # 英文 content word 重疊
        en_q = set(content_words(q))
        en_t = set(content_words(t))
        if en_q and en_t:
            overlap = len(en_q & en_t) / max(len(en_q), 1)
            if overlap < 0.2 and len(q) >= 8:
                return True

        # 中文 CJK 字元重疊
        cjk_q = set(cjk_chars(q))
        cjk_t = set(cjk_chars(t))
        if cjk_q and cjk_t:
            overlap = len(cjk_q & cjk_t) / max(len(cjk_q), 1)
            if overlap < 0.3 and len(q) >= 6:
                return True

        # 新的專有名詞 → 新任務
        try:
            from agentic_rag.text_utils import proper_nouns

            new_nouns = set(proper_nouns(q)) - set(proper_nouns(t))
            if new_nouns and len(q) >= 8:
                return True
        except Exception:
            return False

        return False

    # endregion
    # region Node Wrappers & Policy
    def _node(self, name: str, fn: Callable) -> Callable:
        """Wrap a node so a disabled one runs its documented bypass instead.

        Keeping the node registered means routers and edges never change; only
        the behaviour does. See :data:`graph_spec.NODE_BYPASS` for the bypass
        each node implements when skipped.
        """
        if self.spec.is_node_enabled(name):
            return fn

        bypass = NODE_BYPASS.get(name, "empty")

        async def _skipped(state: AgentState) -> dict:
            self._debug_log(name, {"skipped": True, "bypass": bypass}, {})
            if bypass == "plan_reset":
                # planner 停用：清空計畫，讓 agent 直接用自己的推理走迴圈
                return {
                    "plan": [],
                    "plan_index": 0,
                    "step_results": [],
                    "current_step_worked": False,
                    "last_plan_hash": "",
                }
            if bypass == "accept_answer":
                # reflect 停用：不做二次驗證，有答案就直接收
                if state.answer and not state.finished:
                    return {"finished": True, "awaiting_verification": False}
            return {}

        return _skipped

    def _apply_tool_policy(self, prompt: str) -> str:
        """Remove prompt text that advertises tools disabled by the spec.

        A disabled tool is absent from the tool list, so leaving its table row or
        its dedicated rule in place would make the model call something that
        cannot run. A line is dropped only when it exists *solely* to describe a
        disabled tool; a line that also references a still-enabled tool (such as
        the path-switch rule, which names both ``ask_user`` and
        ``set_base_path``) is kept and, where the behaviour changes, rewritten.
        """
        return apply_tool_policy(prompt, self.spec.disabled_tools, self.tools.get_names())

    def _build_tools(self, state: AgentState) -> list[dict]:
        """Tool definitions offered to the model for this turn."""
        tools = self.tools.get_definitions()
        tools = [t for t in tools if self.spec.is_tool_enabled(t["function"]["name"])]
        if not state.allow_web_search:
            tools = [t for t in tools if t["function"]["name"] != "web_search"]
        return tools

    # endregion
    # region Graph Construction
    def _build_graph(self) -> StateGraph:
        """Construct the LangGraph state machine with agent → tool → reflect edges.

        Returns:
            StateGraph: Compiled LangGraph with checkpointer.
        """
        workflow = StateGraph(AgentState)

        workflow.add_node("planner", self._node("planner", self._plan))
        workflow.add_node("auto_decompose", self._node("auto_decompose", self._auto_decompose))
        workflow.add_node("agent", self._node("agent", self._call_agent))
        workflow.add_node("execute_tool", self._node("execute_tool", self._execute_tool))
        workflow.add_node("reflect", self._node("reflect", self._reflect))

        workflow.set_entry_point("planner")
        workflow.add_conditional_edges(
            "planner", self._route_after_planner, {"auto_decompose": "auto_decompose", "agent": "agent"}
        )
        workflow.add_edge("auto_decompose", "reflect")
        # agent → 有 tool call 就執行工具，有文字答案就驗證，否則結束
        workflow.add_conditional_edges(
            "agent", self._route, {"execute_tool": "execute_tool", "reflect": "reflect", END: END}
        )
        # 工具執行完後進反思節點
        workflow.add_edge("execute_tool", "reflect")
        # 反思後：通過就結束，不通過就回 agent 重試或回 planner 重新規劃
        workflow.add_conditional_edges(
            "reflect", self._route_after_reflect, {"agent": "agent", "planner": "planner", END: END}
        )

        checkpointer = self._build_checkpointer()
        return workflow.compile(checkpointer=checkpointer)

    # 純功能詞停用詞（不含領域詞，如 first/lady/maiden/mother/president 等皆保留）
    # 實際定義在 agentic_rag.text_utils，讓 rewrite.py 的驗證層可以共用同一份
    # 分詞與停用詞規則（rewrite.py 不能 import graph.py，會造成循環 import）。
    _STOPWORDS = STOPWORDS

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
            from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore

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

    async def _compact_messages(self, messages: list[dict], query_context: str = "") -> list[dict]:
        """Summarize old messages to keep the context window manageable.

        Preserves the frozen prefix (system at [0], first user at [1]) by
        reference — they are NEVER modified or recreated. Only the trajectory
        between the prefix and recent messages is compacted into a summary.

        After compaction, the message structure is:
          [0] system (immutable, same object)
          [1] first user question (immutable, same object)
          [2] Technical Findings Summary (new, frozen after creation)
          [3+] recent trajectory (preserved) + new messages (appended)
        """
        COMPACT_THRESHOLD = 20  # 訊息數未超過此門檻時不壓縮，直接回傳原列表
        KEEP_RECENT = 6  # 保留最後 6 則訊息，維持近期推理細節

        # 訊息數未達壓縮門檻，直接回傳，避免不必要的 LLM 呼叫
        if len(messages) <= COMPACT_THRESHOLD:
            return messages

        # --- 凍結前綴：system + 第一個 user 問題（以參考保留，不複製、不修改） ---
        # system prompt 與原始問題是 agent 的「錨」，絕不重寫/複製，避免身份/任務漂移
        system = messages[0] if messages and messages[0].get("role") == "system" else None
        first_user = None
        for m in messages:
            if m.get("role") == "user":
                first_user = m
                break

        # 前綴長度 = (有 system ? 1 : 0) + (有 first_user ? 1 : 0)
        prefix_len = (1 if system else 0) + (1 if first_user else 0)

        # --- 在軌跡中尋找既有摘要（從前綴之後開始搜尋，避免誤判 system prompt） ---
        existing_summary = None
        summary_end_idx = prefix_len  # 預設：未找到摘要，從前綴後開始
        for i in range(prefix_len, len(messages)):
            m = messages[i]
            if m.get("role") == "system" and "[Technical Findings Summary]" in (m.get("content") or ""):
                # 取出既有摘要文字（去掉標題前綴），供增量更新使用
                existing_summary = m["content"].replace("[Technical Findings Summary]\n", "").strip()
                summary_end_idx = i + 1  # 摘要的下一則訊息索引
                break

        # --- 將軌跡分割為 [待壓縮 to_compact] 與 [保留 recent] ---
        # recent = 最後 KEEP_RECENT 則，維持近期推理細節
        recent = messages[-KEEP_RECENT:] if KEEP_RECENT else []
        # compact_end 確保 to_compact 與 recent 不重疊
        compact_end = len(messages) - len(recent)
        to_compact = messages[summary_end_idx:compact_end]

        # 若沒有可壓縮的內容，直接回傳原 messages
        if not to_compact:
            return messages

        # --- 建立壓縮 prompt：包含 query context、既有摘要與待壓縮歷史 ---
        # _format_history 把 to_compact 轉成文字；query_context 提供當前任務錨點
        history = self._format_history(to_compact)
        query_block = f"<current_task>{query_context}</current_task>\n\n" if query_context else ""
        prompt = (
            f"{PROMPT_COMPACTION}\n\n"
            f"{query_block}"
            f"<previous-summary>\n{existing_summary or '(no previous summary)'}\n"
            f"</previous-summary>\n\n"
            f"## Conversation History\n{history}\n\n## Output\nSummary:"
        )

        # 呼叫 LLM 產生摘要（溫度 0、最多 1024 tokens）；空結果則不壓縮
        result = await self.llm.generate([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=1024)
        summary = (result.text or "").strip()
        if not summary:
            return messages

        # --- 重建訊息列表：凍結前綴 + 新摘要 + 近期軌跡 ---
        compacted = []
        if system:
            compacted.append(system)  # Position 0：不可變的 system prompt
        if first_user:
            compacted.append(first_user)  # Position 1：不可變的原始問題
        # Position 2：新產生的技術發現摘要
        compacted.append({"role": "system", "content": f"[Technical Findings Summary]\n{summary}"})
        # Positions 3+：保留的近期軌跡（+ 之後新追加的訊息）
        compacted.extend(recent)

        if settings.debug:
            logger.debug("\n─── [compaction] ───")
            logger.debug("  before: %d messages", len(messages))
            logger.debug("  after:  %d messages", len(compacted))
            logger.debug("  compacted: %d msgs, kept: %d recent", len(to_compact), len(recent))
            logger.debug("  summary: %s…", summary[:200])

        return compacted

    # endregion
    # region Agent ReAct Loop
    async def _announce_agent_turn(self, state: AgentState) -> None:
        """Emit the per-turn status line and debug snapshot for the agent node."""
        if self.on_status:
            await self.on_status("Agent thinking...")
        self._debug_log(
            "agent_node",
            {
                "question": state.question,
                "rewritten_question": state.rewritten_question or "(not used)",
                "remaining_steps": state.remaining_steps,
                "finished": state.finished,
                "answer": state.answer,
                "msg_count": len(state.messages),
                "last_msg_role": state.messages[-1].get("role") if state.messages else None,
            },
            {},
        )

    def _best_effort_submit_update(self, state: AgentState) -> dict | None:
        """Force a best-effort ``submit_answer`` when the step budget is exhausted.

        Returns a state update, or ``None`` when steps remain.
        """
        if state.remaining_steps > 0:
            return None
        # 步數用盡時：不要直接繳回白卷，而是強制以「目前最佳答案」提交，
        # 讓流程仍經 reflect 把關並把答案（即使是部分/不確定的）回傳給使用者，
        # 而不是以一段「exhausted」說明草草結束。
        best_effort = (
            state.answer
            or "I could not complete the search within the available steps. "
            "Based on the facts retrieved, I can only offer a partial answer."
        )
        envelope = {"stage": "answer", "answer": best_effort, "rationale": "steps exhausted; best-effort submit"}
        assistant_msg = {
            "role": "assistant",
            "content": best_effort,
            "action": envelope,
            "tool_calls": [
                {
                    "id": "force_submit",
                    "type": "function",
                    "function": {"name": "submit_answer", "arguments": '{"answer": ' + json.dumps(best_effort) + "}"},
                }
            ],
        }
        return {
            "messages": list(state.messages) + [assistant_msg],
            "answer": best_effort,
            "awaiting_verification": True,
            "last_action": envelope,
        }

    @staticmethod
    def _append_queued_task(state: AgentState, messages: list[dict]) -> list[str]:
        """Pop the next queued task into the trajectory and update ``state.input_queue``."""
        updated_queue = list(state.input_queue)
        if updated_queue:
            next_task = updated_queue.pop(0)
            messages.append({"role": "user", "content": f"New task from queue: {next_task}"})
        state.input_queue = updated_queue
        return updated_queue

    def _agent_system_content(self, state: AgentState) -> str:
        """Build the system prompt for this turn (tool policy + web_search removal)."""
        # 1. Build system content (base prompt — no dynamic injection into system msg)
        system_content = self._apply_tool_policy(SYSTEM_PROMPT)
        if not state.allow_web_search:
            system_content = system_content.replace(
                "| `web_search` | Current or external information not in local files |", ""
            )
            lines = system_content.split("\n")
            lines = [
                line for line in lines if "Use `web_search`" not in line and "Are local tools insufficient?" not in line
            ]
            system_content = "\n".join(lines)
            system_content = system_content.replace(
                "Use `file_search` to discover what APIs and routes are available.",
                "Use `file_search` and `list_files` to discover available files and APIs.",
            )
        return system_content

    @staticmethod
    def _prefix_hashes(state: AgentState, system_content: str) -> tuple[str, str]:
        """Compute the system-content and plan hashes used for prefix/plan dedup."""
        system_hash = hashlib.md5(system_content.encode(), usedforsecurity=False).hexdigest()
        current_plan_hash = (
            hashlib.md5(json.dumps(state.plan).encode(), usedforsecurity=False).hexdigest() if state.plan else ""
        )
        return system_hash, current_plan_hash

    def _initial_prefix_messages(self, state: AgentState, system_content: str, user_question: str) -> list[dict]:
        """Build the frozen prefix for the very first agent call (system + first user)."""
        # First call — build initial context with KB info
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
        return [{"role": "system", "content": full_content}, {"role": "user", "content": user_question}]

    def _rebuild_message_prefix(
        self, state: AgentState, messages: list[dict], system_content: str, system_hash: str
    ) -> tuple[list[dict], str]:
        """Decide whether the frozen prefix must be rebuilt.

        Returns ``(messages, new_plan_hash)``. ``new_plan_hash`` is ``""`` after a
        rebuild so the plan section is re-appended; otherwise it keeps
        ``state.last_plan_hash``.
        """
        # 3. Determine if prefix needs rebuild (system content changed or first call)
        prefix_changed = (
            not messages
            or messages[0].get("content", "") != system_content
            or (state.last_system_content_hash and state.last_system_content_hash != system_hash)
        )
        if not prefix_changed:
            # Prefix is stable — track existing plan hash
            return messages, state.last_plan_hash

        # Rebuild prefix (first call or system content changed)
        user_question = state.rewritten_question or state.question
        if not messages:
            messages = self._initial_prefix_messages(state, system_content, user_question)
        else:
            # System content changed — rebuild prefix, keep trajectory
            old_trajectory = messages[1:]
            messages = [{"role": "system", "content": system_content}]
            messages.append({"role": "user", "content": user_question})
            messages.extend(old_trajectory)
        return messages, ""  # Force fresh plan on prefix rebuild

    async def _compact_and_append_plan(
        self, state: AgentState, messages: list[dict], current_plan_hash: str, new_plan_hash: str
    ) -> tuple[list[dict], str]:
        """Compact the trajectory if needed, then append the plan section when it changed."""
        # 4. Compact if needed (preserves frozen prefix positions 0, 1)
        query_ctx = state.rewritten_question or state.question
        messages = await self._compact_messages(messages, query_context=query_ctx)

        # 5. Append plan if changed (dedup via hash — never modify existing messages)
        if state.plan and current_plan_hash != new_plan_hash:
            plan_text = self._format_plan_section(state.plan, state.plan_index, state.step_results)
            messages.append({"role": "user", "content": plan_text})
            new_plan_hash = current_plan_hash
        return messages, new_plan_hash

    def _append_dynamic_context(self, state: AgentState, messages: list[dict]) -> None:
        """Append per-turn context (search path, candidate files, progress, suffix)."""
        # 6. Append dynamic context as trajectory messages (not in system prompt)
        dynamic_context = []
        if state.file_search_path:
            dynamic_context.append(
                f"[Context] CURRENT_SEARCH_PATH: {state.file_search_path}\n"
                f"All file-related tool calls must be relative to this path."
            )
        if state.candidate_files:
            files_block = "\n".join(f"  - {f}" for f in state.candidate_files)
            dynamic_context.append(
                f"[Context] RELEVANT FILES FOUND IN THE KNOWLEDGE BASE "
                f"(prefer these for file_search / read_file):\n{files_block}"
            )

        # Runtime status bar (code-maintained, not LLM-generated)
        MAX_STEPS = state.max_steps or self.spec.max_steps
        used_steps = MAX_STEPS - state.remaining_steps
        status_parts = [f"[Context] PROGRESS: step {used_steps}/{MAX_STEPS}"]
        if state.plan:
            plan_total = len(state.plan)
            status_parts.append(f"plan step {state.plan_index + 1}/{plan_total}")
        tools_used = set()
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    tools_used.add(tc["function"]["name"])
        if tools_used:
            status_parts.append(f"tools used: {', '.join(sorted(tools_used))}")
        dynamic_context.append(" | ".join(status_parts))

        suffix = getattr(self, "_system_prompt_suffix", None)
        if suffix:
            dynamic_context.append(f"[Context] {suffix}")

        # Append only if not already in recent messages (dedup)
        recent_contents = [m.get("content", "") for m in messages[-8:]]
        for ctx in dynamic_context:
            if ctx not in recent_contents:
                messages.append({"role": "user", "content": ctx})

    async def _generate_agent_result(self, messages: list[dict], tools: list[dict]):
        """Call the LLM (DSPy or direct) with empty-response retries and tracing."""
        # 在 LLM 呼叫前建立 Langfuse span
        think_span = (
            self._current_trace.span("agent_think", input={"messages_count": len(messages)})
            if self._current_trace
            else None
        )

        # 根據設定選擇使用 DSPy 或直接 LLM
        if settings.dspy_enabled:
            from agentic_rag.dspy_module import DSPyAgentCaller

            caller = DSPyAgentCaller()
            result = await caller.call(messages, tools)
        else:
            result = await self.llm.generate(messages, tools=tools)

        # 防呆機制：如果 LLM 回傳空內容或沒有呼叫工具，強制要求它呼叫工具
        if not result.text.strip() and not result.tool_calls:
            self._debug_log("agent_node", {}, {"retry": "empty response, forcing tool call"})
            retry_messages = list(messages) + [
                {
                    "role": "user",
                    "content": "You MUST call a tool now. Do NOT respond with just text. Choose the most appropriate tool and call it.",
                }
            ]
            result = await self.llm.generate(retry_messages, tools=tools)

        # 二次防呆：如果還是空，退回到純文字生成（不帶 tools）
        if not result.text.strip() and not result.tool_calls:
            self._debug_log("agent_node", {}, {"retry": "empty again, falling back to text-only generation"})
            result = await self.llm.generate(messages, tools=None, temperature=0.5)

        # 結束 Langfuse span
        if think_span:
            tc_info = result.tool_calls
            think_span.end(
                output={
                    "content_preview": result.text[:200],
                    "tool_calls": [tc.name for tc in tc_info] if tc_info else None,
                }
            )
        return result

    def _resolve_plan_advancement(self, state: AgentState, result):
        """Advance the plan from the agent result and normalise the display text.

        Returns ``(action, new_plan_index, new_step_results, new_step_worked, nudge)``.
        """
        # 追蹤目前步驟是否已實際執行工具動作（跨 agent 多輪工作同一個步驟時保留）
        had_tool = bool(result.tool_calls)
        content = result.text
        result.text = content.replace("[STEP_DONE]", "").strip()
        action = result.get("action")
        # 由結構化信封的 done 欄位決定步驟推進；若無信封則退回原本的
        # [STEP_DONE] / tool 啟發式（相容舊行為）。
        if action is not None:
            new_plan_index, new_step_results, new_step_worked, nudge = self._advance_plan_from_action(
                state, action, result.tool_calls or []
            )
            # 把要顯示給使用者的訊息內容從原始 JSON 信封改成可讀文字：
            # answer 階段顯示答案本身；step/blocked 階段顯示 rationale（若有）。
            if action.get("stage") == "answer" and action.get("answer"):
                result.text = str(action["answer"])
            elif action.get("rationale"):
                result.text = str(action["rationale"])
            else:
                result.text = ""
        else:
            new_plan_index, new_step_results, new_step_worked, nudge = self._advance_plan_on_step_done(
                state, content, had_tool
            )
        return action, new_plan_index, new_step_results, new_step_worked, nudge

    def _agent_turn_update(
        self,
        state: AgentState,
        messages: list[dict],
        appended: list[dict],
        result,
        action,
        new_plan_index: int,
        new_step_results: list[str],
        new_step_worked: bool,
        system_hash: str,
        new_plan_hash: str,
    ) -> dict:
        """Build the state update for this agent turn (answer vs tool-call branch)."""
        has_tool_calls = bool(result.tool_calls)
        has_content = bool(result.text.strip())
        # 無 tool_calls 但有內容 → 是文字回答，設 answer+awaiting_verification 讓 reflect 把關
        if not has_tool_calls and has_content and not state.finished:
            result_text = result.text.strip()
            return {
                "messages": messages + appended,
                "input_queue": state.input_queue,
                "answer": result_text,
                "awaiting_verification": True,
                "remaining_steps": state.remaining_steps - 1,
                "plan_index": new_plan_index,
                "step_results": new_step_results,
                "current_step_worked": new_step_worked,
                "last_action": action,
                "last_plan_hash": new_plan_hash,
                "last_system_content_hash": system_hash,
                "consecutive_empty_turns": 0,
            }
        # tool call 分支同樣要扣步數：這是最常見的一輪，若不扣，
        # 「agent → execute_tool → reflect → agent」會以 0 步消耗前進，
        # 直到撞上 LangGraph 的 recursion_limit。
        return {
            "messages": messages + appended,
            "input_queue": state.input_queue,
            "plan_index": new_plan_index,
            "step_results": new_step_results,
            "current_step_worked": new_step_worked,
            "last_action": action,
            "last_plan_hash": new_plan_hash,
            "last_system_content_hash": system_hash,
            "remaining_steps": state.remaining_steps - 1,
            "consecutive_empty_turns": 0 if has_tool_calls else state.consecutive_empty_turns + 1,
        }

    async def _call_agent(self, state: AgentState) -> dict:
        """Agent 節點：根據目前 state 決定下一個動作（tool call 或文字答案）。

        這個節點是 ReAct 迴圈的「思考」階段：它不直接執行工具，而是組裝
        prompt/context、呼叫 LLM、把結果正規化後交給 execute_tool 或 reflect。

        Workflow（依序）：
        1. ``_announce_agent_turn``：發 status 與 debug snapshot。
        2. ``_best_effort_submit_update``：``remaining_steps<=0`` 時強制用
           ``state.answer``（或 partial-answer 文案）組一個 ``submit_answer``
           tool_call，讓流程仍走 reflect 而不是直接結束。
        3. ``messages = list(state.messages)`` 複製對話；``_append_queued_task``
           把 ``input_queue`` 最前面任務以 ``New task from queue: ...`` 加進來
           （注意：這裡只改 messages，不回寫 state.input_queue）。
        4. ``_agent_system_content``：``SYSTEM_PROMPT`` 套 ``_apply_tool_policy``
           移除停用工具說明；``allow_web_search=False`` 時再拿掉 web_search
           相關句子並改寫 file_search 指引。
        5. ``_prefix_hashes``：算 system_content 與 plan 的 md5，用來判斷
           frozen prefix 是否要重建、plan section 是否重複。
        6. ``_rebuild_message_prefix``：第一輪或 system content 變了才重建
           ``[system, first_user]`` 前綴；``_initial_prefix_messages`` 會依
           ``store.count()`` / ``allow_web_search`` 決定 KB 說明與 web_search
           禁用警告。重建後 ``new_plan_hash=""`` 強制重貼 plan。
        7. ``_compact_and_append_plan``：``_compact_messages`` 壓縮過長對話
           （保留 position 0/1 frozen prefix），plan hash 變了才 append
           ``_format_plan_section``。
        8. ``_append_dynamic_context``：把 CURRENT_SEARCH_PATH、candidate_files、
           PROGRESS/plan step/tools used、``_system_prompt_suffix`` 以 user
           訊息追加（近 8 則去重）。
        9. ``_build_tools``：依 spec.disabled_tools 與 allow_web_search 過濾工具定義。
        10. ``_generate_agent_result``：Langfuse ``agent_think`` span →
            DSPy（若啟用）或 ``llm.generate``；空回應先強制 tool call，再空就
            text-only fallback；最後 span.end。
        11. ``_resolve_plan_advancement``：清掉 ``[STEP_DONE]``、取結構化
            ``action``；有 action 用 ``_advance_plan_from_action``，否則用
            ``_advance_plan_on_step_done``；並把顯示文字從 JSON 信封改成
            answer/rationale。
        12. ``appended``：把 ``result.model_dump()``（OpenAI assistant 格式）
            加進對話；有 nudge 再補一則 user 提醒並 debug ``step_done_blocked``。
        13. ``_agent_turn_update``：無 tool_calls 但有內容 → 設 ``answer`` +
            ``awaiting_verification=True``（送 reflect）；否則走 tool-call 分支，
            兩者都 ``remaining_steps-1``，差別在 answer 分支不帶
            ``input_queue``、``consecutive_empty_turns=0``。

        之後由 ``_route`` 決定：有 tool_calls → ``execute_tool``；有答案 →
        ``reflect``；都沒有 → ``END``。
        """

        # 1. 發狀態列與 debug snapshot
        await self._announce_agent_turn(state)

        # 2. 步數用盡 → 強制 best-effort submit_answer（仍走 reflect）
        early_update = self._best_effort_submit_update(state)
        if early_update is not None:
            return early_update

        # 3-7. 準備本輪對話（queued task / system prompt / prefix / compact / dynamic context）
        messages, system_hash, new_plan_hash = await self._prepare_agent_messages(state)

        # 8. 依 spec 與 web_search 權限過濾工具定義
        tools = self._build_tools(state)

        # 9-12. 呼叫 LLM、正規化結果、組裝 appended
        (
            result,
            action,
            new_plan_index,
            new_step_results,
            new_step_worked,
            nudge,
            appended,
        ) = await self._run_llm_and_advance(state, messages, tools)

        # 13. 依「文字答案 vs tool call」組 state update（兩者都扣一步）
        update = self._agent_turn_update(
            state,
            messages,
            appended,
            result,
            action,
            new_plan_index,
            new_step_results,
            new_step_worked,
            system_hash,
            new_plan_hash,
        )
        return update

    async def _prepare_agent_messages(self, state: AgentState) -> tuple[list[dict], str, str]:
        """Steps 3-7 of ``_call_agent``: build the message list for this turn."""
        # 3. 複製對話，並把 input_queue 最前面任務塞進 trajectory
        messages = list(state.messages)
        self._append_queued_task(state, messages)

        # 4. 組 system prompt + 算 prefix/plan hash
        system_content = self._agent_system_content(state)
        system_hash, current_plan_hash = self._prefix_hashes(state, system_content)

        # 5. 決定是否重建 frozen prefix（第一輪或 system content 改變才重建）
        messages, new_plan_hash = self._rebuild_message_prefix(state, messages, system_content, system_hash)

        # 6. 壓縮過長對話，並在 plan 變更時 append plan section
        messages, new_plan_hash = await self._compact_and_append_plan(state, messages, current_plan_hash, new_plan_hash)

        # 7. 追加本輪動態 context（search path / candidate files / progress / suffix）
        self._append_dynamic_context(state, messages)

        return messages, system_hash, new_plan_hash

    async def _run_llm_and_advance(
        self, state: AgentState, messages: list[dict], tools: list[dict]
    ) -> tuple[Any, Any, int, list[str], bool, str | None, list[dict]]:
        """Steps 9-12 of ``_call_agent``: call the LLM and normalise the result."""
        # 9. 呼叫 LLM（DSPy 或直接 generate；空回應有 retry/fallback）
        result = await self._generate_agent_result(messages, tools)

        # 10. 正規化結果：清 [STEP_DONE]、推進 plan、把信封文字改成可讀答案
        action, new_plan_index, new_step_results, new_step_worked, nudge = self._resolve_plan_advancement(state, result)
        appended = [result.model_dump()]
        if nudge:
            appended.append({"role": "user", "content": nudge})
            self._debug_log("agent_node", {}, {"step_done_blocked": True})

        self._debug_log(
            "agent_node",
            {},
            {
                "content_preview": result.text[:200],
                "tool_calls": [tc.name for tc in result.tool_calls],
                "plan_index": new_plan_index,
            },
        )

        return result, action, new_plan_index, new_step_results, new_step_worked, nudge, appended

    def _route(self, state: AgentState) -> str:
        """Route from the agent node to either tool execution or termination.

        Args:
            state: Current agent state.

        Returns:
            str: Next node name (``"execute_tool"``) or ``END``.
        """
        if state.finished:
            return END
        if state.awaiting_verification:
            return "reflect"
        if state.remaining_steps <= 0:
            return END
        # 連續空轉達閾值 → 強制結束，避免無意義 think 迴圈
        if state.consecutive_empty_turns >= 3:
            return END

        last = state.messages[-1] if state.messages else {}

        # 1. 檢查是否有顯式 tool_calls (JSON 解析後的)
        if last.get("tool_calls"):
            return "execute_tool"

        # 2. 檢查是否有內容（無 tool_calls 的文字 = 最終回答或思考）
        content = last.get("content", "").strip()
        if content:
            if self._looks_like_self_intro(content):
                return END
            # 有文字但無 tool_calls → 是回答，送 reflect 驗證
            return "reflect"

        return END

    @staticmethod
    def _looks_like_self_intro(content: str) -> bool:
        """偵測長篇自介文字，避免進入 execute_tool 觸發 think-reflect 循環。"""
        if len(content) < 50:
            return False
        if re.search(r'\{.*?\}|"name"|"arguments"', content):
            return False
        intro_starters = [
            "為了",
            "首先",
            "我將",
            "我需要",
            "我先",
            "讓我",
            "我是一個",
            "I will",
            "I need to",
            "I am",
            "Let me",
            "First,",
            "作為一個",
            "作為一名",
            "我會從",
        ]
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
        # 節點被停用時直接 END：planner 停用沒有東西可以重新規劃，
        # auto_decompose 停用也不該再把流程推回已停用的節點。
        if not self.spec.is_node_enabled("planner"):
            return END
        # auto_decompose 已跑過但 reflect 拒絕 → agent 看不見 sub-answer 細節，
        # 但如果 decompose 路徑有 sub-questions，允許重新 decompose。
        # 超過 max_auto_decompose 次仍被拒，才直接 END。
        if state.auto_decompose_count >= self.spec.max_auto_decompose and state.reflect_failures >= 1:
            return END
        # 失敗次數達上限，強制結束（避免 think-reflect 無限循環）
        if state.reflect_failures >= self.spec.max_reflect_failures:
            return END
        # 失敗 2 次且已有計畫 → 重新規劃（不一定有用，但比繼續重試好）
        if state.plan and state.reflect_failures >= 2:
            return "planner"
        return "agent"

    def _route_after_planner(self, state: AgentState) -> str:
        """After the planner node: route to auto_decompose if plan requires it, else agent.

        Caps auto_decompose at 2 runs to prevent infinite
        decompose→reflect→planner→decompose loops when the planner cannot
        produce a valid decomposable plan or when reflect rejects the combined
        answer every time.

        Args:
            state: Current agent state.

        Returns:
            str: ``"auto_decompose"`` or ``"agent"``.
        """
        sub_questions = self._extract_sub_questions_from_plan(state)
        if (
            sub_questions
            and self.spec.is_node_enabled("auto_decompose")
            and state.auto_decompose_count < self.spec.max_auto_decompose
        ):
            self._debug_log("route", {}, {"route_after_planner": "auto_decompose", "count": state.auto_decompose_count})
            return "auto_decompose"
        return "agent"

    def _is_trivial_input(self, text: str) -> bool:
        """Whether an input needs no planning/discovery.

        Planning and discovery are geared toward English keyword search over
        the local articles. Greetings, confirmations ("ok"), and meta
        follow-ups (often Chinese, referencing the prior answer) yield no
        searchable English keywords — skip planning for them.

        Args:
            text: The (rewritten) user input.

        Returns:
            bool: True if the input has no extractable search keywords.
        """
        return not self._extract_keywords(text)

    @staticmethod
    def _is_switch_plan(steps: list[str]) -> bool:
        """Whether a plan is purely a base-path switch (not a research task).

        Used only for internal task-bookkeeping (deciding whether to set
        ``task_question``), not to preempt the agent — the agent still performs
        the switch itself via ``set_base_path``. A switch plan contains no
        retrieval steps (no file_search/read_file/etc.); it only confirms and
        switches.

        Args:
            steps: Parsed planner steps.

        Returns:
            bool: True if every step is navigation/switch-related and none is a
            retrieval step.
        """
        if not steps:
            return False
        retrieval_markers = (
            "file_search",
            "retrieve",
            "read_file",
            "list_files",
            "tree",
            "search",
            "find",
            "look",
            "browse",
        )
        for s in steps:
            sl = s.lower()
            if any(m in sl for m in retrieval_markers):
                return False
            is_switch_step = "set_base_path" in sl or "switch" in sl or "base path" in sl or "base directory" in sl
            if not is_switch_step:
                return False
        return True

    @staticmethod
    def _parse_plan(text: str) -> list[str]:
        """Parse LLM's numbered-list output into a list of step strings.

        Robust to reasoning-model output: strips ``<think>`` blocks, and when
        an explicit ``Plan:`` heading is present, only parses the text after
        the last one (dropping the chain-of-thought preamble). Falls back to
        splitting inline ``1. … 2. …`` sequences if no line-based list is
        found.

        Args:
            text: Raw LLM output containing a numbered list.

        Returns:
            list[str]: Extracted steps.
        """
        if not text:
            return []

        # 移除 <think>...</think> 推理區塊（部分 reasoning 模型會包在標籤內）
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        # 若有明確的 "Plan:" 標題，只取最後一個之後的內容，丟掉前面的推理散文
        headings = list(re.finditer(r"(?im)^\s*plan\s*:?\s*$", text))
        if headings:
            text = text[headings[-1].end() :]

        steps: list[str] = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            # "1. step" / "1) step" / "* 1. step" / "* Step 1: step"
            m = re.match(r"^\*?\s*(?:step\s*)?\d+[\.\)]\s*(.*)", line, re.IGNORECASE)
            if m:
                step = m.group(1).strip()
                if step:
                    steps.append(step)
                continue
            # "Sub-question N: step text" (planner sometimes omits the digit prefix)
            m = re.match(r"^Sub-question\s+\d+\s*:\s*(.*)", line, re.IGNORECASE)
            if m:
                steps.append(line)
                continue
            # "- step" / "* step"
            m = re.match(r"^[-*]\s+(.*)", line)
            if m:
                step = m.group(1).strip()
                if step:
                    steps.append(step)

        # Fallback：整段沒有逐行清單時，嘗試切分內嵌的 "1. .. 2. .." 序列。
        # 只有在偵測到「從 1 開始且連續遞增」的編號時才切，避免把 "1847. "
        # 這類年份或其他數字誤判成步驟。
        if not steps:
            matches = list(re.finditer(r"(\d+)[\.\)]\s+", text))
            nums = [int(m.group(1)) for m in matches]
            if nums and nums[0] == 1 and all(b - a == 1 for a, b in zip(nums, nums[1:])):
                for i, m in enumerate(matches):
                    start = m.end()
                    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                    seg = text[start:end].strip()
                    if seg:
                        steps.append(seg)

        return steps

    # endregion
    # region Planning & Discovery

    async def _auto_decompose(self, state: AgentState) -> dict:
        """Run decompose automatically when the plan requires it.

        Extracts sub-questions from the plan, runs decompose (which spawns
        SubAgents), then uses the LLM to combine all sub-answers into a
        final answer and routes directly to reflect — skipping the agent.

        Args:
            state: Current agent state.

        Returns:
            dict: State update with combined answer ready for reflect.
        """
        sub_questions = self._extract_sub_questions_from_plan(state)
        if not sub_questions:
            return {}
        if self.on_status:
            await self.on_status("Executing decompose...")
        from agentic_rag.agent.tools.decompose import decompose

        decompose_result = await decompose(
            questions=json.dumps(sub_questions),
            file_search_path=state.file_search_path,
            on_status=self.on_status,
            allow_web_search=state.allow_web_search,
            max_steps=self.spec.sub_agent_max_steps,
            spec=self.spec,
            candidate_files=list(state.candidate_files or []),
        )
        self._debug_log(
            "auto_decompose_result", {"sub_questions": sub_questions}, {"result": decompose_result.model_dump()}
        )
        evidence_chunks: list[Chunk] = []
        for si, sub in enumerate(decompose_result.results):
            for ei, ev in enumerate(getattr(sub, "evidence", []) or []):
                evidence_chunks.append(
                    Chunk(
                        id=f"sub:{si}:{ei}",
                        content=ev,
                        metadata={"tool": "sub_agent", "question": sub.question},
                        document_id=sub.question,
                    )
                )
        new_index = state.plan_index
        for step in state.plan[state.plan_index :]:
            if not re.match(r"[-*\d]*\.?\s*[Ss]ub-question\s+\d+\s*:", step.strip()):
                break
            new_index += 1
        if self.on_status:
            await self.on_status("Combining sub-answers...")
        combined_answer = await self._combine_decomposed(decompose_result, state.question)
        self._debug_log("auto_decompose_combined", {}, {"combined_answer": combined_answer})
        return {
            "auto_decompose_count": state.auto_decompose_count + 1,
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": "auto_decompose",
                    "name": "decompose",
                    "content": json.dumps(decompose_result.model_dump(), ensure_ascii=False),
                }
            ],
            "answer": combined_answer,
            "awaiting_verification": True,
            "plan_index": new_index,
            "remaining_steps": state.remaining_steps - 1,
            "retrieved_chunks": list(state.retrieved_chunks or []) + evidence_chunks,
        }

    async def _combine_decomposed(self, decompose_result: "DecomposeOutput", question: str) -> str:
        """Combine decomposed sub-answers into a final answer using structured output.

        Args:
            decompose_result: Structured output from the decompose tool.
            question: The original user question.

        Returns:
            str: A combined final answer.
        """
        # Build a clean facts list from structured data
        facts_lines = []
        for i, r in enumerate(decompose_result.results, 1):
            facts_lines.append(f"Sub-question {i}: {r.question}\n  Answer: {r.answer}")
        facts = "\n\n".join(facts_lines)

        prompt = (
            "Combine the sub-answers below into a FINAL answer for the question.\n\n"
            f"Facts:\n{facts}\n\n"
            f"Question: {question}\n\n"
            "CRITICAL RULES:\n"
            "1. Output ONLY the final answer (a name, number, or short phrase).\n"
            "2. Do NOT explain your reasoning. Do NOT repeat the question.\n"
            "3. If a sub-answer says 'not found' or 'not confirmed', "
            "the final answer MUST also say that part is not confirmed.\n"
            "4. Do NOT use your own knowledge to fill in missing facts."
        )
        self._debug_log("combine_prompt", {"question": question}, {"facts": facts[:500], "prompt_len": len(prompt)})

        # Try structured output with retries
        for attempt in range(3):
            result = await self.llm.generate_structured([{"role": "user", "content": prompt}], schema=CombinedAnswer)
            if result is not None and result.answer:
                self._debug_log("combine_result", {}, {"result": f"structured: {result.answer}"})
                return result.answer

        # Fallback: plain text extraction
        result = await self.llm.generate([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=200)
        raw = result.text.strip()
        answer = raw.split("\n")[0].strip()
        answer = answer.strip("*").strip('"').strip("'").strip(".")
        for prefix in ["Answer: ", "answer: ", "The answer is ", "the answer is "]:
            if answer.lower().startswith(prefix.lower()):
                answer = answer[len(prefix) :]
        if answer and len(answer) < 200:
            self._debug_log("combine_result", {}, {"result": f"fallback: {answer}"})
            return answer
        return "Unable to determine the answer."

    def _advance_plan_on_step_done(self, state: AgentState, content: str, had_tool: bool):
        """Validate a `[STEP_DONE]` signal and advance the plan.

        The step only advances when the current step actually involved a tool
        action (``current_step_worked`` OR ``had_tool``), preventing the agent
        from faking step completion with a bare text guess. On a valid advance
        the step's concise result is captured into ``step_results`` (mirroring
        the Executor's accumulated history). On a blocked (fake) completion a
        nudge message is returned instead.

        Args:
            state: Current agent state.
            content: Raw agent text (may contain ``[STEP_DONE]``).
            had_tool: Whether this turn issued a tool call.

        Returns:
            tuple: (new_plan_index, new_step_results, new_step_worked, nudge_or_None)
        """
        new_step_worked = state.current_step_worked or had_tool
        new_plan_index = state.plan_index
        new_step_results = state.step_results
        nudge = None
        if "[STEP_DONE]" in content and state.plan and state.plan_index < len(state.plan):
            if new_step_worked:
                completed = content.replace("[STEP_DONE]", "").strip()
                capped = completed[:200]
                new_step_results = list(state.step_results)
                while len(new_step_results) <= state.plan_index:
                    new_step_results.append("")
                new_step_results[state.plan_index] = capped
                new_plan_index = min(state.plan_index + 1, len(state.plan))
                new_step_worked = False
            else:
                nudge = (
                    "You marked [STEP_DONE] but performed no tool action for the current "
                    "step — actually complete it (search/read/compute) before advancing."
                )
        return new_plan_index, new_step_results, new_step_worked, nudge

    @staticmethod
    def _expected_keyword(step: str) -> str | None:
        """Extract the expected search entity from a plan step.

        The planner embeds a quoted keyword in each search step (e.g.
        ``file_search "James A. Garfield mother"``). Return that quoted substring
        (without quotes) so advancement can be verified against ACTUAL tool calls
        rather than the model-claimed ``done`` flag. Returns ``None`` when the step
        has no quoted keyword (e.g. a pure reasoning/"combine" step).

        Args:
            step: The plan step.

        Returns:
            The expected keyword or None.
        """
        if not step:
            return None
        m = re.search(r'"([^"]+)"', step)
        if m:
            return m.group(1).strip().lower()
        return None

    @staticmethod
    def _keyword_match_tokens(keyword: str) -> list[str]:
        """Significant tokens used to verify a tool call actually targeted ``keyword``.

        We match on the distinctive surname/entity words (length >= 4) so minor
        rephrasing by the model (e.g. searching "Garfield mother" for a step that
        says "James A. Garfield mother") still counts as covering the step.
        """
        stop = {
            "mother",
            "wife",
            "maiden",
            "name",
            "first",
            "second",
            "the",
            "of",
            "united",
            "states",
            "president",
            "assassinated",
            "lady",
            "full",
        }
        toks = [w for w in re.findall(r"[a-z0-9]+", keyword.lower()) if len(w) >= 4 and w not in stop]
        # 最長（通常為姓氏）優先，確保比對到具區分度的實體
        return sorted(toks, key=len, reverse=True)

    def _advance_plan_from_action(self, state: AgentState, action: dict, tool_calls: list[dict] | None = None) -> tuple:
        """Advance the plan based on the structured agent-action envelope.

        Replaces the fragile ``[STEP_DONE]`` prose token. Critically, advancement of a
        tool-requiring step is gated on OBSERVED tool activity that actually matches the
        step's expected keyword — NOT merely on the model-claimed ``done`` flag. This
        prevents a weak model from jumping ``plan_index`` past required search steps
        (e.g. marking "Garfield's mother" done after only reading Harriet Lane).

        Pure-reasoning steps (no tool verb, no quoted keyword) advance on ``done: true``
        with ``tool: null`` (e.g. "combine"). ``stage == "answer"`` / ``"blocked"`` never
        advance here.

        Args:
            state: Current agent state.
            action: Action dict with stage, tool, args, done, answer, rationale fields.
            tool_calls: Tool calls emitted this turn (to verify actual activity).

        Returns:
            tuple: (new_plan_index, new_step_results, new_step_worked, nudge_or_None)
        """

        # 初始化：保留 current_step_worked，若 action 帶了 tool 就設為 True；plan_index、step_results、nudge 預設不變。
        new_step_worked = state.current_step_worked or bool(action.get("tool"))
        new_plan_index = state.plan_index
        new_step_results = state.step_results
        nudge = None

        #  不推進的早退情況：
        # - stage == "answer" 或 "blocked" → 直接回傳，不推進（答案/阻塞階段由其他流程處理）。
        # - action.done 為假、或沒有 plan、或 plan_index 已超出 plan 長度 → 直接回傳。
        stage = str(action.get("stage", "step")).lower()
        if stage == "answer" or stage == "blocked":
            return new_plan_index, new_step_results, new_step_worked, nudge

        if not (action.get("done") and state.plan and state.plan_index < len(state.plan)):
            return new_plan_index, new_step_results, new_step_worked, nudge

        #   取得當前步驟與關鍵字：
        # - step = state.plan[state.plan_index]
        # - keyword = _expected_keyword(step)（從 plan 步驟中引號內的搜尋關鍵字，如 "James A. Garfield mother")
        # - requires_tool = _step_requires_tool(step)（步驟文字含 search/read/list 等動詞 → 需要工具）
        step = state.plan[state.plan_index]
        keyword = self._expected_keyword(step)
        requires_tool = self._step_requires_tool(step)

        # 防假完成檢查（requires_tool 且 keyword 都有時）：
        # - 收集本回合 + 整段對話歷史中所有 tool_calls 的 arguments，拼成 arg_blob。
        # - 用 _keyword_match_tokens(keyword) 取得顯著詞（長度≥4 且非停用詞），檢查任一 token 是否出現在 arg_blob。
        # - 若沒有匹配 → 設定 nudge 提醒「你標記完成，但沒工具呼叫真正針對該關鍵字」，不推進 plan_index。
        # - 這是為了防止弱模型跳步（例：只讀了 Harriet Lane 就標記 "Garfield's mother" 完成）
        if requires_tool and keyword:
            # 必須有「真正對應該步驟關鍵字」的工具呼叫，才推進；否則視為未完成的假完成。
            # 弱模型常把「搜尋」與「標記 done」拆在不同回合：本回合可能只說 done:true
            # 而沒有帶關鍵字的工具呼叫。因此比對範圍包含「整段對話歷程中曾出現過的
            # 工具呼叫參數」，而非只看本回合——仍屬可觀測的遙測判斷，不依賴模型宣稱。
            calls = list(tool_calls or [])
            for m in state.messages:
                for tc in m.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        calls.append(tc)
            arg_blob = " ".join(
                str(tc.get("function", {}).get("arguments", "")).lower() for tc in calls if isinstance(tc, dict)
            )
            match_tokens = self._keyword_match_tokens(keyword)
            matched = bool(arg_blob) and any(tok in arg_blob for tok in match_tokens)
            if not matched:
                nudge = (
                    f"You marked the current step done, but no tool call in the conversation "
                    f"actually targeted the step's required keyword (expected something like "
                    f'"{keyword}"). Perform the search/read for that keyword before advancing. '
                    f"Do NOT skip steps."
                )
                return new_plan_index, new_step_results, new_step_worked, nudge

        # 真正推進（通過檢查或為純推理步驟）：
        # - 取 action.rationale 作該步驟的完成摘要（截斷 200 字），寫入 step_results[plan_index]。
        # - plan_index += 1（上限 len(plan)）。
        # - new_step_worked = False（下步重新計數）。
        completed = ""
        rationale = action.get("rationale")
        if isinstance(rationale, str):
            completed = rationale
        completed = completed[:200]
        new_step_results = list(state.step_results)
        while len(new_step_results) <= state.plan_index:
            new_step_results.append("")
        new_step_results[state.plan_index] = completed
        new_plan_index = min(state.plan_index + 1, len(state.plan))

        new_step_worked = False

        return new_plan_index, new_step_results, new_step_worked, nudge

    # endregion
    # region Reflection & Verification

    @staticmethod
    def _last_tool_was(state: AgentState, name: str) -> bool:
        """Check whether the last message contains a ``tool_call`` with the given name.

        Args:
            state: Agent state to inspect.
            name: Tool name to match.

        Returns:
            bool: True if the last message has a matching tool call.
        """
        for tc in state.messages[-1].get("tool_calls", []) if state.messages else []:
            if isinstance(tc, dict):
                tc_name = tc.get("function", {}).get("name") if "function" in tc else tc.get("name")
            else:
                tc_name = getattr(tc, "name", None)
            if tc_name == name:
                return True
        return False

    _TOOL_VERBS = ("search", "read", "list", "retrieve", "browse", "fetch", "lookup", "file_search", "web_search")

    @staticmethod
    def _step_requires_tool(step: str) -> bool:
        """Heuristically decide whether a plan step still needs a data-retrieval tool.

        Reasoning-only steps (e.g. "combine the names", "calculate", "call submit_answer")
        do not require a tool and should not block submit_answer. Steps that ask to search,
        read, list, or otherwise fetch data do require a tool.
        """
        text = (step or "").lower()
        if "submit_answer" in text or "submit" in text:
            return False
        return any(verb in text for verb in AgentGraph._TOOL_VERBS)

    @staticmethod
    def _build_tool_status(name: str, arguments: dict) -> str:
        """
        Build a status message for a tool call.

        Args:
            name: Tool name
            arguments: Tool arguments

        Returns:
            Status message
        """
        LABELS = {
            "retrieve": "Searching knowledge base",
            "file_search": "Searching files",
            "read_file": "Reading",
            "list_files": "Listing",
            "tree": "Viewing directory tree",
            "calculator": "Calculating",
            "web_search": "Searching web",
            "ask_user": "Asking you",
            "submit_answer": "Preparing answer",
            "set_base_path": "Switching to",
            "get_base_path": "Getting base path",
            "add_to_queue": "Adding to queue",
            "markitdown": "Converting",
        }

        KEY_MAP = {
            "retrieve": "query",
            "file_search": "pattern",
            "read_file": "path",
            "list_files": "directory",
            "tree": "directory",
            "calculator": "expression",
            "web_search": "query",
            "set_base_path": "path",
            "ask_user": "question",
            "add_to_queue": "task",
            "markitdown": "path",
        }

        label = LABELS.get(name, f"Executing {name}")
        key = KEY_MAP.get(name)
        postfix = "..."
        if key and key in arguments:
            detail = str(arguments[key])
            if len(detail) > 80:
                detail = detail[:77] + postfix
            line_range = ""
            if name == "read_file":
                off = arguments.get("offset", 0)
                ml = arguments.get("max_lines", 30)
                line_range = f" (lines {off + 1}-{off + ml})"
            return f"{label}: {detail}{line_range}{postfix}"
        return f"{label}{postfix}"

    @staticmethod
    def _format_search_result_summary(output: str) -> str:
        lines = output.split("\n")
        match_lines = []
        for line in lines:
            if re.match(r"^.+:\d+:", line):
                match_lines.append(line)
        if not match_lines:
            return ""

        show = match_lines[:5]
        if len(match_lines) > 5:
            show.append(f"  ... +{len(match_lines) - 5} more")
        return "\n".join(show)

    # endregion
    # region Tool Execution

    def _compute_plan_done(self, state: AgentState, answer: str):
        """Compute whether the plan is done for a submit_answer attempt.

        Returns (plan_done, remaining, missing_steps).
        """
        # _compute_plan_done 是在 submit_answer 工具嘗試提交答案時，判斷「計畫是否已真正完成」 的守門函式，
        # 回傳 (plan_done, remaining, missing_steps) 三元組，用來決定是否接受答案或阻止提交（要求補做步驟）
        plan_len = len(state.plan)
        remaining = state.plan[state.plan_index + 1 :] if state.plan else []
        still_needs_tools = any(self._step_requires_tool(s) for s in remaining)
        missing_steps = []
        for i, stp in enumerate(state.plan):
            # 最後一步若是 submit 步驟（含 submit），跳過
            if i == plan_len - 1 and self._step_requires_tool(stp):
                if "submit" in stp.lower():
                    continue
            # 任何需要工具的步驟，若 step_results[i] 為空 → 視為缺漏
            if self._step_requires_tool(stp) and (
                i >= len(state.step_results) or not (state.step_results[i] or "").strip()
            ):
                missing_steps.append(stp)
        plan_done = (plan_len == 0) or (not still_needs_tools and not missing_steps)
        # 路徑切換類答案不應被「計畫未完成」擋下
        if (
            "set_base_path" in str(answer).lower()
            or "base search path" in str(answer).lower()
            or "切換" in (state.question or "")
            or "switch" in (state.question or "").lower()
        ):
            plan_done = True
        return plan_done, remaining, missing_steps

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

    # endregion

    # region Query Helpers
    @staticmethod
    def _adjust_max_steps(question: str, max_steps: int) -> int:
        """依問題複雜度動態調整 agent 步數上限。

        多跳題（含 ``and`` 或較長敘述）容易在預設步數內查不完，這裡把上限
        從 ``<50`` 提升到 ``50``，避免中途耗盡而強制交卷。
        """
        if max_steps < 50 and (" and " in (question or "").lower() or len(question or "") > 120):
            return 50
        return max_steps

    def _vague_query_response(
        self, question: str, max_steps: int, allow_web_search: bool, file_search_path: str | None
    ) -> AgentState | None:
        """偵測空泛追問並直接回覆提示，避免進入 agent loop 空轉。

        判斷條件：非問候語、沒有任何 content word、沒有數字、長度 <= 40。
        命中時回傳一個已 ``finished=True`` 的 ``AgentState``；否則回傳 ``None``。
        """
        stripped = (question or "").strip()
        greetings = {"hi", "hello", "hey", "你好", "哈囉", "嗨", "哈嘍"}
        is_vague = (
            stripped
            and stripped.lower() not in greetings
            and not content_words(stripped)
            and not any(ch.isdigit() for ch in stripped)
            and len(stripped) <= 40
        )
        if not is_vague:
            return None

        hint = "請提供更具體的查詢（例如要查的實體、檔案或問題），我才能繼續搜尋。"
        return AgentState(
            question=question,
            answer=hint,
            finished=True,
            remaining_steps=max_steps,
            max_steps=max_steps,
            allow_web_search=allow_web_search,
            file_search_path=file_search_path,
            consecutive_empty_turns=0,
        )

    async def _load_checkpoint_state(self, config: dict) -> tuple[Any, Any]:
        """嘗試從 LangGraph checkpointer 載入上一輪狀態。

        回傳 ``(snapshot, resume_values)``；任何例外都視為沒有可恢復狀態，
        兩者皆回傳 ``None``，讓 query 走全新狀態路徑。
        """
        try:
            snapshot = await self._graph.aget_state(config)
            resume = snapshot and snapshot.values
            if resume:
                self._debug_log(
                    "query", {"action": "state_resumed"}, {"current_path": snapshot.values.get("file_search_path")}
                )
            return snapshot, resume
        except Exception:
            return None, None

    def _history_and_task_question(self, snapshot: Any) -> tuple[str, str | None]:
        """從 checkpoint snapshot 取出近期對話歷史與原始任務問題。

        僅在 snapshot 存在且 ``values`` 內有 ``messages`` 時才視為有效恢復；
        否則回傳空歷史與 ``None``，避免殘缺狀態污染新問題。
        """
        if not snapshot:
            return "", None
        values = snapshot.values or {}
        if "messages" not in values:
            return "", None
        history_text = self._format_history(values.get("messages", [])[-5:])
        return history_text, values.get("task_question")

    async def _prepare_question(
        self,
        question: str,
        task_question: str | None,
        history_text: str,
        file_search_path: str | None,
        initial_context: str | None,
    ) -> tuple[str, str, str | None]:
        """準備送進 planner 的 ``question`` / ``rewritten`` / ``task_question``。

        依序處理：
        1. 任務切換偵測：新問題與原任務重疊度低時重置 ``task_question``。
        2. 追問錨定：短追問自動帶回原任務，避免 planner 對模糊輸入迷路。
        3. 問題改寫：啟用時呼叫 ``rewrite_question``，並支援 verify callback。
        4. ``initial_context``（eval 模式）包裝進 rewritten。
        5. ``on_rewrite`` callback 輸出（eval/initial_context 模式會跳過）。

        回傳 ``(question, rewritten, task_question)``，其中 ``question`` 可能已被追問錨定改寫。

        Args:
            question: The original question.
            task_question: The task question.
            history_text: The history text.
            file_search_path: The file search path.
            initial_context: The initial context.

        Returns:
            A tuple containing the question, rewritten question, and task question.
        """
        # 任務切換：新問題與原任務重疊度低時，重置 task_question，
        # 避免舊任務污染新問題的搜尋。
        if task_question and self._is_new_task(question, task_question):
            task_question = question

        # 追問錨定：短追問（如「應該找得到答案」）自動帶回原任務。
        if task_question and looks_like_followup(question) and task_question.strip() != question.strip():
            question = f"{task_question}\nFollow-up: {question}"

        did_rewrite = False
        if self.spec.rewrite_enabled:
            if self.on_status:
                await self.on_status("Rewriting question...")

            # 每一輪都重新改寫當前輸入（不再沿用 checkpoint 裡舊的 rewritten_question）。
            # current_path 一併傳入，讓 rewrite 知道 agent 已經在該路徑。
            did_rewrite = True

            async def _on_rewrite_verify(msg: str) -> None:
                if self.on_status:
                    await self.on_status(msg)
                self._debug_log("rewrite", {"action": "verify"}, {"detail": msg})

            rewritten = await rewrite_question(
                question,
                history=history_text,
                llm=self.llm,
                current_path=file_search_path,
                task_question=task_question,
                verify_mode=self.spec.rewrite_verify,
                verify_retries=self.spec.rewrite_verify_retries,
                on_verify=_on_rewrite_verify,
            )
        else:
            # rewrite 停用：原問題直接進 planner，不呼叫 LLM 也不發 status。
            rewritten = question

        if not task_question:
            task_question = question

        if initial_context:
            rewritten = (
                f"Here are the relevant Wikipedia articles:\n\n{initial_context}\n\n"
                f"Based on the articles above, answer: {rewritten}"
            )

        # 把改寫後的問題透過 on_rewrite callback 輸出；initial_context 模式（eval）
        # 的 rewritten 含整份文章，不適合印到 chatlog，故跳過。
        if self.on_rewrite and did_rewrite and not initial_context and rewritten and rewritten != question:
            await self.on_rewrite(rewritten)

        return question, rewritten, task_question

    def _resume_update_data(
        self,
        question: str,
        rewritten: str,
        task_question: str | None,
        max_steps: int,
        allow_web_search: bool,
        file_search_path: str | None,
        snapshot: Any,
    ) -> dict:
        """建立「沿用 checkpoint」的新一輪初始 state update。

        保留既有 ``messages`` 並追加本輪 user message，同時重置 plan / chunks /
        reflect 計數等易殘留欄位，讓 planner 從 START 重新 discover + 規劃。

        Args:
            question: The original question.
            rewritten: The rewritten question.
            task_question: The task question.
            max_steps: The maximum number of steps.
            allow_web_search: Whether to allow web search.
            file_search_path: The file search path.
            snapshot: The snapshot.

        Returns:
            A dictionary containing the update data.
        """
        existing_messages = snapshot.values.get("messages", []) if snapshot else []
        update_data = {
            "question": question,
            "rewritten_question": rewritten,
            "task_question": task_question,
            "answer": "",
            "finished": False,
            "remaining_steps": max_steps,
            "max_steps": max_steps,
            "retrieved_chunks": [],
            "auto_decompose_count": 0,
            "consecutive_empty_turns": 0,
            "messages": existing_messages + [{"role": "user", "content": question}],
            "plan": [],
            "plan_index": 0,
            "step_results": [],
            "current_step_worked": False,
            "reflect_failures": 0,  # 重置失敗次數，避免 carry over 到下一輪
            "consecutive_premature_submits": 0,
            "candidate_files": [],  # 清空候選檔案，強制 discover 針對新問題重跑
            "allow_web_search": allow_web_search,
            "path_confirmed_for": None,  # 新 user message 清除之前的路徑確認
            "blocked_base_path": None,  # 同時清除 blocked 路徑
        }
        if file_search_path is not None:
            update_data["file_search_path"] = file_search_path
        return update_data

    def _initial_state_data(
        self,
        question: str,
        rewritten: str,
        task_question: str | None,
        max_steps: int,
        allow_web_search: bool,
        file_search_path: str | None,
    ) -> dict:
        """建立全新對話的初始 ``AgentState``（model_dump 成 dict）。"""
        state_data = {
            "question": question,
            "rewritten_question": rewritten,
            "task_question": task_question,
            "allow_web_search": allow_web_search,
            "remaining_steps": max_steps,
            "max_steps": max_steps,
            "retrieved_chunks": [],
            "auto_decompose_count": 0,
            "consecutive_empty_turns": 0,
        }
        if file_search_path is not None:
            state_data["file_search_path"] = file_search_path
        return AgentState(**state_data).model_dump()

    async def _finalize_state(self, state: AgentState, question: str) -> AgentState:
        """從 graph 輸出整理最終 ``AgentState.answer`` 並做二次驗證。

        步驟：
        1. 若 ``state.answer`` 為空，從最後一則 assistant 訊息回填。
        2. ``_extract_answer_text`` 去除 ``submit_answer(...)`` 殘留語法。
        3. 仍為空時嘗試用 ``raw_answer`` 再抽一次；都失敗則放 placeholder。
        4. 非 placeholder 且未 finished 時呼叫 ``_verify_and_route`` 強制驗證。
        """
        raw_answer = state.answer
        if not state.answer and state.messages:
            for msg in reversed(state.messages):
                if msg.get("role") == "assistant" and msg.get("content"):
                    state.answer = msg["content"]
                    break

        state.answer = self._extract_answer_text(state.answer)

        placeholder = False
        if not state.answer:
            fallback = self._extract_answer_text(raw_answer or "")
            if fallback:
                state.answer = fallback
            else:
                placeholder = True
                state.answer = (
                    "No answer was produced. The agent did not reach a concrete answer "
                    "within the available steps — see the trace above for where it stalled."
                )

        # 二次驗證：agent 提早結束但答案不充分時，強制再跑一次驗證
        if state.answer and not state.finished and not placeholder:
            result = await self._verify_and_route(state, state.answer, question)
            if result.get("finished"):
                state.answer = result.get("answer", state.answer)
                state.finished = True

        return state

    # endregion
    # region Query Entry
    async def query(
        self,
        question: str,
        thread_id: str = "default",
        allow_web_search: bool = True,
        file_search_path: str | None = None,
        initial_context: str | None = None,
        system_prompt_suffix: str | None = None,
        max_steps: int = 40,
    ) -> AgentState:
        """Execute a full agentic RAG query loop.

        這是整個 agent 的入口：把一次使用者問題跑完整個 LangGraph 狀態機。
        內部已拆成多個 helper（見 ``Query Helpers`` region），主流程只負責 orchestrate：

        1. ``_adjust_max_steps`` / ``_vague_query_response``：步數預算與空泛追問短路。
        2. ``_load_checkpoint_state`` / ``_history_and_task_question``：嘗試恢復 checkpoint。
        3. ``_prepare_question``：任務切換偵測、追問錨定、rewrite、initial_context 包裝。
        4. ``_resume_update_data`` / ``_initial_state_data``：組出 LangGraph 初始輸入。
        5. ``self._graph.ainvoke``：執行 planner → (auto_decompose | agent ⇄ execute_tool) → reflect。
        6. ``_finalize_state``：抽取最終 answer、placeholder fallback、二次驗證。
        7. trace end + strip answer，回傳 ``AgentState``。

        Args:
            question: The user's input question.
            thread_id: Unique identifier for the conversation thread.
            allow_web_search: Whether the agent is permitted to use the web_search tool.
            file_search_path: Optional base path override for file tools.
            initial_context: Optional extra context injected into the user message before the question.
            system_prompt_suffix: Optional text appended to the system prompt (not affected by question rewriting).
            max_steps: Maximum agent iterations before the loop is forced to stop.

        Returns:
            AgentState: The final state of the agent after completion or exhaustion.
        """
        self._system_prompt_suffix = system_prompt_suffix

        # === 資料流總覽 (query) ===
        # 1. 載入/恢復 checkpoint state (messages, task_question, file_search_path)
        # 2. rewrite 問題 (含追問錨定/任務切換偵測)
        # 3. planner 產生計畫 + discover 候選檔案
        # 4. agent ⇄ execute_tool 迴圈 (ReAct)
        # 5. reflect 驗證 → finished 或注入 feedback 重試
        # 6. 後處理：提取 answer、二次驗證、回傳 AgentState

        # 多跳題動態步數預算 + 空泛追問防護（細節在 Query Helpers）
        max_steps = self._adjust_max_steps(question, max_steps)
        vague_state = self._vague_query_response(
            question=question, max_steps=max_steps, allow_web_search=allow_web_search, file_search_path=file_search_path
        )
        if vague_state is not None:
            return vague_state

        metadata = {
            "thread_id": thread_id,
            "allow_web_search": allow_web_search,
            "file_search_path": file_search_path,
            "initial_context": bool(initial_context),
            "system_prompt_suffix": bool(system_prompt_suffix),
        }
        self._current_trace = self._tracer.start_trace("agent_query", input=question, metadata=metadata)

        try:
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": self._recursion_limit(max_steps)}

            # 1. 狀態恢復：嘗試從 checkpointer 中恢復之前的對話狀態
            snapshot, resume = await self._load_checkpoint_state(config)

            # 2. 改寫問題：優化檢索效果（追問錨定 / 任務切換 / rewrite / initial_context）
            history_text, task_question = self._history_and_task_question(snapshot)
            question, rewritten, task_question = await self._prepare_question(
                question=question,
                task_question=task_question,
                history_text=history_text,
                file_search_path=file_search_path,
                initial_context=initial_context,
            )

            # 3. 初始狀態：依是否有 checkpoint 決定 resume update 或全新 AgentState
            update_data = None
            if resume:
                # 新問題：以完整輸入從進入點（planner，內含 discover）重新啟動，
                # 傳入非 None 輸入 → LangGraph 會合併既有 checkpoint 狀態後從 START 重跑，
                # 因此 planner（內含 discover）會在每一輪重新執行。
                update_data = self._resume_update_data(
                    question=question,
                    rewritten=rewritten,
                    task_question=task_question,
                    max_steps=max_steps,
                    allow_web_search=allow_web_search,
                    file_search_path=file_search_path,
                    snapshot=snapshot,
                )
                initial = update_data
            else:
                initial = self._initial_state_data(
                    question=question,
                    rewritten=rewritten,
                    task_question=task_question,
                    max_steps=max_steps,
                    allow_web_search=allow_web_search,
                    file_search_path=file_search_path,
                )

            # 4. 執行圖任務：啟動 LangGraph 狀態機執行 agent → tool → reflect 循環
            try:
                final = await self._graph.ainvoke(initial, config)
            except asyncio.CancelledError:
                # 取消時重新保存乾淨的 state，確保下一輪能正確恢復上下文
                if resume:
                    await self._graph.aupdate_state(config, update_data)
                raise

            state = AgentState(**final)
            # 5. 後處理：提取 answer、placeholder fallback、二次驗證
            state = await self._finalize_state(state, question)

            if self._current_trace:
                self._current_trace.end(output=state.answer)
            await self._tracer.ashutdown()

            # 清理：移除答案中殘留的特殊標籤或工具格式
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
        m = re.search(r"submit_answer\s*:\s*answer\s*=\s*(.*)", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # 3. 如果答案包含 raw tool call 語法（<|tool_call|> 或 {"tool_call"），表示 agent 未完成，回退為空
        if re.search(r'<\|tool_call\||\{\s*"tool_call"', text):
            return ""
        return text

    # endregion
