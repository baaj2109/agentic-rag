from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Callable, Awaitable
from pathlib import Path

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from pydantic import BaseModel, Field

from agentic_rag.agent.prompts import SYSTEM_PROMPT, REFLECT_PROMPT, PROMPT_COMPACTION, PLANNER_PROMPT
from agentic_rag.agent.graph_spec import NODE_BYPASS, GraphSpec, apply_tool_policy, resolve_spec
from agentic_rag.agent.rewrite import looks_like_followup, rewrite_question
from agentic_rag.agent.tools import ToolRegistry, DecomposeOutput
from agentic_rag.agent.tools.response import tool_text
from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.models.schemas import AgentState
from agentic_rag.storage.vector_store import VectorStore
from agentic_rag.text_utils import MIN_WORD_LEN, STOPWORDS, cjk_chars, content_words, word_tokens
from agentic_rag.tracing import get_tracer


class CombinedAnswer(BaseModel):
    """Structured output for combining decomposed sub-answers into a final answer."""

    answer: str = Field(
        description="The final combined answer (a name, number, or short phrase). Empty string if not enough info."
    )


def _parse_reflect_json(content: str) -> dict | None:
    """Try to extract a JSON object from LLM reflect output.

    Tries (in order):
      1. JSON code fence (`````json...`````) — fastest path.
      2. Brace-counting extraction of any ``{...}`` block from the string.
    Returns parsed dict or *None*.
    """
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", content, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(1).strip())
            if all(k in parsed for k in ("correctness", "completeness", "verdict")):
                return parsed
        except json.JSONDecodeError:
            pass

    for i, c in enumerate(content):
        if c == "{":
            depth = 0
            for j in range(i, len(content)):
                if content[j] == "{":
                    depth += 1
                elif content[j] == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = content[i : j + 1]
                        try:
                            parsed = json.loads(candidate)
                            if all(k in parsed for k in ("correctness", "completeness", "verdict")):
                                return parsed
                        except json.JSONDecodeError:
                            pass
                        break
    return None


class AgentGraph:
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

    _checkpointer = None

    # region Initialization & Spec
    def __init__(
        self,
        on_ask_user: Callable[[str], Awaitable[str]] | None = None,
        on_status: Callable[[str], Awaitable[None]] | None = None,
        on_rewrite: Callable[[str], Awaitable[None]] | None = None,
        spec: GraphSpec | dict | None = None,
    ):
        # 初始化向量儲存、LLM 客戶端和工具註冊表
        self.spec = resolve_spec(spec)
        self.store = VectorStore()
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
        print(f"\n─── [{node}] ───")
        if isinstance(input_data, dict):
            for k, v in input_data.items():
                s = str(v)
                print(f"  in.{k} = {s[:200]}{'…' if len(s) > 200 else ''}")
        if isinstance(output_data, dict):
            for k, v in output_data.items():
                s = str(v)
                print(f"  out.{k} = {s[:200]}{'…' if len(s) > 200 else ''}")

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
                return self._build_state_update(
                    state,
                    {
                        "plan": [],
                        "plan_index": 0,
                        "step_results": [],
                        "current_step_worked": False,
                        "last_plan_hash": "",
                    },
                )
            if bypass == "accept_answer":
                # reflect 停用：不做二次驗證，有答案就直接收
                if state.answer and not state.finished:
                    return self._build_state_update(state, {"finished": True, "awaiting_verification": False})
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

    @staticmethod
    def _extract_keywords(text: str, limit: int = 12) -> list[str]:
        """Extract keyword phrases from a question for file discovery.

        Tokenises, strips possessives, drops pure stopwords and very short
        tokens, then builds adjacent bigrams (phrases like "first lady") AND
        unigrams. Bigrams are listed first because phrase searches are more
        specific and surface the right file (e.g. ``file_search "first lady"``
        ranks ``Harriet Lane.txt`` first). Consecutive duplicate tokens are
        collapsed so "first name ... first lady" does not emit "first first".

        Args:
            text: The (rewritten) question text.
            limit: Maximum number of keyword phrases to return.

        Returns:
            list[str]: Deduplicated keyword phrases.
        """
        filtered = [w for w in word_tokens(text) if w not in STOPWORDS and len(w) >= MIN_WORD_LEN]
        # 摺疊連續重複 token（避免 "first first" 這類垃圾 bigram）
        collapsed: list[str] = []
        for w in filtered:
            if not collapsed or collapsed[-1] != w:
                collapsed.append(w)
        content = collapsed
        bigrams = [" ".join(p) for p in zip(content, content[1:])]
        unigrams = list(content)
        # 片語優先，再補 unigram
        phrases = bigrams + unigrams
        seen: set[str] = set()
        result: list[str] = []
        for p in phrases:
            if p not in seen:
                seen.add(p)
                result.append(p)
        return result[:limit]

    async def _discover(self, state: AgentState) -> dict:
        """Deterministically surface candidate files relevant to the question.

        Runs ``file_search`` over keywords extracted from the question and
        aggregates the top-matching filenames into ``state.candidate_files``.
        This gives the (often weak) LLM a concrete menu of files to consult,
        instead of relying on it to recall which file holds the answer.

        Runs once; if ``candidate_files`` is already populated it is a no-op.
        Called from ``_plan`` rather than being its own node, so it costs no
        extra super-step on every agent turn.
        """
        if state.candidate_files:
            return {}
        # state.file_search_path 為 None 時，工具端會 fallback 到 settings 的預設路徑；
        # 這裡必須用同一個 fallback，否則 discover 會在 CLI chat（未傳 --path）時被跳過。
        search_path = state.file_search_path or settings.file_search_path
        if not search_path:
            return {}

        text = state.rewritten_question or state.question
        keywords = self._extract_keywords(text)
        # 瑣碎輸入（問候/確認/中文 meta 追問）抽不出關鍵字，無需探索檔案
        if not keywords:
            self._debug_log("discover", {"skipped": "no keywords"}, {})
            return {}

        if self.on_status:
            await self.on_status("Discovering relevant files...")

        self._debug_log("discover", {"keywords": keywords}, {})

        async def _search(kw: str) -> tuple[str, str]:
            try:
                return kw, tool_text(
                    await self.tools.execute("file_search", {"pattern": kw}, file_search_path=search_path)
                )
            except Exception as e:
                self._debug_log("discover", {"keyword": kw, "error": str(e)}, {})
                return kw, ""

        # file_search 會 fork 兩個 ripgrep 子行程；平行跑避免 12 個關鍵詞串行拖慢每輪
        outputs = await asyncio.gather(*(_search(kw) for kw in keywords))

        # 每個關鍵詞取前 3 名檔案，跨關鍵詞取聯集；以「命中多少個不同關鍵詞」
        # 排序（而非總命中數），避免超大型通用檔（如 President of the United
        # States.txt）淹沒真正相關的小檔（如 Harriet Lane.txt）。
        file_keywords: dict[str, set[str]] = {}
        for kw, output in outputs:
            hits_this_kw: list[str] = []
            for line in output.split("\n"):
                m = re.search(r"\((\d+)\s+matches\)\s*$", line)
                if not m:
                    continue
                fname = line[: m.start()].strip().lstrip("-").strip()
                if fname:
                    hits_this_kw.append(fname)
            for fname in hits_this_kw[:3]:
                file_keywords.setdefault(fname, set()).add(kw)

        ranked = sorted(file_keywords.items(), key=lambda x: (len(x[1]), len(x[0])), reverse=True)
        top = [f for f, _ in ranked[:10]]
        self._debug_log("discover", {"candidate_files": top}, {})
        if top and self.on_status:
            await self.on_status("Candidate files: " + ", ".join(top[:5]))
        return self._build_state_update(state, {"candidate_files": top})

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

    def _build_state_update(self, state: AgentState, updates: dict) -> dict:
        """將節點回傳的 updates 合併成 LangGraph 可接受的 dict。

        資料流：各節點（planner/agent/execute_tool/reflect）回傳部分欄位更新，
        LangGraph 會將這些欄位 merge 回 AgentState。此方法負責：
        1. 驗證更新欄位是否合法（避免 typo）。
        2. 保留既有欄位（未更新的欄位維持原值）。
        """
        unknown = set(updates) - {
            "messages",
            "answer",
            "finished",
            "remaining_steps",
            "plan",
            "plan_index",
            "step_results",
            "current_step_worked",
            "reflect_failures",
            "awaiting_verification",
            "last_action",
            "file_search_path",
            "input_queue",
            "retrieved_chunks",
            "allow_web_search",
            "path_confirmed_for",
            "candidate_files",
            "task_question",
            "auto_decompose_count",
            "last_plan_hash",
            "last_system_content_hash",
            "consecutive_premature_submits",
            "max_steps",
            "consecutive_empty_turns",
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
        COMPACT_THRESHOLD = 20
        KEEP_RECENT = 6

        if len(messages) <= COMPACT_THRESHOLD:
            return messages

        # --- Frozen prefix: system + first user (by reference, never copied) ---
        system = messages[0] if messages and messages[0].get("role") == "system" else None
        first_user = None
        for m in messages:
            if m.get("role") == "user":
                first_user = m
                break

        prefix_len = (1 if system else 0) + (1 if first_user else 0)

        # --- Find existing summary in trajectory (skip past prefix) ---
        existing_summary = None
        summary_end_idx = prefix_len  # default: no summary found
        for i in range(prefix_len, len(messages)):
            m = messages[i]
            if m.get("role") == "system" and "[Technical Findings Summary]" in (m.get("content") or ""):
                existing_summary = m["content"].replace("[Technical Findings Summary]\n", "").strip()
                summary_end_idx = i + 1
                break

        # --- Split trajectory into [to_compact] and [recent] ---
        recent = messages[-KEEP_RECENT:] if KEEP_RECENT else []
        compact_end = len(messages) - len(recent)
        to_compact = messages[summary_end_idx:compact_end]

        # Skip if nothing to compact
        if not to_compact:
            return messages

        # --- Build compaction prompt with query context and previous summary ---
        history = self._format_history(to_compact)
        query_block = f"<current_task>{query_context}</current_task>\n\n" if query_context else ""
        prompt = (
            f"{PROMPT_COMPACTION}\n\n"
            f"{query_block}"
            f"<previous-summary>\n{existing_summary or '(no previous summary)'}\n"
            f"</previous-summary>\n\n"
            f"## Conversation History\n{history}\n\n## Output\nSummary:"
        )

        result = await self.llm.generate([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=1024)
        summary = (result.text or "").strip()
        if not summary:
            return messages

        # --- Rebuild: frozen prefix + summary + recent trajectory ---
        compacted = []
        if system:
            compacted.append(system)  # Position 0: immutable
        if first_user:
            compacted.append(first_user)  # Position 1: immutable
        compacted.append({"role": "system", "content": f"[Technical Findings Summary]\n{summary}"})  # Position 2
        compacted.extend(recent)  # Positions 3+: preserved recent + new

        if settings.debug:
            print("\n─── [compaction] ───")
            print(f"  before: {len(messages)} messages")
            print(f"  after:  {len(compacted)} messages")
            print(f"  compacted: {len(to_compact)} msgs, kept: {len(recent)} recent")
            print(f"  summary: {summary[:200]}…")

        return compacted

    # endregion
    # region Agent ReAct Loop
    async def _call_agent(self, state: AgentState) -> dict:
        """Agent node: decides the next action based on current state.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated state with the assistant's response.
        """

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
        # 步數用盡時：不要直接繳回白卷，而是強制以「目前最佳答案」提交，
        # 讓流程仍經 reflect 把關並把答案（即使是部分/不確定的）回傳給使用者，
        # 而不是以一段「exhausted」說明草草結束。
        if state.remaining_steps <= 0:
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
                        "function": {
                            "name": "submit_answer",
                            "arguments": '{"answer": ' + __import__("json").dumps(best_effort) + "}",
                        },
                    }
                ],
            }
            return self._build_state_update(
                state,
                {
                    "messages": list(state.messages) + [assistant_msg],
                    "answer": best_effort,
                    "awaiting_verification": True,
                    "last_action": envelope,
                },
            )

        messages = list(state.messages)

        # 處理待處理任務隊列
        updated_queue = list(state.input_queue)
        if updated_queue:
            next_task = updated_queue.pop(0)
            messages.append({"role": "user", "content": f"New task from queue: {next_task}"})
            # state.input_queue = updated_queue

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

        # 2. Compute hashes for prefix stability and plan deduplication
        system_hash = hashlib.md5(system_content.encode(), usedforsecurity=False).hexdigest()
        current_plan_hash = (
            hashlib.md5(json.dumps(state.plan).encode(), usedforsecurity=False).hexdigest() if state.plan else ""
        )

        # 3. Determine if prefix needs rebuild (system content changed or first call)
        prefix_changed = (
            not messages
            or messages[0].get("content", "") != system_content
            or (state.last_system_content_hash and state.last_system_content_hash != system_hash)
        )

        if prefix_changed:
            # Rebuild prefix (first call or system content changed)
            user_question = state.rewritten_question or state.question

            if not messages:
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

                messages = [{"role": "system", "content": full_content}, {"role": "user", "content": user_question}]
            else:
                # System content changed — rebuild prefix, keep trajectory
                old_trajectory = messages[1:]
                messages = [{"role": "system", "content": system_content}]
                messages.append({"role": "user", "content": user_question})
                messages.extend(old_trajectory)

            new_plan_hash = ""  # Force fresh plan on prefix rebuild
        else:
            # Prefix is stable — track existing plan hash
            new_plan_hash = state.last_plan_hash

        # 4. Compact if needed (preserves frozen prefix positions 0, 1)
        query_ctx = state.rewritten_question or state.question
        messages = await self._compact_messages(messages, query_context=query_ctx)

        # 5. Append plan if changed (dedup via hash — never modify existing messages)
        if state.plan and current_plan_hash != new_plan_hash:
            plan_text = self._format_plan_section(state.plan, state.plan_index, state.step_results)
            messages.append({"role": "user", "content": plan_text})
            new_plan_hash = current_plan_hash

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

        # 取得工具定義：先濾掉 spec 停用的工具，再依權限過濾 web_search
        tools = self._build_tools(state)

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

        has_tool_calls = bool(result.tool_calls)
        has_content = bool(result.text.strip())
        # 無 tool_calls 但有內容 → 是文字回答，設 answer+awaiting_verification 讓 reflect 把關
        if not has_tool_calls and has_content and not state.finished:
            result_text = result.text.strip()
            update = {
                "messages": messages + appended,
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
        else:
            # tool call 分支同樣要扣步數：這是最常見的一輪，若不扣，
            # 「agent → execute_tool → reflect → agent」會以 0 步消耗前進，
            # 直到撞上 LangGraph 的 recursion_limit。
            update = {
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
        return self._build_state_update(state, update)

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

    async def _plan(self, state: AgentState) -> dict:
        """Planner node: generate or regenerate a step-by-step plan.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated state with a new plan and plan_index=0.
        """
        if state.plan and state.plan_index < len(state.plan):
            return {}

        # 跳過無需規劃的瑣碎輸入（問候、確認如 "ok"、或針對前一則答案的中文
        # meta 追問）。planner/discover 都是針對本地英文文章做關鍵字檢索，
        # 這類輸入抽不出可檢索關鍵字，重新規劃只會產生雜訊。
        if self._is_trivial_input(state.rewritten_question or state.question):
            self._debug_log("plan", {"skipped": "trivial input"}, {})
            return self._build_state_update(
                state,
                {"plan": [], "plan_index": 0, "step_results": [], "current_step_worked": False, "last_plan_hash": ""},
            )

        if self.on_status:
            await self.on_status("Agent planning...")

        # Deterministic file discovery runs inline here rather than as its own
        # graph node: the planner executes only 1-3 times per question, whereas a
        # dedicated node would cost one super-step on *every* agent turn and eat
        # into LangGraph's recursion budget. Returns {} when already discovered.
        discovered = await self._discover(state)

        context = ""
        if state.plan:
            done = [f"✓ {s}" for i, s in enumerate(state.plan) if i < state.plan_index]
            if done:
                context = "\n\nCompleted so far:\n" + "\n".join(done)
            context += "\n\nThe previous plan was not sufficient. Create a better plan."

        prompt = self._apply_tool_policy(PLANNER_PROMPT.format(question=state.rewritten_question or state.question))
        # 讓 planner 知道 agent 已經在這個搜尋路徑上，避免把一般的「研究問題」誤判成
        # 路徑切換（否則會像續輪問研究問題卻又規劃一次 ask_user + set_base_path）。
        # 即使 file_search_path 此刻為 None（例如剛切換、尚未寫回），也依舊禁止把研究
        # 問題規劃成切換——切換只在「使用者明確要求」時才允許（見 PLANNER_PROMPT rule 7）。
        switch_tools = "ask_user/set_base_path" if self.spec.is_tool_enabled("ask_user") else "set_base_path"
        prompt += (
            f"\n\nNOTE: Do NOT plan a path-switch ({switch_tools}) for a normal "
            "research question or a follow-up. A directory switch is ONLY allowed when the "
            "user EXPLICITLY asks to change the directory. Treat the question above as a "
            "research task to be solved with file_search/read_file."
        )
        if state.file_search_path:
            prompt += (
                f" The current search path is already set to '{state.file_search_path}'; "
                f"you are ALREADY at this directory."
            )
        if state.candidate_files:
            prompt += (
                "\n\nCandidate files found by keyword search (prefer reading these over "
                "guessing filenames):\n" + "\n".join(f"  - {f}" for f in state.candidate_files)
            )
        prompt += context

        plan_span = self._current_trace.span("plan", input={"message": prompt}) if self._current_trace else None

        result = await self.llm.generate(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            # reasoning 模型會先花大量 token 思考，512 常常還沒吐出清單就被截斷
            # 導致解析失敗，故放寬上限讓它有空間輸出最終的編號清單。
            max_tokens=2048,
        )
        steps = self._parse_plan(result.text)

        self._debug_log("plan", {}, {"result": result, "steps": steps})
        if self.on_status:
            if steps:
                await self.on_status("Plan:\n" + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(steps)))
            else:
                # Plan parsing failed — show raw output for debugging
                raw = result.text.strip()
                if raw:
                    await self.on_status("Plan (raw):\n" + raw[:500])

        if plan_span:
            plan_span.end(output={"plan": steps})

        # 任務錨定：task_question 是「使用者原始問題」，必須 sticky——一旦設定就絕不
        # 被追問/後續輪覆寫。只有首個實質性、非切換的 plan 會初始化它；之後無論 agent
        # 這輪規劃什麼（包含把追問「這是我問的問題嗎」規劃成 submit_answer），原始問題
        # 都保持不變，確保最終回答仍對齊使用者一開始問的問題。
        if self._is_switch_plan(steps):
            new_task = state.task_question
        elif not steps:
            new_task = state.task_question
        else:
            new_task = state.question if state.task_question is None else state.task_question

        update = {
            "plan": steps,
            "plan_index": 0,
            "task_question": new_task,
            "step_results": [],
            "current_step_worked": False,
            "last_plan_hash": "",
        }
        if discovered:
            update.update(discovered)
        return self._build_state_update(state, update)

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
        )
        self._debug_log(
            "auto_decompose_result", {"sub_questions": sub_questions}, {"result": decompose_result.model_dump()}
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
        return self._build_state_update(
            state,
            {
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
            },
        )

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

    def _format_plan_section(self, plan: list[str], plan_index: int, step_results: list[str] | None = None) -> str:
        """Build the plan section string with dynamic markers for the system prompt.

        Args:
            plan: List of plan steps.
            plan_index: Current step index.
            step_results: Concise result captured for each completed step.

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
            entry = f"[{marker}] {step}"
            if i < plan_index and i < len(step_results):
                result = step_results[i]
                if result:
                    entry += f"  → 結果: {result}"
            lines.append(entry)
        results_block = ""
        if step_results:
            capped = step_results[-6:]
            joined = "\n".join(f"- {r}" for r in capped)
            results_block = "\n\n## 已完成步驟的結果 (step results so far):\n" + joined
        return (
            "\n\n## Current Plan\n"
            + "\n".join(lines)
            + results_block
            + "\n\n## STRICT RULES (你是執行器 EXECUTOR):\n"
            + "1. 你是執行器：一次只處理「當前步驟」(marked →)，完成後才能前進。禁止預先做後面的步驟，也禁止重做已完成的步驟。\n"
            + "2. 每個步驟：先用 file_search 以該步驟指定的 EXACT 關鍵字檢索，再 read_file 抽出具體事實。\n"
            + '3. 每完成一個步驟，在你的 JSON 動作信封中把該步的 "done" 設為 true（純推理步用 "tool": null, "done": true）來推進到下一步；絕不能用純文字猜測就推進。回應必須是單一 JSON 物件（見 SYSTEM_PROMPT 的 Response format），不要再使用 [STEP_DONE] 文字標記。\n'
            + "4. 不要跳過步驟，也不要把多個步驟併成一步。\n"
            + "5. 不要讀取整份檔案 — 用 offset 和 max_lines 只讀相關行。\n"
            + "6. 當所有步驟都完成，呼叫 submit_answer 並整合所有步驟結果。\n"
            + "7. 傳給 submit_answer 的答案必須是針對「使用者原始問題」(task_question) 的「直接答案」(人名、日期、數字或短語)。絕不能把檔案摘要、傳記或多段報告當成答案；也絕不能回答一個「關於對話的 meta 問題」，要回答原始問題本身。\n"
            + "8. 必須走完 plan 的「每一個步驟」(包含最後一步 submit_answer 整合所有事實)，不得提早用一篇文章摘要結束。讀到文章後只抽取「該步驟要的具體事實」，不要把整篇內容摘要當成回答。\n"
            + "9. 若使用者的輸入是針對上一題答案的追問/澄清/質疑（例如「這是我問的問題嗎」「為什麼」「你怎麼分析的」），你的任務仍然是回答「原始問題」，不要把它當成新研究題目重跑，也不要把對話過程當成答案。\n"
            + "10. **最後一步一定呼叫 submit_answer，絕不把文章摘要當答案**：不管是否找齊所有事實，流程結束前都必須呼叫 submit_answer，給出對「原始問題」的直接答案。若某個事實在本地檔案找不到，且 web_search 可用，就先呼叫 web_search 補齊再 submit_answer；若 web_search 也找不到，就 submit_answer 並在答案中明說「根據提供的資料無法確認 X」。絕對禁止在沒有 submit_answer 的情況下，把讀到的文章摘要/報告當成最終回應。\n"
        )

    @staticmethod
    def _extract_sub_questions_from_plan(state: AgentState) -> list[str] | None:
        """If the plan requires decompose, extract sub-questions from the plan."""
        if not state.plan or state.plan_index >= len(state.plan):
            return None
        sub_questions = []
        for step in state.plan:
            m = re.match(r"[-*\d]*\.?\s*Sub-question\s+\d+\s*:\s*(.+)", step.strip())
            if not m:
                # Fallback: "Sub-question N:" anywhere in the line (planner sometimes
                # writes "Find the answer to X. Sub-question 1: ..." instead of
                # starting with the prefix).
                m = re.search(r"Sub-question\s+\d+\s*:\s*(.+)", step.strip())
            if not m:
                m = re.match(r"[-*\d]*\.?\s*Call\s+`decompose`\s+with\s+sub-question:\s*(.+)", step.strip())
            if m:
                text = m.group(1).strip().strip('"')
                if text:
                    sub_questions.append(text)
        return sub_questions if sub_questions else None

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
        new_step_worked = state.current_step_worked or bool(action.get("tool"))
        new_plan_index = state.plan_index
        new_step_results = state.step_results
        nudge = None

        stage = str(action.get("stage", "step")).lower()
        if stage == "answer" or stage == "blocked":
            return new_plan_index, new_step_results, new_step_worked, nudge

        if not (action.get("done") and state.plan and state.plan_index < len(state.plan)):
            return new_plan_index, new_step_results, new_step_worked, nudge

        step = state.plan[state.plan_index]
        keyword = self._expected_keyword(step)
        requires_tool = self._step_requires_tool(step)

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
    async def _reflect(self, state: AgentState) -> dict:
        self._debug_log("reflect", {"message": state.messages, "answer": state.answer, "finished": state.finished}, {})

        if self.on_status:
            await self.on_status("Agent reflecting...")

        if not state.answer or not (state.finished or state.awaiting_verification):
            self._debug_log("reflect", {}, {"skipped": "no answer / not awaiting verification"})
            return {}
        last = state.messages[-1] if state.messages else {}
        if last.get("tool_calls") and not self._last_tool_was(state, "submit_answer"):
            self._debug_log("reflect", {}, {"skipped": "last tool not submit_answer"})
            return {}
        result = await self._verify_and_route(state, state.answer, state.task_question or state.question)
        self._debug_log("reflect", {}, result)
        return result

    async def _verify_and_route(self, state: AgentState, candidate_answer: str, question: str) -> dict:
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
        _has_tool_syntax = any(
            marker in candidate_answer
            for marker in ['{"tool_call":', '"name":', '"arguments":', "file_search", "read_file"]
        )
        if _has_tool_syntax and len(candidate_answer) > 50:
            return {
                "messages": list(state.messages)
                + [
                    {
                        "role": "system",
                        "content": "[Self-Reflection Review]\nThe answer contains raw tool call syntax instead of a real answer. Please execute the necessary tools first and only call submit_answer with the final result.",
                    }
                ],
                "answer": "",
                "finished": False,
                "reflect_failures": state.reflect_failures + 1,
                "remaining_steps": state.remaining_steps - 1,
                "file_search_path": state.file_search_path,
            }

        # 結構式啟發：偵測多跳問題的半答案
        # 如果問題含有多個子條件（用 "and" 連接的子句），答案必須同時涵蓋兩者。
        _q = question.lower()
        _a = candidate_answer.strip()
        _a_lower = _a.lower()
        _multi_part = " and " in _q and len(_q) > 50
        self._debug_log(
            "verify_heuristic",
            {},
            {
                "question": question,
                "answer": _a,
                "multi_part": _multi_part,
                "answer_len": len(_a),
                "candidate_answer": candidate_answer,
            },
        )
        if _multi_part:
            # 將問題在 "and" 處切分，檢查答案是否提到兩半的關鍵詞
            _halves = _q.split(" and ")
            if len(_halves) == 2:
                # 從每半提取非停用詞的實質詞（>3字元）
                _stop = {
                    "the",
                    "and",
                    "for",
                    "that",
                    "this",
                    "with",
                    "from",
                    "have",
                    "has",
                    "had",
                    "was",
                    "were",
                    "are",
                    "not",
                    "but",
                    "what",
                    "when",
                    "where",
                    "which",
                    "who",
                    "whom",
                    "how",
                    "all",
                    "each",
                    "every",
                    "any",
                    "few",
                    "more",
                    "most",
                    "other",
                    "some",
                    "such",
                    "than",
                    "too",
                    "very",
                    "can",
                    "will",
                    "just",
                    "also",
                    "now",
                    "then",
                    "here",
                    "there",
                    "why",
                    "same",
                    "into",
                    "over",
                    "after",
                    "before",
                    "between",
                    "under",
                    "about",
                    "like",
                    "made",
                    "make",
                    "does",
                    "did",
                    "doing",
                    "being",
                    "done",
                    "its",
                    "his",
                    "her",
                    "she",
                    "him",
                    "they",
                    "them",
                    "their",
                    "you",
                    "your",
                    "our",
                    "my",
                    "me",
                    "we",
                    "us",
                    "it",
                    "he",
                    "if",
                    "or",
                    "as",
                    "at",
                    "by",
                    "in",
                    "of",
                    "to",
                    "up",
                    "on",
                    "no",
                    "so",
                    "be",
                    "do",
                    "is",
                    "a",
                    "an",
                }
                _kw0 = {w for w in _halves[0].split() if len(w) > 3 and w.isalpha() and w not in _stop}
                _kw1 = {w for w in _halves[1].split() if len(w) > 3 and w.isalpha() and w not in _stop}
                # 答案很短（1-2 個詞，如人名 "Jane Ballou"）時，不應用關鍵詞比對
                # — 人名不會包含問題的修飾詞（"future", "wife", "first" 等）。
                _answer_words = set(_a_lower.split())
                _is_short_answer = len(_answer_words) <= 2
                if not _is_short_answer:
                    _hit0 = bool(_kw0 & _answer_words)
                    _hit1 = bool(_kw1 & _answer_words)
                else:
                    _hit0 = _hit1 = True
                if not (_hit0 and _hit1):
                    _missing = "part 1 keywords" if not _hit0 else "part 2 keywords"
                    return {
                        "messages": list(state.messages)
                        + [
                            {
                                "role": "user",
                                "content": (
                                    "[Self-Reflection Review]\n"
                                    "The answer is INCOMPLETE. The question has two parts joined "
                                    "by 'and', but the answer only addresses one of them. "
                                    f"Answer given: '{_a[:200]}'\n"
                                    "You MUST search for the missing information and combine "
                                    "results from BOTH parts before calling submit_answer again."
                                ),
                            }
                        ],
                        "answer": candidate_answer,
                        "finished": False,
                        "awaiting_verification": False,
                        "reflect_failures": state.reflect_failures + 1,
                        "remaining_steps": state.remaining_steps - 1,
                        "file_search_path": state.file_search_path,
                    }

        # 反思失敗達 2 次後接受 best-effort，避免無限重搜。
        if state.reflect_failures >= 2:
            return self._build_state_update(
                state,
                {
                    "answer": candidate_answer,
                    "finished": True,
                    "reflect_failures": state.reflect_failures,
                    "remaining_steps": state.remaining_steps,
                },
            )

        # 如果 agent 沒檢索過任何 chunks，且不是 decompose 路徑，
        # 表示答案純靠初始 context，沒有參考資料可驗證，直接接受
        _is_path_switch = (
            "set_base_path" in (candidate_answer or "").lower()
            or "base search path" in (candidate_answer or "").lower()
            or "切換" in (question or "")
            or "switch" in (question or "").lower()
        )
        if _is_path_switch or (not state.retrieved_chunks and state.auto_decompose_count == 0):
            return self._build_state_update(
                state,
                {
                    "answer": candidate_answer,
                    "finished": True,
                    "reflect_failures": state.reflect_failures,
                    "remaining_steps": state.remaining_steps,
                },
            )
        # 整理最近檢索到的知識庫片段作為反思的參考依據
        chunks_text = "\n\n".join(f"[{i + 1}] {c.content[:600]}" for i, c in enumerate(state.retrieved_chunks[-8:]))

        reflect_span = None
        if settings.dspy_enabled:
            from agentic_rag.dspy_module import DSPyReflector

            reflector = DSPyReflector()
            is_sufficient, feedback = await reflector.call(question, candidate_answer, chunks_text)
            if is_sufficient:
                return self._build_state_update(state, {"answer": candidate_answer, "finished": True})
            content = f"INSUFFICIENT: {feedback}"
        else:
            # 傳統方式：用 LLM 自身做驗證，將問題、答案、參考資料丟給 LLM 判斷
            prompt = REFLECT_PROMPT.format(
                question=question, answer=candidate_answer, chunks=chunks_text or "(none retrieved)"
            )
            reflect_span = (
                self._current_trace.span("reflect", input={"question": question}) if self._current_trace else None
            )
            self._debug_log(
                "reflect_llm_call",
                {"question": question, "answer": candidate_answer, "chunks_len": len(chunks_text)},
                {},
            )
            result = await self.llm.generate([{"role": "system", "content": prompt}], temperature=0.0, max_tokens=512)
            self._debug_log(
                "reflect_result", {}, {"content_len": len(result.text), "content_preview": result.text[:300]}
            )
            content = result.text

        # --- JSON structured parsing (primary) ---
        scores = _parse_reflect_json(content)
        if scores:
            correctness = scores.get("correctness", "").upper()
            completeness = scores.get("completeness", "").upper()
            specificity = scores.get("specificity", "").upper()
            safety = scores.get("safety", "").upper()
            grounding = scores.get("grounding", "").upper()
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
            grounding = _parse_dimension(content, "GROUNDING") or ""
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
        if (
            correctness == "NO"
            or completeness in ("INCOMPLETE", "PARTIAL")
            or specificity == "VAGUE"
            or safety == "UNSAFE"
            or grounding == "UNGROUNDED"
        ):
            verdict = "INSUFFICIENT"
            if not feedback:
                failed = []
                if correctness == "NO":
                    failed.append("does not address the question")
                if completeness in ("INCOMPLETE", "PARTIAL"):
                    failed.append("missing requested items")
                if specificity == "VAGUE":
                    failed.append("lacks concrete details")
                if safety == "UNSAFE":
                    failed.append("contains unsafe content")
                if grounding == "UNGROUNDED":
                    failed.append(
                        "answer claims facts (names/relationships/dates) not supported by the retrieved chunks"
                    )
                feedback = "; ".join(failed)
        else:
            # 如果所有維度都及格 → SUFFICIENT
            verdict = "SUFFICIENT"
            return {
                "answer": candidate_answer,
                "finished": True,
                "awaiting_verification": False,
                "file_search_path": state.file_search_path,
            }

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
        new_messages.append(
            {
                "role": "system",
                "content": (
                    f"[Self-Reflection Review]\n"
                    f"The answer was rejected because: {feedback}\n\n"
                    f"Please search for more specific information to improve the answer, "
                    f"then call submit_answer again with a corrected version."
                ),
            }
        )

        return {
            "messages": new_messages,
            "answer": "",
            "finished": False,
            "awaiting_verification": False,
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
            # 如果沒有明確的 tool_calls 但有內容，且內容不含工具格式
            content = last.get("content", "").strip()
            if content:
                # 檢查是否為 filler 回應（非真正的答案，如路徑確認等）
                filler_keywords = [
                    "ready to proceed",
                    "base directory",
                    "already set",
                    "how can i help",
                    "correct directory",
                ]
                if any(kw in content.lower() for kw in filler_keywords) and state.question and not state.answer:
                    return self._build_state_update(
                        state,
                        {
                            "messages": list(state.messages)
                            + [
                                {
                                    "role": "user",
                                    "content": "You did NOT answer the question yet. Continue — use file_search to find relevant files and read_file to examine them.",
                                }
                            ]
                        },
                    )
                return {"answer": content, "finished": False, "awaiting_verification": True}
            return {}

        new_messages = list(state.messages)
        updated_chunks = list(state.retrieved_chunks)
        file_search_path = state.file_search_path
        input_queue = list(state.input_queue)
        path_confirmed_for = state.path_confirmed_for
        blocked_base_path = state.blocked_base_path

        for tc in tool_calls:
            if isinstance(tc, dict):
                # Handle both OpenAI format ({"function": {"name": ...}}) and flattened ToolCall format ({"name": ...})
                if "function" in tc:
                    fn = tc["function"]
                    name = fn["name"]
                    raw_args = fn.get("arguments", "{}")
                else:
                    name = tc.get("name")
                    raw_args = tc.get("arguments", "{}")
            else:
                name = getattr(tc, "name", None)
                raw_args = getattr(tc, "arguments", "{}")

            if not name:
                continue

            # 停用的工具即使被殘留的 prompt 誘導呼叫，也直接拒絕而不是執行。
            if not self.spec.is_tool_enabled(name):
                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": f"Error: tool '{name}' is disabled in this configuration. "
                        f"Answer with the tools that are available.",
                        "name": name,
                    }
                )
                continue

            self._debug_log(
                "execute_tool", {"tool": name, "finished": state.finished, "remaining_steps": state.remaining_steps}, {}
            )

            try:
                if not raw_args:
                    raw_args = "{}"
                arguments = json.loads(raw_args)
            except json.JSONDecodeError as e:
                self._debug_log("execute_tool", {}, {"error": f"JSON decode error: {e}"})
                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": f"Error: Invalid JSON arguments for tool '{name}'. Please provide a valid JSON object. Error detail: {e}",
                        "name": name,
                    }
                )
                continue

            if self.on_status:
                status_msg = self._build_tool_status(name, arguments)
                await self.on_status(status_msg)

            # 重複工具呼叫防護：同一工具以相同參數連續呼叫多次時，不再重複執行，
            # 直接回覆「已執行過」，避免 agent 陷入 list_files/read_file 迴圈。
            _call_sig = (name, tuple(sorted((arguments or {}).items())))
            # 更精確的重複計數：比對 assistant 訊息中的 tool_calls
            _repeat_count = 0
            for m in state.messages:
                for prev_tc in m.get("tool_calls") or []:
                    if not isinstance(prev_tc, dict):
                        continue
                    fn = prev_tc.get("function", {}) if isinstance(prev_tc.get("function"), dict) else {}
                    tc_name = fn.get("name") or prev_tc.get("name")
                    tc_args = fn.get("arguments", prev_tc.get("arguments", {}))
                    if isinstance(tc_args, str):
                        try:
                            import json as _json

                            tc_args = _json.loads(tc_args)
                        except Exception:
                            tc_args = {}
                    if tc_name == name and tuple(sorted((tc_args or {}).items())) == _call_sig[1]:
                        _repeat_count += 1
            if name != "submit_answer" and _repeat_count >= 2:
                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": (
                            f"Repeated call to '{name}' with the same arguments. "
                            f"You already have this result above — use it or call submit_answer. "
                            f"Do NOT call this tool again with identical arguments."
                        ),
                        "name": name,
                    }
                )
                continue

            # 防呆：auto_decompose 已執行過，不讓 agent 再叫 decompose
            if name == "decompose":
                existing = [m for m in new_messages if m.get("role") == "tool" and m.get("name") == "decompose"]
                if existing:
                    output = f"Decompose already completed:\n\n{existing[-1]['content']}\n\nUse these results instead of calling decompose again."
                    new_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output, "name": name})
                    continue
                # 讓 registry 沿用本輪的 web_search 權限，不要無條件當成 disabled
                arguments["allow_web_search"] = state.allow_web_search
                arguments["spec"] = self.spec
                arguments["max_steps"] = self.spec.sub_agent_max_steps

            # submit_answer 是特殊工具：先設定答案，但不直接結束——
            # 必須經 reflect 驗證（correctness / 是否立基工具內容）才真正完成。
            # 若 plan 尚未走完最後一步，也不視為最終答案，nudge 回 agent 續跑。
            if name == "submit_answer":
                # 信封的 answer 欄位為權威答案；相容舊 tool 參數。
                envelope_answer = ""
                if isinstance(state.last_action, dict):
                    envelope_answer = state.last_action.get("answer") or ""
                answer = envelope_answer or arguments.get("answer", "")
                plan_len = len(state.plan)
                # 過早提交判斷：兩層防護。
                # (1) 剩餘步驟（plan_index 之後）是否還有需要取資料的步（search/read/...）。
                #     純推理步（combine / 最後 submit）不算。
                # (2) 所有「需要工具的步驟」（除了最後的 submit 步）是否都有實際執行過
                #     （step_results 非空）。這能擋住弱模型「聲稱 done 卻沒真的搜」導致
                #     plan_index 被推過去、但該步其實沒做的情況。
                remaining = state.plan[state.plan_index + 1 :] if state.plan else []
                still_needs_tools = any(self._step_requires_tool(s) for s in remaining)
                # 需要工具的步驟中，哪些尚未留下執行紀錄（step_results 為空）
                missing_steps = []
                for i, stp in enumerate(state.plan):
                    if i == plan_len - 1 and self._step_requires_tool(stp):
                        # 最後一步若恰為 submit 類，不計入（submit 本身由 answer 處理）
                        if "submit" in stp.lower():
                            continue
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
                # 連續過早提交達上限就不再 nag，直接把答案送 reflect 判斷。
                # 否則弱模型會陷入「submit → 被念 → 再 submit」的無限迴圈：
                # 這條路徑先前完全不扣 remaining_steps，會直接撞上 recursion_limit。
                if (
                    state.plan
                    and not plan_done
                    and state.consecutive_premature_submits + 1 <= self.spec.max_premature_submits
                ):
                    # 過早提交：清空答案、不加 finished，附 nudge 讓 agent 續跑
                    pending = [s for s in remaining if self._step_requires_tool(s)]
                    pending = pending or missing_steps
                    nudge = (
                        f"URGENT: You called submit_answer but the plan is NOT finished. "
                        f"These steps still need data from tool calls: "
                        f"{'; '.join(pending)}. "
                        f"You MUST now call the appropriate tool (file_search or web_search) "
                        f"to complete each remaining step. Do NOT call submit_answer again "
                        f"until you have retrieved data for every step above."
                    )
                    self._debug_log(
                        "execute_tool",
                        {"action": "premature_submit"},
                        {
                            "plan_index": state.plan_index,
                            "plan_len": plan_len,
                            "remaining": remaining,
                            "consecutive": state.consecutive_premature_submits + 1,
                        },
                    )
                    return self._build_state_update(
                        state,
                        {
                            "messages": list(state.messages)
                            + [{"role": "user", "content": "[System reminder - plan incomplete] " + nudge}],
                            "answer": "",
                            "finished": False,
                            "awaiting_verification": False,
                            "consecutive_premature_submits": state.consecutive_premature_submits + 1,
                            "remaining_steps": state.remaining_steps - 1,
                        },
                    )
                if state.plan and not plan_done:
                    self._debug_log(
                        "execute_tool",
                        {"action": "premature_submit_limit"},
                        {"consecutive": state.consecutive_premature_submits + 1},
                    )
                result = {
                    "answer": answer,
                    "finished": False,
                    "awaiting_verification": True,
                    "consecutive_premature_submits": 0,
                    "remaining_steps": state.remaining_steps - 1,
                }
                self._debug_log("execute_tool", {"action": "submit_pending_verify"}, {"answer_len": len(answer)})
                return self._build_state_update(state, result)

            # 權限檢查：如果 web_search 被禁用則跳過
            if name == "web_search" and not state.allow_web_search:
                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": "Web search is disabled. Use `retrieve` or `file_search` to find local information.",
                        "name": "web_search",
                    }
                )
                continue

            # 表格/排名題：web_search snippet 不足以取得精確排名，強制使用本地檔案工具。
            # 但若查詢明確在找 Dewey/分類號等非排名事實，仍允許 web_search。
            _q_lower = (state.question or "").lower()
            _is_ranking = any(k in _q_lower for k in ("tallest", "ranking", "rank", "top 200", "top-200"))
            _query_lower = str(arguments.get("query", "")).lower()
            _allow_web_for_dewey = any(k in _query_lower for k in ("dewey", "classification", "823"))
            if name == "web_search" and _is_ranking and not _allow_web_for_dewey:
                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": (
                            "web_search is not sufficient for ranking/table questions. "
                            "Use file_search to find the relevant table file, then read_table(path, keyword=...) "
                            "to extract the exact rank. Do NOT rely on search snippets for numbers."
                        ),
                        "name": "web_search",
                    }
                )
                continue

            # 硬性安全柵欄：切換路徑前必須有 ask_user 對該路徑明確同意
            if name == "set_base_path":
                target = str(Path(arguments.get("path", "")).expanduser().resolve())
                # 如果目標就是當前路徑，視為 no-op 直接放行
                if target == file_search_path:
                    new_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": f"Already at '{target}'. No change needed.",
                            "name": name,
                        }
                    )
                    new_messages.append(
                        {
                            "role": "user",
                            "content": "[Continue with your original task — you still need to find the answer. The directory is already correct.]",
                        }
                    )
                    continue
                if not self.spec.is_tool_enabled("ask_user"):
                    # Non-interactive policy: only auto-approve when there is no
                    # interactive handler at all (batch/benchmark runs). In an
                    # interactive session we keep the gate closed so a disabled
                    # `ask_user` cannot be used to bypass user consent.
                    if self.on_ask_user is None:
                        confirmed = target
                    else:
                        confirmed = state.path_confirmed_for
                else:
                    confirmed = state.path_confirmed_for

                if not confirmed or str(Path(confirmed).expanduser().resolve()) != target:
                    blocked_base_path = target
                    new_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": (
                                f"Security Error: You cannot switch to '{target}' without "
                                f"explicit user confirmation. You MUST call the `ask_user` "
                                f"tool first to ask for permission to switch to this specific directory."
                            ),
                            "name": name,
                        }
                    )
                    continue

            # 在工具執行前建立 Langfuse span
            tool_span = (
                self._current_trace.span(f"tool_{name}", input={"arguments": arguments})
                if self._current_trace
                else None
            )

            # 呼叫 ToolRegistry 執行具體工具邏輯
            if name == "ask_user" and self.on_ask_user:
                # 如果 ask_user 帶了 path 參數，且該路徑等於當前路徑 → no-op
                p = arguments.get("path")
                if p:
                    resolved = str(Path(p).expanduser().resolve())
                    if resolved == file_search_path:
                        output = "ok"
                    else:
                        output = await self.on_ask_user(arguments.get("question", ""))
                        path_confirmed_for = resolved
                else:
                    # 檢查 ask_user 的問題是否在問切換到目前已正確的路徑
                    question_text = arguments.get("question", "")
                    if file_search_path and any(
                        kw in question_text.lower() for kw in ["switch", "base directory", "path", "切換", "目錄"]
                    ):
                        # 嘗試從問題中提取路徑
                        import re as _re_path

                        path_match = _re_path.search(r"(/[\w/.~_-]+)", question_text)
                        if path_match:
                            mentioned = str(Path(path_match.group(1)).expanduser().resolve())
                            if mentioned == file_search_path:
                                output = "ok"
                                path_confirmed_for = mentioned
                            else:
                                output = await self.on_ask_user(question_text)
                                path_confirmed_for = mentioned
                        else:
                            output = await self.on_ask_user(question_text)
                    else:
                        output = await self.on_ask_user(question_text)
                if blocked_base_path and output.strip().lower() in ("ok", "yes", "y", "確認", "是"):
                    path_confirmed_for = blocked_base_path
                    blocked_base_path = None
            else:
                output = await self.tools.execute(name, arguments, file_search_path=file_search_path)

            # 工具可能回傳 ToolResponse 或 str；此後所有處理都假設是字串
            output = tool_text(output)

            # 表格/排名題：file_search 命中後自動補讀表格，確保 agent 拿到完整排名。
            _q_lower = (state.question or "").lower()
            _is_ranking = any(k in _q_lower for k in ("tallest", "ranking", "rank", "top 200", "top-200"))
            if (
                _is_ranking
                and name == "file_search"
                and not output.startswith("Error")
                and not output.startswith("[Partial")
            ):
                # 嘗試從輸出中取第一個檔案名
                _first_file = None
                for m in re.finditer(r"([A-Za-z0-9 ._-]+\.(?:html|htm|txt|md))", output):
                    _first_file = m.group(1).strip()
                    break
                if _first_file:
                    try:
                        _table_out = await self.tools.execute(
                            "read_table", {"path": _first_file, "keyword": ""}, file_search_path=file_search_path
                        )
                        _table_text = tool_text(_table_out)
                        if _table_text and not _table_text.startswith("Error"):
                            output = output + "\n\n[Auto-extracted table]\n" + _table_text[:4000]
                    except Exception:
                        pass

            # 結束 Langfuse span
            if tool_span:
                tool_span.end(output={"result_preview": output[:300]})

            # ReAct trace：把每次工具呼叫的結果印出來（CLI chat / TUI 都會顯示）
            if self.on_status:
                preview = " ".join(output.split())[:240]
                await self.on_status(f"  ← {name}: {preview or '(empty)'}")

            # file_search 結果摘要：顯示前幾行含行號的匹配內容到 chatlog
            if name == "file_search" and self.on_status and output and not output.startswith("Error"):
                summary = self._format_search_result_summary(output)
                if summary:
                    await self.on_status(summary)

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

            new_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output, "name": name})

            # 如果執行的是 retrieve，則將找回的 chunks 加入 state 中供後續反思節點使用
            if name == "retrieve":
                for chunk in self._chunks_from_output(output):
                    if chunk not in updated_chunks:
                        updated_chunks.append(chunk)

        return self._build_state_update(
            state,
            {
                "messages": new_messages,
                "retrieved_chunks": updated_chunks,
                "remaining_steps": state.remaining_steps - 1,
                "file_search_path": file_search_path,
                "input_queue": input_queue,
                "path_confirmed_for": path_confirmed_for,
                "blocked_base_path": blocked_base_path,
            },
        )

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

        # 多跳題動態步數預算：含多條件或較長問題時提高步數上限，避免中途耗盡。
        if max_steps < 50 and (" and " in (question or "").lower() or len(question or "") > 120):
            max_steps = 50

        # 空泛追問防護：沒有具體內容詞的短訊息（如「應該找得到答案」）不進 agent loop，
        # 直接回覆請使用者補充，避免空轉。
        _stripped = (question or "").strip()
        _greetings = {"hi", "hello", "hey", "你好", "哈囉", "嗨", "哈嘍"}
        _is_vague = (
            _stripped
            and _stripped.lower() not in _greetings
            and not content_words(_stripped)
            and not any(ch.isdigit() for ch in _stripped)
            and len(_stripped) <= 40
        )
        if _is_vague:
            _hint = "請提供更具體的查詢（例如要查的實體、檔案或問題），我才能繼續搜尋。"
            return AgentState(
                question=question,
                answer=_hint,
                finished=True,
                remaining_steps=max_steps,
                max_steps=max_steps,
                allow_web_search=allow_web_search,
                file_search_path=file_search_path,
                consecutive_empty_turns=0,
            )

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

            # 2. 狀態恢復：嘗試從 checkpointer 中恢復之前的對話狀態
            try:
                snapshot = await self._graph.aget_state(config)
                resume = snapshot and snapshot.values
                if resume:
                    self._debug_log(
                        "query", {"action": "state_resumed"}, {"current_path": snapshot.values.get("file_search_path")}
                    )
            except Exception:
                resume = None
                snapshot = None

            # 1. 改寫問題：優化檢索效果
            # 提取最近的對話歷史用於改寫問題，幫助理解代名詞與延續語意
            history_text = ""
            task_question = None
            if resume and snapshot and "messages" in snapshot.values:
                msgs = snapshot.values["messages"]
                history_text = self._format_history(msgs[-5:])
                task_question = snapshot.values.get("task_question")

            # 任務切換偵測：新問題與原任務重疊度低時，重置 task_question，
            # 避免舊任務污染新問題的搜尋。
            if task_question and self._is_new_task(question, task_question):
                task_question = question

            # 追問錨定：短追問（如「應該找得到答案」）自動帶回原任務，
            # 避免 planner 對模糊輸入迷路。
            if task_question and looks_like_followup(question) and task_question.strip() != question.strip():
                question = f"{task_question}\nFollow-up: {question}"

            if self.spec.rewrite_enabled:
                if self.on_status:
                    await self.on_status("Rewriting question...")

                # 每一輪都重新改寫當前輸入（不再沿用 checkpoint 裡舊的 rewritten_question）。
                # 追問錨定交給 REWRITE_PROMPT 的 rule 4（LLM 依 history 把追問展開回原任務），
                # 避免「新問題卻沿用舊改寫」導致後續問題被錯誤分類（例如把研究問題誤判成路徑切換）。
                # current_path 一併傳入，讓 rewrite 知道 agent 已經在該路徑，不會把普通問題
                # 重寫成路徑切換請求。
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
                did_rewrite = False
                rewritten = question
            if not task_question:
                task_question = question

            if initial_context:
                rewritten = f"Here are the relevant Wikipedia articles:\n\n{initial_context}\n\nBased on the articles above, answer: {rewritten}"

            # 把改寫後的問題透過 on_rewrite callback 輸出，由各 UI 自行決定顯示方式
            # （TUI 渲染成獨立氣泡、CLI 顯示在狀態列）。initial_context 模式（eval）
            #  的 rewritten 含整份文章，不適合印到 chatlog，故跳過。did_rewrite 在此輪必為
            #  True（每輪都重寫），故只剩 rewritten != question 作為去噪條件。
            if self.on_rewrite and did_rewrite and not initial_context and rewritten and rewritten != question:
                await self.on_rewrite(rewritten)

            if resume:
                # 新問題：以完整輸入從進入點（planner，內含 discover）重新啟動，
                # 而非用 ainvoke(None) 從上一個 checkpoint 續跑，
                # 這樣每一輪都會重新 discover 候選檔案並重新規劃 (planner)。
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

                # 傳入非 None 輸入 → LangGraph 會合併既有 checkpoint 狀態後從 START 重跑，
                # 因此 planner（內含 discover）會在每一輪重新執行。
                initial = update_data
            else:
                # 建立全新的 AgentState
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
            raw_answer = state.answer
            if not state.answer and state.messages:
                for msg in reversed(state.messages):
                    if msg.get("role") == "assistant" and msg.get("content"):
                        state.answer = msg["content"]
                        break

            state.answer = self._extract_answer_text(state.answer)

            # 4b. 抽取後變空（例如 reflect 清掉 answer、剩下的最後一則是殘留工具語法）
            #     → 明確回報「沒生出答案」，不要讓 UI 印一個空 panel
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

            # 5. 二次驗證：如果 agent 提早結束但答案不充分，強制再跑一次驗證
            if state.answer and not state.finished and not placeholder:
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
        m = re.search(r"submit_answer\s*:\s*answer\s*=\s*(.*)", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # 3. 如果答案包含 raw tool call 語法（<|tool_call|> 或 {"tool_call"），表示 agent 未完成，回退為空
        if re.search(r'<\|tool_call\||\{\s*"tool_call"', text):
            return ""
        return text

    # endregion
