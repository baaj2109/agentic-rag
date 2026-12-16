from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_rag.agent.tools.response import tool_text
from agentic_rag.utils import parse_json_loose
from agentic_rag.models.schemas import AgentState, Chunk


@dataclass
class _ToolExecContext:
    """Mutable workspace shared by the ``_execute_tool`` helper methods."""

    new_messages: list[dict] = field(default_factory=list)
    retrieved_chunks: list[Chunk] = field(default_factory=list)
    file_search_path: str | None = None
    input_queue: list[str] = field(default_factory=list)
    path_confirmed_for: str | None = None
    blocked_base_path: str | None = None


class ExecutorMixin:
    async def _execute_tool(self, state: AgentState) -> dict:
        """執行最後一則 assistant 訊息中的所有 tool_calls，並把結果寫回對話與 state。

        這個節點是 ReAct 迴圈的「動手」階段：agent 只決定要呼叫什麼，這裡負責
        驗證、執行、收集證據，最後交給 reflect 判斷答案是否可接受。

        Workflow（依序）：
        1. 取 ``state.messages[-1]`` 的 ``tool_calls``。
           - 沒有 tool_calls：走 ``_handle_direct_response``。
             * content 是 filler（ready to proceed / base directory / ...）且尚未
               有 answer → 補一則 user 提醒，逼 agent 繼續找資料。
             * content 是一般文字 → 設為候選答案 ``answer`` +
               ``awaiting_verification=True``（finished 仍 False，交給 reflect）。
             * content 空 → 回傳 ``{}``，不更新 state。
        2. 有 tool_calls：建立 ``_ToolExecContext``，把本輪要共用的可變狀態
           （messages / retrieved_chunks / file_search_path / input_queue /
           path_confirmed_for / blocked_base_path）複製一份，避免直接改 state。
        3. 對每個 tool_call 呼叫 ``_run_tool_call``：
           a. ``_tool_call_name_args`` 解析工具名與 raw arguments
              （支援 OpenAI ``function`` 格式、扁平 dict、物件三種形狀）。
           b. 沒有 name → 跳過。
           c. 工具被 ``spec.disabled_tools`` 停用 → 直接回 error tool message。
           d. ``_parse_tool_arguments`` 把 raw_args 轉成 dict；
              JSON 錯誤 / 非 object → 回 invalid-JSON tool message。
           e. 有 ``on_status`` → 顯示工具執行狀態。
           f. ``_should_block_repeat``：同一工具同參數在歷史中已出現 >=2 次
              （含當前這次）就擋下，避免 list_files/read_file 死循環；
              ``submit_answer`` 不受此限。
           g. ``decompose`` 特殊處理：已跑過就回傳快取結果；否則注入
              ``allow_web_search / spec / sub_agent_max_steps / candidate_files``。
           h. ``submit_answer`` → ``_handle_submit_answer`` 直接回傳 state update：
              - 先用 ``state.last_action.answer``（信封權威值），沒有才用
                ``arguments.answer``。
              - ``_compute_plan_done`` 判斷 plan 是否真的走完。
              - plan 沒走完且還沒超過 ``max_premature_submits`` →
                回 nudge「還有這些步驟需要工具資料」，清空 answer、不 finished、
                ``consecutive_premature_submits+1``、扣一步後早退。
              - 超過上限 → 照常把答案交給 reflect（best-effort）。
              - 通過 → ``answer=...``、``awaiting_verification=True``、
                ``finished=False``、``consecutive_premature_submits=0``。
           i. ``_web_search_denial``：web_search 被關閉，或題目是排名/表格題
              （tallest/ranking/top 200...）且 query 不是 Dewey/分類號 →
              回 denial，逼 agent 改用 file_search + read_table。
           j. ``set_base_path`` 安全柵欄 ``_set_base_path_gate``：
              - 目標已是目前路徑 → 回「Already at」+ 提醒繼續原任務。
              - 需要 ask_user 同意；互動模式下 ``ask_user`` 被停用也不自動放行，
                只有完全沒有 ``on_ask_user`` handler 的 batch/benchmark 才自動確認。
              - 沒有 ``path_confirmed_for`` 對到 target → 標記
                ``blocked_base_path`` 並回 Security Error。
           k. ``_invoke_tool`` 真正執行：
              - 建 Langfuse span ``tool_{name}``。
              - ``ask_user`` 且有 handler → ``_ask_user_with_path_handling``
                （處理 path 參數、從問題文字抓路徑、ok/yes/y/確認/是 → 更新
                ``path_confirmed_for`` 並清掉 ``blocked_base_path``）。
              - 其他工具 → ``tools.execute``（registry 會注入 base_path、
                file_search 的 pattern/query 相容、decompose 額外參數，
                retrieve 才 lazy 建 VectorStore）。
              - ``tool_text`` 統一成字串。
              - ``_maybe_append_ranking_table``：排名題的 file_search 成功時
                自動對第一個命中的檔案補跑 ``read_table``，把表格內容接在後面。
              - span.end、on_status 印出 tool preview；file_search 再印摘要。
           l. ``_record_tool_result`` 收尾：
              - ``set_base_path`` 成功 → 更新 ``ctx.file_search_path``。
              - ``add_to_queue`` 成功 → task 字串加入 ``ctx.input_queue``。
              - 把 tool message（role=tool / tool_call_id / content / name）附加回對話。
              - ``retrieve`` → ``_chunks_from_output`` 拆回 Chunk 去重加入
                ``retrieved_chunks``。
              - ``file_search / read_file / read_table`` 成功 → 也包成 Chunk
                （content 前 4000 字）加入 ``retrieved_chunks``，讓 reflect 看得到
                本地檔案證據。
        4. 所有 tool_calls 跑完（且沒有 submit_answer 早退）→
           ``_build_state_update`` 回傳：messages、retrieved_chunks、
           ``remaining_steps-1``、file_search_path、input_queue、
           path_confirmed_for、blocked_base_path。

        之後 LangGraph 固定 ``execute_tool → reflect``：reflect 會用
        ``retrieved_chunks`` 判斷答案是否 grounded；不通過就把 feedback 塞回
        agent 重試，直到 finished 或達到 reflect/step 上限。
        """
        last = state.messages[-1]  # 取最後一則訊息
        tool_calls = last.get("tool_calls", [])  # 取工具呼叫清單
        if not tool_calls:  # 無工具呼叫，檢查是否為直接回答
            return self._handle_direct_response(state)

        ctx = _ToolExecContext(
            new_messages=list(state.messages),
            retrieved_chunks=list(state.retrieved_chunks),
            file_search_path=state.file_search_path,
            input_queue=list(state.input_queue),
            path_confirmed_for=state.path_confirmed_for,
            blocked_base_path=state.blocked_base_path,
        )
        for tc in tool_calls:  # 逐一執行工具呼叫
            early_update = await self._run_tool_call(state, tc, ctx)
            if early_update is not None:
                return early_update
        return {
            "messages": ctx.new_messages,
            "retrieved_chunks": ctx.retrieved_chunks,
            "remaining_steps": state.remaining_steps - 1,
            "file_search_path": ctx.file_search_path,
            "input_queue": ctx.input_queue,
            "path_confirmed_for": ctx.path_confirmed_for,
            "blocked_base_path": ctx.blocked_base_path,
        }

    # region Direct response (no tool calls)

    def _handle_direct_response(self, state: AgentState) -> dict:
        """Handle the last assistant message when it contains no tool calls."""
        content = state.messages[-1].get("content", "").strip()  # 取訊息內容
        if not content:
            return {}
        # 檢查是否為 filler 回應（非真正的答案，如路徑確認等）
        filler_keywords = ["ready to proceed", "base directory", "already set", "how can i help", "correct directory"]
        if any(kw in content.lower() for kw in filler_keywords) and state.question and not state.answer:
            return {
                "messages": list(state.messages)
                + [
                    {
                        "role": "user",
                        "content": "You did NOT answer the question yet. Continue — use file_search to find relevant files and read_file to examine them.",
                    }
                ]
            }
        return {"answer": content, "finished": False, "awaiting_verification": True}

    # endregion
    # region Tool call parsing & guards

    @staticmethod
    def _tool_call_name_args(tc: Any) -> tuple[str | None, Any]:
        """Extract ``(name, raw_arguments)`` from OpenAI/dict/object tool calls."""
        if isinstance(tc, dict):
            # Handle both OpenAI format ({"function": {"name": ...}}) and flattened ToolCall format ({"name": ...})
            if "function" in tc:  # OpenAI 格式
                fn = tc["function"]
                return fn.get("name"), fn.get("arguments", "{}")
            return tc.get("name"), tc.get("arguments", "{}")  # 扁平格式
        return getattr(tc, "name", None), getattr(tc, "arguments", "{}")  # 物件格式

    @staticmethod
    def _tool_call_id(tc: Any) -> str:
        """Return the tool call id for dict- or object-shaped calls."""
        if isinstance(tc, dict):
            return tc.get("id", "")
        return getattr(tc, "id", "")

    @staticmethod
    def _tool_message(tc: Any, name: str, content: str) -> dict:
        """Build the ``role=tool`` message appended back to the conversation."""
        return {"role": "tool", "tool_call_id": ExecutorMixin._tool_call_id(tc), "content": content, "name": name}

    def _parse_tool_arguments(self, raw_args: Any, name: str) -> tuple[dict | None, str | None]:
        """Parse tool arguments; returns ``(arguments, error_message)``."""
        if not raw_args:
            raw_args = "{}"  # 空參數預設為空物件

        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except (json.JSONDecodeError, TypeError, ValueError) as e:
                self._debug_log("execute_tool", {}, {"error": f"JSON decode error: {e}"})
                return None, (
                    f"Error: Invalid JSON arguments for tool '{name}'. Please provide a valid JSON object. "
                    f"Error detail: {e}"
                )
            if not isinstance(parsed, dict):
                return None, (
                    f"Error: Invalid JSON arguments for tool '{name}'. Please provide a valid JSON object. "
                    f"Error detail: arguments must be a JSON object"
                )
            return parsed, None

        if isinstance(raw_args, dict):
            return dict(raw_args), None

        arguments = parse_json_loose(raw_args)
        if not isinstance(arguments, dict):
            return None, (
                f"Error: Invalid JSON arguments for tool '{name}'. Please provide a valid JSON object. "
                f"Error detail: arguments must be a JSON object"
            )
        return arguments, None

    def _repeat_call_count(self, state: AgentState, name: str, arguments: dict) -> int:
        """Count previous identical calls, including the current one in ``state.messages``."""
        repeat_count = 0  # 重複呼叫計數
        wanted = tuple(sorted((arguments or {}).items()))
        for m in state.messages:
            for prev_tc in m.get("tool_calls") or []:
                if not isinstance(prev_tc, dict):
                    continue
                fn = prev_tc.get("function", {}) if isinstance(prev_tc.get("function"), dict) else {}
                tc_name = fn.get("name") or prev_tc.get("name")
                tc_args = fn.get("arguments", prev_tc.get("arguments", {}))
                if isinstance(tc_args, str):
                    try:
                        tc_args = json.loads(tc_args)
                    except Exception:
                        tc_args = {}
                if not isinstance(tc_args, dict):
                    tc_args = {}
                if tc_name == name and tuple(sorted(tc_args.items())) == wanted:
                    repeat_count += 1
        return repeat_count

    def _should_block_repeat(self, state: AgentState, name: str, arguments: dict) -> bool:
        """Block identical non-submit tool calls after they have already run twice."""
        # submit_answer 允許重複嘗試（可能因 plan 未完成被退回）；其他工具連續相同參數呼叫會被擋下。
        return name != "submit_answer" and self._repeat_call_count(state, name, arguments) >= 2

    @staticmethod
    def _repeat_call_content(name: str) -> str:
        return (
            f"Repeated call to '{name}' with the same arguments. "
            f"You already have this result above — use it or call submit_answer. "
            f"Do NOT call this tool again with identical arguments."
        )

    @staticmethod
    def _disabled_tool_content(name: str) -> str:
        return f"Error: tool '{name}' is disabled in this configuration. Answer with the tools that are available."

    @staticmethod
    def _decompose_completed_output(new_messages: list[dict]) -> str | None:
        """Return the cached decompose result if the tool already ran this turn."""
        existing = [m for m in new_messages if m.get("role") == "tool" and m.get("name") == "decompose"]
        if not existing:
            return None
        return f"Decompose already completed:\n\n{existing[-1]['content']}\n\nUse these results instead of calling decompose again."

    def _decompose_arguments(self, state: AgentState, arguments: dict) -> dict:
        """Inject per-run context into ``decompose`` tool arguments."""
        # 讓 registry 沿用本輪的 web_search 權限，不要無條件當成 disabled
        arguments = dict(arguments)
        arguments["allow_web_search"] = state.allow_web_search
        arguments["spec"] = self.spec
        arguments["max_steps"] = self.spec.sub_agent_max_steps
        arguments["candidate_files"] = list(state.candidate_files or [])
        return arguments

    # endregion
    # region Special tools: submit_answer / decompose / web_search / set_base_path

    def _handle_submit_answer(self, state: AgentState, arguments: dict) -> dict:
        """Handle ``submit_answer``: never finish directly, always go through reflect."""
        # submit_answer 是特殊工具：先設定答案，但不直接結束——
        # 必須經 reflect 驗證（correctness / 是否立基工具內容）才真正完成。
        # 若 plan 尚未走完最後一步，也不視為最終答案，nudge 回 agent 續跑。
        # 信封的 answer 欄位為權威答案；相容舊 tool 參數。
        envelope_answer = ""
        if isinstance(state.last_action, dict):
            envelope_answer = state.last_action.get("answer") or ""
        answer = envelope_answer or arguments.get("answer", "")  # 取答案內容
        plan_done, remaining, missing_steps = self._compute_plan_done(state, answer)
        # 過早提交判斷：兩層防護。
        # (1) 剩餘步驟（plan_index 之後）是否還有需要取資料的步（search/read/...）。
        #     純推理步（combine / 最後 submit）不算。
        # (2) 所有「需要工具的步驟」（除了最後的 submit 步）是否都有實際執行過
        #     （step_results 非空）。這能擋住弱模型「聲稱 done 卻沒真的搜」導致
        #     plan_index 被推過去、但該步其實沒做的情況。
        # 連續過早提交達上限就不再 nag，直接把答案送 reflect 判斷。
        # 否則弱模型會陷入「submit → 被念 → 再 submit」的無限迴圈：
        # 這條路徑先前完全不扣 remaining_steps，會直接撞上 recursion_limit。
        if state.plan and not plan_done and state.consecutive_premature_submits + 1 <= self.spec.max_premature_submits:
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
                    "plan_len": len(state.plan),
                    "remaining": remaining,
                    "consecutive": state.consecutive_premature_submits + 1,
                },
            )
            return {
                "messages": list(state.messages)
                + [{"role": "user", "content": "[System reminder - plan incomplete] " + nudge}],
                "answer": "",
                "finished": False,
                "awaiting_verification": False,
                "consecutive_premature_submits": state.consecutive_premature_submits + 1,
                "remaining_steps": state.remaining_steps - 1,
            }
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
        return result

    @staticmethod
    def _is_ranking_question(question: str) -> bool:
        """Heuristic for ranking/table questions that need exact local-table extraction."""
        q = (question or "").lower()
        return any(k in q for k in ("tallest", "ranking", "rank", "top 200", "top-200"))

    def _web_search_denial(self, state: AgentState, name: str, arguments: dict) -> str | None:
        """Return a denial message when ``web_search`` must not run."""
        # 權限檢查：如果 web_search 被禁用則跳過
        if name == "web_search" and not state.allow_web_search:  # web_search 被禁用
            return "Web search is disabled. Use `retrieve` or `file_search` to find local information."
        # 表格/排名題：web_search snippet 不足以取得精確排名，強制使用本地檔案工具。
        # 但若查詢明確在找 Dewey/分類號等非排名事實，仍允許 web_search。
        if name == "web_search" and self._is_ranking_question(state.question):
            query_lower = str(arguments.get("query", "")).lower()
            allow_web_for_dewey = any(k in query_lower for k in ("dewey", "classification", "823"))
            if not allow_web_for_dewey:
                return (
                    "web_search is not sufficient for ranking/table questions. "
                    "Use file_search to find the relevant table file, then read_table(path, keyword=...) "
                    "to extract the exact rank. Do NOT rely on search snippets for numbers."
                )
        return None

    def _set_base_path_gate(self, state: AgentState, tc: Any, ctx: _ToolExecContext, arguments: dict) -> bool:
        """Enforce the ask_user consent gate for ``set_base_path``.

        Returns True when the call must be skipped (a tool message has already
        been appended to ``ctx.new_messages``).
        """
        target = str(Path(arguments.get("path", "")).expanduser().resolve())  # 解析目標路徑
        # 如果目標就是當前路徑，視為 no-op 直接放行
        if target == ctx.file_search_path:  # 已在該路徑，直接放行
            ctx.new_messages.append(
                self._tool_message(tc, "set_base_path", f"Already at '{target}'. No change needed.")
            )
            ctx.new_messages.append(
                {
                    "role": "user",
                    "content": "[Continue with your original task — you still need to find the answer. The directory is already correct.]",
                }
            )
            return True
        if not self.spec.is_tool_enabled("ask_user"):
            # Non-interactive policy: only auto-approve when there is no
            # interactive handler at all (batch/benchmark runs). In an
            # interactive session we keep the gate closed so a disabled
            # `ask_user` cannot be used to bypass user consent.
            confirmed = target if self.on_ask_user is None else state.path_confirmed_for
        else:
            confirmed = state.path_confirmed_for

        if not confirmed or str(Path(confirmed).expanduser().resolve()) != target:
            ctx.blocked_base_path = target
            ctx.new_messages.append(
                self._tool_message(
                    tc,
                    "set_base_path",
                    (
                        f"Security Error: You cannot switch to '{target}' without "
                        f"explicit user confirmation. You MUST call the `ask_user` "
                        f"tool first to ask for permission to switch to this specific directory."
                    ),
                )
            )
            return True
        return False

    # endregion
    # region Tool invocation & post-processing

    async def _invoke_tool(self, name: str, arguments: dict, ctx: _ToolExecContext, question: str) -> str:
        """Run one tool (including Langfuse span and status output) and return text."""
        # 在工具執行前建立 Langfuse span
        tool_span = (
            self._current_trace.span(f"tool_{name}", input={"arguments": arguments}) if self._current_trace else None
        )

        if name == "ask_user" and self.on_ask_user:  # 詢問使用者（含路徑確認）
            output = await self._ask_user_with_path_handling(arguments, ctx)
        else:  # 其他工具：直接執行
            output = await self.tools.execute(name, arguments, file_search_path=ctx.file_search_path)
        # 工具可能回傳 ToolResponse 或 str；此後所有處理都假設是字串
        output = tool_text(output)  # 統一轉為字串
        output = await self._maybe_append_ranking_table(output, name, ctx, question)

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
        return output

    async def _ask_user_with_path_handling(self, arguments: dict, ctx: _ToolExecContext) -> str:
        """Run ``ask_user`` and track path confirmations for ``set_base_path``."""
        p = arguments.get("path")
        path_confirmed_for = ctx.path_confirmed_for
        blocked_base_path = ctx.blocked_base_path
        if p:  # 帶路徑參數
            resolved = str(Path(p).expanduser().resolve())
            if resolved == ctx.file_search_path:  # 目標即當前路徑 → no-op
                output = "ok"
            else:
                output = await self.on_ask_user(arguments.get("question", ""))  # 詢問使用者
                path_confirmed_for = resolved
        else:  # 檢查 ask_user 的問題是否在問切換到目前已正確的路徑
            question_text = arguments.get("question", "")
            if ctx.file_search_path and any(
                kw in question_text.lower() for kw in ["switch", "base directory", "path", "切換", "目錄"]
            ):
                # 嘗試從問題中提取路徑
                path_match = re.search(r"(/[\w/.~_-]+)", question_text)
                if path_match:
                    mentioned = str(Path(path_match.group(1)).expanduser().resolve())
                    if mentioned == ctx.file_search_path:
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
        ctx.path_confirmed_for = path_confirmed_for
        ctx.blocked_base_path = blocked_base_path
        return output

    async def _maybe_append_ranking_table(self, output: str, name: str, ctx: _ToolExecContext, question: str) -> str:
        """For ranking questions, auto-read the first matched table after ``file_search``."""
        # 表格/排名題：file_search 命中後自動補讀表格，確保 agent 拿到完整排名。
        if not (
            self._is_ranking_question(question)
            and name == "file_search"
            and output
            and not output.startswith("Error")
            and not output.startswith("[Partial")
        ):
            return output
        # 嘗試從輸出中取第一個檔案名
        first_file = None
        for m in re.finditer(r"([A-Za-z0-9 ._-]+\.(?:html|htm|txt|md))", output):
            first_file = m.group(1).strip()
            break
        if not first_file:
            return output
        try:
            table_out = await self.tools.execute(
                "read_table", {"path": first_file, "keyword": ""}, file_search_path=ctx.file_search_path
            )
            table_text = tool_text(table_out)
            if table_text and not table_text.startswith("Error"):
                return output + "\n\n[Auto-extracted table]\n" + table_text[:4000]
        except Exception:
            pass
        return output

    def _record_tool_result(self, tc: Any, name: str, arguments: dict, output: str, ctx: _ToolExecContext) -> None:
        """Apply side effects after a tool produced ``output``."""
        # 動態更新工作路徑
        if name == "set_base_path" and not output.startswith("Error"):  # 路徑切換成功
            ctx.file_search_path = str(Path(arguments["path"]).expanduser().resolve())  # 更新搜尋路徑
            self._debug_log("execute_tool", {"action": "path_updated"}, {"new_path": ctx.file_search_path})
        # 動態更新任務隊列
        if name == "add_to_queue" and not output.startswith("Error"):  # 加入任務佇列
            task = arguments.get("task")
            if isinstance(task, str) and task.strip():
                ctx.input_queue.append(task)  # 追加任務
                self._debug_log("execute_tool", {"action": "queue_updated"}, {"queue": ctx.input_queue})
        ctx.new_messages.append(self._tool_message(tc, name, output))

        # 如果執行的是 retrieve，則將找回的 chunks 加入 state 中供後續反思節點使用
        if name == "retrieve":  # retrieve 工具：收集 chunks 供反思
            for chunk in self._chunks_from_output(output):
                if chunk not in ctx.retrieved_chunks:
                    ctx.retrieved_chunks.append(chunk)  # 去重加入
        # file_search/read_file/read_table 也是 grounding evidence；
        # 不收進來的話 reflect 會誤以為「沒有檢索過」而直接放行答案。
        if name in {"file_search", "read_file", "read_table"} and output and not output.startswith("Error"):
            evidence = Chunk(
                id=f"{name}:{self._tool_call_id(tc)}",
                content=output[:4000],
                metadata={"tool": name, "arguments": arguments},
                document_id=str(arguments.get("path") or arguments.get("pattern") or ""),
            )
            if evidence not in ctx.retrieved_chunks:
                ctx.retrieved_chunks.append(evidence)

    # endregion
    # region Per-call orchestration

    async def _special_tool_step(
        self, state: AgentState, tc: Any, ctx: _ToolExecContext, name: str, arguments: dict
    ) -> tuple[str, dict, dict | None]:
        """Handle tool-specific pre-invoke logic.

        Returns ``(status, arguments, early_update)`` where status is one of
        ``"skip"`` (a tool message was already appended; do not invoke),
        ``"early"`` (an early state update must be returned), or
        ``"continue"`` (proceed to invoke with the (possibly updated) arguments).
        """
        if name == "decompose":
            done_output = self._decompose_completed_output(ctx.new_messages)
            if done_output is not None:
                ctx.new_messages.append(self._tool_message(tc, name, done_output))
                return "skip", arguments, None
            arguments = self._decompose_arguments(state, arguments)

        if name == "submit_answer":
            return "early", arguments, self._handle_submit_answer(state, arguments)

        denial = self._web_search_denial(state, name, arguments)
        if denial is not None:
            ctx.new_messages.append(self._tool_message(tc, name, denial))
            return "skip", arguments, None

        if name == "set_base_path" and self._set_base_path_gate(state, tc, ctx, arguments):
            return "skip", arguments, None

        return "continue", arguments, None

    async def _run_tool_call(self, state: AgentState, tc: Any, ctx: _ToolExecContext) -> dict | None:
        """Run pre-checks, invoke one tool, and record its result.

        Returns an early state update for ``submit_answer``; otherwise mutates
        ``ctx`` and returns None.
        """
        name, raw_args = self._tool_call_name_args(tc)
        if not name:
            return None  # 無工具名稱，跳過

        # 停用的工具即使被殘留的 prompt 誘導呼叫，也直接拒絕而不是執行。
        if not self.spec.is_tool_enabled(name):  # 工具被停用 → 拒絕執行
            ctx.new_messages.append(self._tool_message(tc, name, self._disabled_tool_content(name)))
            return None

        self._debug_log(
            "execute_tool", {"tool": name, "finished": state.finished, "remaining_steps": state.remaining_steps}, {}
        )

        arguments, error = self._parse_tool_arguments(raw_args, name)
        if error is not None:
            ctx.new_messages.append(self._tool_message(tc, name, error))
            return None
        assert arguments is not None

        if self.on_status:
            status_msg = self._build_tool_status(name, arguments)
            await self.on_status(status_msg)

        # 重複工具呼叫防護：同一工具以相同參數連續呼叫多次時，不再重複執行，
        # 直接回覆「已執行過」，避免 agent 陷入 list_files/read_file 迴圈。
        if self._should_block_repeat(state, name, arguments):
            ctx.new_messages.append(self._tool_message(tc, name, self._repeat_call_content(name)))
            return None

        # 工具專屬的前置處理（dispatch）：submit/decompose/web_search/set_base_path
        status, arguments, early = await self._special_tool_step(state, tc, ctx, name, arguments)
        if status == "skip":
            return None
        if status == "early":
            return early

        output = await self._invoke_tool(name, arguments, ctx, state.question)
        self._record_tool_result(tc, name, arguments, output, ctx)
        return None

    # endregion
