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

        Workflow：
        1. 沒有 ``tool_calls`` → ``_handle_direct_response``（filler 提醒或候選答案）。
        2. 有 ``tool_calls`` → 建立 ``_ToolExecContext`` 複製本輪可變狀態，
           逐一呼叫 ``_run_tool_call``；``submit_answer`` 會提早回傳 state update。
        3. 全部跑完 → 回傳 messages / retrieved_chunks / path 狀態等 update dict。

        每個 tool_call 的細節（解析、停用、參數、重複防護、特殊工具分派、
        執行、side effect、證據收集）由 ``_run_tool_call`` 與各 helper 分工，
        細節說明在各方法自己的 docstring。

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
        """處理最後一則 assistant 訊息沒有 ``tool_calls`` 的情況。

        - ``content`` 為空 → 回傳 ``{}``，不更新 state。
        - ``content`` 是 filler（ready to proceed / base directory / how can i
          help / correct directory...）且尚未有 ``state.answer`` → 補一則 user
          訊息提醒「還沒回答，要用 file_search/read_file 繼續查」，避免 agent
          只聊天不動手。
        - 其餘一般文字 → 視為候選答案：``answer=content``、``finished=False``、
          ``awaiting_verification=True``，送 reflect 驗證（不直接結束）。
        """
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
        """把 tool call 的 raw arguments 正規化成 ``dict``。

        - 空值 → ``{}``；字串 → ``json.loads``（失敗或非 object → 錯誤訊息）；
          已是 ``dict`` → 複製後回傳；其他型別 → ``parse_json_loose`` 再驗證。

        Returns:
            ``(arguments, None)`` 成功；``(None, error_message)`` 失敗，
            呼叫端把 error_message 包成 tool message 回給 agent。
        """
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
        """計算歷史中「同名 + 同參數」的 tool call 次數（含當前這次）。

        掃描 ``state.messages`` 裡所有 assistant 訊息的 ``tool_calls``，
        支援 OpenAI ``function`` 巢狀格式與扁平 dict 兩種形狀；參數字串
        先 ``json.loads`` 再以排序後的 items tuple 比對。
        """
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
        """同一工具同參數已出現 >=2 次（含當前）就擋下，避免死循環。

        ``submit_answer`` 豁免：它可能被 premature-submit 退回後需要重試。
        其他工具（典型如 ``list_files``/``read_file`` 同參數重複）被擋時
        回覆「已經有這個結果了，不要再用相同參數呼叫」。
        """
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
        """若對話裡已有 ``decompose`` 的 tool result，回傳快取結果擋下重複拆解。

        找 ``role=tool`` 且 ``name=decompose`` 的最後一則訊息，包成
        「Decompose already completed + 舊結果」的提醒；沒有則回 ``None``。
        """
        existing = [m for m in new_messages if m.get("role") == "tool" and m.get("name") == "decompose"]
        if not existing:
            return None
        return f"Decompose already completed:\n\n{existing[-1]['content']}\n\nUse these results instead of calling decompose again."

    def _decompose_arguments(self, state: AgentState, arguments: dict) -> dict:
        """注入 decompose 需要的 per-run 上下文（不改原 dict）。

        - ``allow_web_search``：沿用本輪權限，不要無條件當 disabled。
        - ``spec`` / ``max_steps``：SubAgent 的執行規格與步數上限。
        - ``candidate_files``：planner discover 撈到的候選檔名，
          讓每個 SubAgent 不用從零重新找檔案。
        """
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
        """處理 ``submit_answer``：永遠不直接結束，候選答案一律送 reflect 驗證。

        流程：
        1. 取答案：``state.last_action["answer"]``（動作信封的權威值）優先，
           沒有才用 ``arguments["answer"]``（相容舊 tool 參數）。
        2. ``_compute_plan_done`` 判斷 plan 是否真的走完（含「聲稱 done 但
           該步其實沒呼叫工具」的防護，見 ``step_results``）。
        3. plan 沒走完且 ``consecutive_premature_submits`` 未達上限 →
           回一則 ``[System reminder - plan incomplete]`` user nudge 列出還需要
           工具資料的步驟；``answer=""``、``finished=False``、
           ``awaiting_verification=False``、計數 +1、扣一步後**早退**。
        4. 超過上限 → debug log 後照常走 best-effort，把答案交給 reflect。
        5. 通過 → ``answer=...``、``finished=False``（等 reflect）、
           ``awaiting_verification=True``、``consecutive_premature_submits=0``、
           ``remaining_steps-1``。
        """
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
        """排名/表格題啟發式：這類題需要本地表格的精確抽取，web_search snippet 不夠。"""
        q = (question or "").lower()
        return any(k in q for k in ("tallest", "ranking", "rank", "top 200", "top-200"))

    def _web_search_denial(self, state: AgentState, name: str, arguments: dict) -> str | None:
        """``web_search`` 不該執行時回傳 denial 訊息，否則回 ``None``。

        兩種情況會擋：
        1. ``state.allow_web_search`` 為 False（benchmark/本地限定模式）。
        2. 題目是排名/表格題（``_is_ranking_question``）→ snippet 拿不到精確
           排名，逼 agent 改用 ``file_search`` 找表格檔 + ``read_table`` 抽列。
           例外：query 明確在找 Dewey/分類號等非排名事實仍放行。
        其他工具一律不擋（回 ``None``）。
        """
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
        """``set_base_path`` 的使用者同意安全柵欄。

        Returns:
            True 表示這次呼叫要跳過（已 append 對應 tool message 到
            ``ctx.new_messages``）；False 表示放行繼續執行。

        規則：
        - 目標已是 ``ctx.file_search_path`` → 視為 no-op，回「Already at」+
          user 提醒「目錄已正確，繼續原任務」。
        - 需要 ``ask_user`` 同意：目標必須等於 ``state.path_confirmed_for``。
          ``ask_user`` 工具被停用時只有 ``self.on_ask_user is None``
          （batch/benchmark 無互動 handler）才自動確認；互動模式下即使
          ``ask_user`` 被停用也不放行，防止繞過使用者同意。
        - 未確認 → 設 ``ctx.blocked_base_path = target`` 並回 Security Error，
          要求先用 ``ask_user`` 詢問。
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
        """真正執行一個工具並回傳文字結果（含 Langfuse span 與狀態輸出）。

        流程：
        1. 建 Langfuse span ``tool_{name}``（有 trace 時）。
        2. ``ask_user`` 且有 ``on_ask_user`` handler →
           ``_ask_user_with_path_handling``（額外追蹤路徑確認）；
           其他工具 → ``tools.execute``（registry 會注入 ``base_path``、
           file_search 的 ``pattern/query`` 相容、decompose 額外參數，
           ``retrieve`` 才 lazy 建 VectorStore）。
        3. ``tool_text`` 把 ToolResponse/str 統一成字串。
        4. ``_maybe_append_ranking_table``：排名題的 ``file_search`` 成功時
           自動補跑 ``read_table``。
        5. ``span.end`` + ``on_status`` 印出 ``← name: preview``；
           ``file_search`` 成功再印 ``_format_search_result_summary`` 摘要。
        """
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
        """執行 ``ask_user`` 並同步追蹤 ``set_base_path`` 需要的路徑確認狀態。

        - ``arguments.path`` 存在：解析成絕對路徑；等於目前
          ``file_search_path`` → 直接回 ``"ok"``（no-op）；否則真的詢問
          使用者，並把該路徑記為 ``path_confirmed_for``。
        - 沒有 ``path``：若問題文字含 switch/base directory/path/切換/目錄
          等關鍵字，嘗試用 regex 抓 ``/...`` 路徑比對；提到的路徑等於目前
          路徑 → ``"ok"``，否則照常詢問並記 ``path_confirmed_for``。
        - 若有 ``blocked_base_path``（之前被柵欄擋下的路徑）且使用者回答
          ``ok/yes/y/確認/是`` → 把 ``blocked_base_path`` 轉記為
          ``path_confirmed_for`` 並清掉 blocked。
        """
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
        """排名題的 ``file_search`` 成功時，自動對第一個命中檔案補跑 ``read_table``。

        目的：``file_search`` 只回 snippet，排名題需要表格的完整列才能答對；
        自動抽取可省一輪 agent 決策。條件：題目是排名題 + 工具是
        ``file_search`` + 輸出非空/Error/``[Partial``；從輸出抓第一個
        ``*.html/htm/txt/md`` 檔名，``read_table(path, keyword="")`` 成功就把
        ``[Auto-extracted table]`` + 前 4000 字接在原輸出後面。
        """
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
        """工具執行後的 side effect 與結果記錄（只改 ``ctx``，不直接動 state）。

        - ``set_base_path`` 成功 → ``ctx.file_search_path`` 更新為新絕對路徑。
        - ``add_to_queue`` 成功 → ``arguments.task`` 非空字串加入
          ``ctx.input_queue``。
        - 一律 append ``role=tool`` message（``tool_call_id``/``content``/
          ``name``）回對話。
        - ``retrieve`` → ``_chunks_from_output`` 拆回 ``Chunk`` 去重加入
          ``ctx.retrieved_chunks``。
        - ``file_search / read_file / read_table`` 成功 → 包成 ``Chunk``
          （content 前 4000 字、metadata 記 tool+arguments）加入
          ``retrieved_chunks``。這是讓 reflect 看得到本地檔案證據的關鍵：
          沒收進來的話 reflect 會誤以為「沒有檢索過」而直接放行答案。
        """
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
        """工具專屬的前置處理（invoke 之前的分派層）。

        依序檢查：
        1. ``decompose``：已完成過 → append 快取結果並回 ``skip``；
           否則注入 ``_decompose_arguments`` 的 per-run 上下文後 ``continue``。
        2. ``submit_answer`` → ``_handle_submit_answer`` 產生 state update，
           回 ``early``（呼叫端直接回傳，不再執行工具）。
        3. ``_web_search_denial`` 命中 → append denial tool message，回 ``skip``。
        4. ``set_base_path`` 被 ``_set_base_path_gate`` 擋下 → 回 ``skip``。
        5. 其他 → ``continue``，用（可能被 decompose 更新過的）arguments 繼續。

        Returns:
            ``(status, arguments, early_update)``：``status`` 為 ``"skip"``
            （tool message 已 append，不執行）、``"early"``（early_update 是
            要直接回傳的 state update）、``"continue"``（放行 invoke）。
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
        """單一 tool_call 的完整流程：前置檢查 → 特殊工具分派 → 執行 → 記錄。

        依序：``_tool_call_name_args`` 解析名稱（無名稱跳過）→
        ``spec.is_tool_enabled`` 停用檢查 → debug log →
        ``_parse_tool_arguments``（JSON 錯誤回 tool message）→
        ``on_status`` 狀態顯示 → ``_should_block_repeat`` 重複防護 →
        ``_special_tool_step`` 分派（``skip`` 跳過 / ``early`` 直接回傳
        state update / ``continue`` 繼續）→ ``_invoke_tool`` 執行 →
        ``_record_tool_result`` side effect + evidence 收集。

        Returns:
            ``submit_answer`` 的 early state update；其他情況 mutate ``ctx``
            並回 ``None``。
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
