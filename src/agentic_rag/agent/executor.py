from __future__ import annotations

import json
import re
from pathlib import Path

from agentic_rag.agent.tools.response import tool_text
from agentic_rag.models.schemas import AgentState, Chunk


class ExecutorMixin:
    async def _execute_tool(self, state: AgentState) -> dict:
        """Execute all tool calls in the last message and collect results.

        Args:
            state: Current agent state.

        Returns:
            dict: Updated state with tool outputs and incremented step counter.
        """
        last = state.messages[-1]  # 取最後一則訊息
        tool_calls = last.get("tool_calls", [])  # 取工具呼叫清單
        if not tool_calls:  # 無工具呼叫，檢查是否為直接回答
            # 如果沒有明確的 tool_calls 但有內容，且內容不含工具格式
            content = last.get("content", "").strip()  # 取訊息內容
            if content:  # 檢查是否為 filler 回應（非真正的答案，如路徑確認等）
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

        new_messages = list(state.messages)  # 複製訊息列表
        updated_chunks = list(state.retrieved_chunks)  # 複製已檢索 chunks
        file_search_path = state.file_search_path  # 當前搜尋路徑
        input_queue = list(state.input_queue)  # 輸入佇列
        path_confirmed_for = state.path_confirmed_for  # 已確認路徑
        blocked_base_path = state.blocked_base_path  # 被阻擋的路徑
        for tc in tool_calls:  # 逐一執行工具呼叫
            if isinstance(tc, dict):
                # Handle both OpenAI format ({"function": {"name": ...}}) and flattened ToolCall format ({"name": ...})
                if "function" in tc:  # OpenAI 格式
                    fn = tc["function"]
                    name = fn["name"]
                    raw_args = fn.get("arguments", "{}")
                else:  # 扁平格式
                    name = tc.get("name")
                    raw_args = tc.get("arguments", "{}")
            else:  # 物件格式
                name = getattr(tc, "name", None)
                raw_args = getattr(tc, "arguments", "{}")
            if not name:
                continue  # 無工具名稱，跳過

            # 停用的工具即使被殘留的 prompt 誘導呼叫，也直接拒絕而不是執行。
            if not self.spec.is_tool_enabled(name):  # 工具被停用 → 拒絕執行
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
                    raw_args = "{}"  # 空參數預設為空物件
                arguments = json.loads(raw_args)  # 解析 JSON 參數
            except json.JSONDecodeError as e:  # JSON 解析失敗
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
            _call_sig = (name, tuple(sorted((arguments or {}).items())))  # 呼叫簽章（工具名 + 參數）
            # 更精確的重複計數：比對 assistant 訊息中的 tool_calls
            _repeat_count = 0  # 重複呼叫計數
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
                arguments["candidate_files"] = list(state.candidate_files or [])

            # submit_answer 是特殊工具：先設定答案，但不直接結束——
            # 必須經 reflect 驗證（correctness / 是否立基工具內容）才真正完成。
            # 若 plan 尚未走完最後一步，也不視為最終答案，nudge 回 agent 續跑。
            if name == "submit_answer":  # 提交答案（特殊處理，需反思驗證）
                # 信封的 answer 欄位為權威答案；相容舊 tool 參數。
                envelope_answer = ""
                if isinstance(state.last_action, dict):
                    envelope_answer = state.last_action.get("answer") or ""
                answer = envelope_answer or arguments.get("answer", "")  # 取答案內容
                plan_len = len(state.plan)  # 計劃長度                # 過早提交判斷：兩層防護。
                # (1) 剩餘步驟（plan_index 之後）是否還有需要取資料的步（search/read/...）。
                #     純推理步（combine / 最後 submit）不算。
                # (2) 所有「需要工具的步驟」（除了最後的 submit 步）是否都有實際執行過
                #     （step_results 非空）。這能擋住弱模型「聲稱 done 卻沒真的搜」導致
                #     plan_index 被推過去、但該步其實沒做的情況。
                plan_done, remaining, missing_steps = self._compute_plan_done(
                    state, answer
                )  # 計算計劃完成狀態                # 連續過早提交達上限就不再 nag，直接把答案送 reflect 判斷。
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
            if name == "web_search" and not state.allow_web_search:  # web_search 被禁用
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
            if name == "set_base_path":  # 設定基礎搜尋路徑（需安全檢查）
                target = str(Path(arguments.get("path", "")).expanduser().resolve())  # 解析目標路徑
                # 如果目標就是當前路徑，視為 no-op 直接放行
                if target == file_search_path:  # 已在該路徑，直接放行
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
            if name == "ask_user" and self.on_ask_user:  # 詢問使用者（含路徑確認）
                # 如果 ask_user 帶了 path 參數，且該路徑等於當前路徑 → no-op
                p = arguments.get("path")
                if p:  # 帶路徑參數
                    resolved = str(Path(p).expanduser().resolve())
                    if resolved == file_search_path:  # 目標即當前路徑 → no-op
                        output = "ok"
                    else:
                        output = await self.on_ask_user(arguments.get("question", ""))  # 詢問使用者
                        path_confirmed_for = resolved
                else:  # 檢查 ask_user 的問題是否在問切換到目前已正確的路徑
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
            else:  # 其他工具：直接執行
                output = await self.tools.execute(
                    name, arguments, file_search_path=file_search_path
                )  # 呼叫 ToolRegistry
            # 工具可能回傳 ToolResponse 或 str；此後所有處理都假設是字串
            output = tool_text(output)  # 統一轉為字串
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
            if name == "set_base_path" and not output.startswith("Error"):  # 路徑切換成功
                file_search_path = str(Path(arguments["path"]).expanduser().resolve())  # 更新搜尋路徑
                self._debug_log("execute_tool", {"action": "path_updated"}, {"new_path": file_search_path})
            # 動態更新任務隊列
            if name == "add_to_queue" and not output.startswith("Error"):  # 加入任務佇列
                task = arguments.get("task")
                if isinstance(task, str) and task.strip():
                    input_queue.append(task)  # 追加任務
                    self._debug_log("execute_tool", {"action": "queue_updated"}, {"queue": input_queue})
            new_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output, "name": name})

            # 如果執行的是 retrieve，則將找回的 chunks 加入 state 中供後續反思節點使用
            if name == "retrieve":  # retrieve 工具：收集 chunks 供反思
                for chunk in self._chunks_from_output(output):
                    if chunk not in updated_chunks:
                        updated_chunks.append(chunk)  # 去重加入
            # file_search/read_file/read_table 也是 grounding evidence；
            # 不收進來的話 reflect 會誤以為「沒有檢索過」而直接放行答案。
            if name in {"file_search", "read_file", "read_table"} and output and not output.startswith("Error"):
                evidence = Chunk(
                    id=f"{name}:{tc.get('id', '')}",
                    content=output[:4000],
                    metadata={"tool": name, "arguments": arguments},
                    document_id=str(arguments.get("path") or arguments.get("pattern") or ""),
                )
                if evidence not in updated_chunks:
                    updated_chunks.append(evidence)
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
