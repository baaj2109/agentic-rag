from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable

from agentic_rag.agent.prompts import SYSTEM_PROMPT
from agentic_rag.agent.graph_spec import GraphSpec, apply_tool_policy, resolve_spec
from agentic_rag.agent.tools.registry import ToolRegistry
from agentic_rag.agent.tools.response import tool_text
from agentic_rag.llm.client import LLMClient

# 思考型模型（qwen3.5 / gemma / gpt-oss 系）有時把 channel 標記或推理片段
# 當成 content 回傳；這些不是答案，不能當成 sub-question 的結果。
_JUNK_ANSWER = re.compile(
    r"<\|?\s*(?:channel|im_start|im_end|think|tool_call|endoftext)\s*\|?>"
    r"|<\s*/?\s*(?:think|thinking|reasoning|tool_call|tool_calls)\s*>",
    re.IGNORECASE,
)
_META_ANSWERS = {
    "thought",
    "thinking",
    "thoughts",
    "analysis",
    "reasoning",
    "ok",
    "okay",
    "sure",
    "yes",
    "no",
    "done",
    "answer",
    "n/a",
    "na",
    "none",
    "null",
    "tool",
    "tool_call",
    "toolcall",
    "function",
    "final",
    "final answer",
}


class SubAgent:  # 單一子問題的迷你 agent
    """A focused mini agent that answers ONE sub-question.

    Uses the same SYSTEM_PROMPT and tools as the original agent, preserving
    its understanding of domain terminology and search strategy. This ensures
    "holder" (defending champion) is not confused with "host" (host nation).
    """

    def __init__(  # 初始化子代理
        self,
        file_search_path: str | None = None,
        on_status: Callable[[str], Awaitable[None]] | None = None,
        label: str = "",
        allow_web_search: bool = False,
        spec: "GraphSpec | None" = None,
    ):
        self.llm = LLMClient()  # LLM 客戶端
        self.tools = ToolRegistry()  # 工具註冊表
        self.file_search_path = file_search_path  # 檔案搜尋根路徑
        self.on_status = on_status  # 狀態回呼
        self.label = label  # 標籤
        self.allow_web_search = allow_web_search  # 是否允許網路搜尋
        self.spec = spec or resolve_spec()  # GraphSpec
        self.evidence: list[str] = []  # 本子問題看到的本地檔案證據（給 reflect 用）
        self._tool_defs = self._build_tools()  # 建立工具定義
        self._system_prompt = apply_tool_policy(  # 套用工具政策
            SYSTEM_PROMPT, self.spec.disabled_tools, {t["function"]["name"] for t in self._tool_defs}
        )

    async def _status(self, msg: str):  # 回報狀態
        if self.on_status:  # 有回呼才通知
            await self.on_status(msg)  # 發送狀態

    def _build_tools(self) -> list[dict]:  # 建立子代理可用工具
        """Build tool definitions — full set matching the original agent."""
        all_defs = self.tools.get_definitions()  # 取得所有工具定義
        # Keep tools relevant for sub-question answering
        allowed = {  # 允許的工具集合
            "file_search",
            "read_file",
            "markitdown",
            "retrieve",
            "list_files",
            "tree",
            "calculator",
            "submit_answer",
        }
        if self.allow_web_search:  # 允許網路搜尋時加入
            allowed.add("web_search")  # 加入 web_search
        # The spec's disabled_tools win over the sub-agent allowlist, so a
        # benchmark can strip a tool globally without editing this file.
        return [  # 過濾工具定義
            t for t in all_defs if t["function"]["name"] in allowed and self.spec.is_tool_enabled(t["function"]["name"])
        ]

    @staticmethod  # 靜態方法
    def _is_usable_answer(text: str) -> bool:  # 判斷答案是否可用
        """Whether *text* can be trusted as the answer to the sub-question.

        Rejects empty output, raw reasoning/channel markup, and bare meta words
        ("thought", "ok", ...) — accepting those would silently poison the
        decompose result and every placeholder filled from it.
        """
        stripped = (text or "").strip()  # 清理文字
        if len(stripped) < 2:  # 太短不是答案
            return False
        if _JUNK_ANSWER.search(stripped):  # 含推理/頻道標記
            return False
        if stripped.strip(" .:!?*_`\"'").lower() in _META_ANSWERS:  # 元詞不是答案
            return False
        return True  # 可用答案

    async def run(self, question: str, max_steps: int = 10, known_facts: str = "") -> str:  # 執行子代理
        """Run a mini agent session to answer a single sub-question.

        Uses the full SYSTEM_PROMPT and tools, just like the original agent.
        This preserves understanding of domain-specific terms (e.g. "holder"
        in football = defending champion, not host).

        Args:
            question: The sub-question to answer.
            max_steps: Maximum LLM calls before giving up.
            known_facts: Answers already collected from earlier sub-questions.
                Supplied when a placeholder in *question* could not be filled,
                so the sub-agent can bridge the gap instead of failing outright.

        Returns:
            The answer string, or an error/empty message.

        Workflow（每步）：
        1. ``llm.generate`` 取得回覆。
        2. ``[LLM API error`` → ``_api_error_step`` 計數；連續兩次失敗直接回傳錯誤。
        3. 有 ``tool_calls`` → ``_submit_answer_result`` 先檢查 submit_answer
           （可用答案直接回傳；不可用記進 ``rejected``），再 ``_run_tool_calls``
           依序 append assistant + 各 tool 結果（順序不可換，否則 API 報錯），
           成功的 file 工具輸出收進 ``self.evidence``（上限 12 則、每則 1200 字）。
        4. 只有文字 → ``_handle_text_only``：短可用文字視為答案；其餘 append
           assistant + user 催促繼續用工具。
        5. 什麼都沒有 → append user 提示 ``submit_answer``。
        6. ``max_steps`` 用盡 → ``_fallback_answer`` 從最後 assistant 訊息回退。
        """
        await self._status(f"Starting: {question[:80]}...")  # 回報開始

        messages: list[dict] = [  # 訊息歷史
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": self._user_content(question, known_facts)},
        ]
        self.evidence = []  # 重置本次子問題的證據
        tool_defs = self._tool_defs  # 工具定義
        api_errors = 0  # API 錯誤計數

        for step in range(max_steps):  # 步驟迴圈
            result = await self.llm.generate(messages, tools=tool_defs)  # 呼叫 LLM
            content = (result.text or "").strip()  # 取得內容
            tool_calls = result.tool_calls  # 工具呼叫

            if content.startswith("[LLM API error"):  # API 錯誤
                api_errors, abort = await self._api_error_step(content, api_errors, max_steps)
                if abort is not None:  # 連續失敗兩次：再重試只是燒步數，直接回報失敗
                    return abort
                messages.append(  # 提示重試
                    {"role": "user", "content": "The previous call failed. Try again with a valid tool call."}
                )
                continue  # 繼續下一步

            # Agent called tools — 先檢查 submit_answer，再執行其餘工具
            if tool_calls:  # 有工具呼叫
                answer, rejected = await self._submit_answer_result(tool_calls)
                if answer is not None:  # submit_answer 給了可用答案 → 直接回傳
                    return answer
                await self._run_tool_calls(result, tool_calls, rejected, messages)
                continue

            # No tool call but has text — agent might be done
            if content:  # 有文字回覆
                answer = await self._handle_text_only(result, content, messages)
                if answer is not None:  # 短且可用的文字視為最終答案
                    return answer
                continue

            # Neither tool call nor text — prompt again
            messages.append({"role": "user", "content": "Call submit_answer with your answer."})  # 提示提交答案

        return self._fallback_answer(messages)  # 步數用盡：從最後 assistant 訊息回退

    # region SubAgent Helpers
    @staticmethod
    def _user_content(question: str, known_facts: str) -> str:
        """組合 sub-agent 的 user message：有 ``known_facts`` 時先注入已知事實。"""
        if known_facts:  # 已知事實注入
            return (  # 組合使用者內容
                "Facts already established from earlier sub-questions — use them, "
                "do not re-derive them:\n"
                f"{known_facts}\n\n"
                f"Now answer this sub-question: {question}"
            )
        return question  # 無已知事實：直接使用問題

    async def _api_error_step(self, content: str, api_errors: int, max_steps: int) -> tuple[int, str | None]:
        """處理 ``[LLM API error`` 回應：計數 + 狀態回報。

        回傳 ``(new_api_errors, abort)``；連續失敗 >=2 時 ``abort`` 是要直接
        回傳的錯誤字串，否則為 ``None``（呼叫端補 retry 訊息後 continue）。
        """
        api_errors += 1  # 增加錯誤計數
        await self._status(f"  ! LLM error ({api_errors}/{max_steps}): {content[:160]}")  # 回報錯誤
        if api_errors >= 2:
            # 同一份 history 連續失敗兩次：再重試只是燒步數，直接回報失敗
            return api_errors, f"(sub-agent LLM error: {content[:200]})"
        return api_errors, None

    async def _submit_answer_result(self, tool_calls: list) -> tuple[str | None, dict[str, str]]:
        """檢查 tool_calls 中的 ``submit_answer``，回傳 ``(answer_or_None, rejected)``。

        - 答案通過 ``_is_usable_answer`` → 回傳 ``(answer, rejected)``，呼叫端直接結束。
        - 答案是思考片段/空字串 → 不算答案，記進 ``rejected`` 讓 tool 階段回駁回訊息。
        """
        rejected: dict[str, str] = {}
        for tc in tool_calls:
            if tc.name != "submit_answer":  # submit_answer 不是真工具
                continue
            try:
                raw_args = tc.arguments
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {}
            answer = (args.get("answer") or "").strip()
            if self._is_usable_answer(answer):  # 答案可用
                await self._status(f"Answer: {answer[:100]}")  # 回報答案
                return answer, rejected
            # 提交的是思考片段／空字串，不算答案：退回繼續搜尋
            await self._status(f"  ! submit_answer got unusable answer ({answer[:60]!r}) — keep searching")
            rejected[tc.id] = (
                "Rejected: that was not a concrete answer. Use the tool results above "
                "to find the specific fact (name / year / number), then call "
                "submit_answer again with only that fact."
            )
        return None, rejected

    async def _run_tool_calls(self, result, tool_calls: list, rejected: dict[str, str], messages: list[dict]) -> None:
        """執行一批 tool_calls 並把結果 append 進 ``messages``。

        組裝順序必須是 assistant → tool(1) → tool(2)…；assistant 訊息只能
        append 一次，且每個 tool_call 都要有對應的 tool 回覆，否則 OpenAI
        相容 API 會因訊息序列不合法而報錯。``submit_answer`` 不在 registry，
        只回駁回訊息；其餘工具真的執行，成功輸出會收進 ``self.evidence``。
        """
        messages.append(result.model_dump())  # 附加 assistant 訊息
        for tc in tool_calls:
            if tc.name == "submit_answer":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": rejected.get(tc.id, "Rejected."),
                        "name": tc.name,
                    }
                )
                continue
            try:
                args = json.loads(tc.arguments) if isinstance(tc.arguments, str) else (tc.arguments or {})
            except json.JSONDecodeError:
                args = {}
            await self._status(f"  ↳ {tc.name}({str(args)[:120]})")  # 回報呼叫
            try:
                resp = await self.tools.execute(tc.name, args, file_search_path=self.file_search_path)  # 執行
                output = tool_text(resp)  # 轉文字
            except Exception as e:  # 工具錯誤
                output = f"Error: {e}"  # 記錄錯誤

            await self._status(f"  ← {tc.name}: {' '.join(output.split())[:240] or '(empty)'}")  # 回報結果
            if (
                tc.name in {"file_search", "read_file", "read_table", "retrieve"}
                and output
                and not output.startswith("Error")
            ):
                if len(self.evidence) < 12:
                    self.evidence.append(output[:1200])  # 保留給 auto_decompose 的 reflect 證據
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": output[:3000], "name": tc.name})

    async def _handle_text_only(self, result, content: str, messages: list[dict]) -> str | None:
        """處理「沒有 tool_call 但有文字」的 assistant 回覆。

        - 不可用文字（思考/頻道殘留）→ append assistant + user 催促用工具，回 ``None``。
        - 短且可用（<=30 詞）→ 視為最終答案，回傳 content。
        - 長文字 → append assistant + user 催促用工具，回 ``None``。
        """
        if not self._is_usable_answer(content):  # 非答案文字
            await self._status(f"  ! non-answer text ({content[:60]!r}) — forcing a tool call")
            messages.append(result.model_dump())
            messages.append(
                {
                    "role": "user",
                    "content": "Your last message was not an answer. Call a tool now (file_search / read_file), then call submit_answer with the specific fact.",
                }
            )
            return None
        if len(content.split()) <= 30:  # 短文字視為答案
            await self._status(f"Answer: {content[:100]}")
            return content
        # Long text without tool call — prompt to use tools
        messages.append(result.model_dump())
        messages.append(
            {
                "role": "user",
                "content": "You must call a tool. Use file_search to find the answer, then submit_answer with the specific fact.",
            }
        )
        return None

    def _fallback_answer(self, messages: list[dict]) -> str:
        """步數用盡時，從最後一則 assistant 訊息回退答案（<=50 詞且可用）。"""
        last_content = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                last_content = msg["content"].strip()
                if last_content:
                    break
        if last_content and self._is_usable_answer(last_content) and len(last_content.split()) <= 50:
            return last_content
        return "(not found within step limit)"

    # endregion
