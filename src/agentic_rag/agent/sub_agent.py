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
        """
        await self._status(f"Starting: {question[:80]}...")  # 回報開始

        if known_facts:  # 已知事實注入
            user_content = (  # 組合使用者內容
                "Facts already established from earlier sub-questions — use them, "
                "do not re-derive them:\n"
                f"{known_facts}\n\n"
                f"Now answer this sub-question: {question}"
            )
        else:  # 無已知事實
            user_content = question  # 直接使用問題

        messages: list[dict] = [  # 訊息歷史
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_content},
        ]
        self.evidence = []  # 重置本次子問題的證據
        tool_defs = self._tool_defs  # 工具定義
        api_errors = 0  # API 錯誤計數

        for step in range(max_steps):  # 步驟迴圈
            result = await self.llm.generate(messages, tools=tool_defs)  # 呼叫 LLM
            content = (result.text or "").strip()  # 取得內容
            tool_calls = result.tool_calls  # 工具呼叫

            if content.startswith("[LLM API error"):  # API 錯誤  # API 錯誤
                api_errors += 1  # 增加錯誤計數
                await self._status(f"  ! LLM error ({api_errors}/{max_steps}): {content[:160]}")  # 回報錯誤
                if api_errors >= 2:  # 連續失敗
                    # 同一份 history 連續失敗兩次：再重試只是燒步數，直接回報失敗
                    return f"(sub-agent LLM error: {content[:200]})"  # 回報失敗
                messages.append(  # 提示呼叫工具  # 提示重試
                    {"role": "user", "content": "The previous call failed. Try again with a valid tool call."}
                )
                continue  # 繼續  # 繼續迴圈  # 繼續下一步

            # Agent called submit_answer — extract and return
            if tool_calls:  # 有工具呼叫
                rejected: dict[str, str] = {}  # 被拒的 submit_answer
                for tc in tool_calls:  # 執行工具呼叫  # 處理工具呼叫
                    if tc.name == "submit_answer":  # submit_answer 不是真工具  # 提交答案
                        try:  # 執行工具  # 解析工具參數  # 解析參數
                            raw_args = tc.arguments  # 原始參數
                            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args  # 解析 JSON
                        except json.JSONDecodeError:  # 解析失敗  # 解析失敗
                            args = {}  # 空參數  # 空參數
                        answer = (args.get("answer") or "").strip()  # 取得答案
                        if self._is_usable_answer(answer):  # 答案可用
                            await self._status(f"Answer: {answer[:100]}")  # 回報答案
                            return answer  # 回傳答案
                        # 提交的是思考片段／空字串，不算答案：退回繼續搜尋
                        await self._status(
                            f"  ! submit_answer got unusable answer ({answer[:60]!r}) — keep searching"
                        )  # 不可用答案
                        rejected[tc.id] = (  # 記錄拒絕訊息
                            "Rejected: that was not a concrete answer. Use the tool results above "
                            "to find the specific fact (name / year / number), then call "
                            "submit_answer again with only that fact."
                        )

                # Other tool calls — execute them and continue.
                # 組裝順序必須是 assistant → tool(1) → tool(2)…；assistant 訊息
                # 只能 append 一次，且每個 tool_call 都要有對應的 tool 回覆，
                # 否則 OpenAI 相容 API 會因訊息序列不合法而報錯。
                messages.append(result.model_dump())  # 附加 assistant  # 附加 assistant 訊息
                for tc in tool_calls:
                    if tc.name == "submit_answer":
                        # submit_answer 不是真的工具（registry 沒註冊），只回駁回訊息
                        messages.append(  # 提示使用工具  # 回駁 submit_answer
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": rejected.get(tc.id, "Rejected."),
                                "name": tc.name,
                            }
                        )
                        continue  # 繼續  # 跳過
                    try:
                        args = (
                            json.loads(tc.arguments) if isinstance(tc.arguments, str) else (tc.arguments or {})
                        )  # 解析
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
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": output[:3000], "name": tc.name}
                    )  # 附加工具結果
                continue

            # No tool call but has text — agent might be done
            if content:  # 有文字回覆
                if not self._is_usable_answer(content):  # 非答案文字
                    # 思考/頻道殘留，不是答案
                    await self._status(f"  ! non-answer text ({content[:60]!r}) — forcing a tool call")  # 強制工具呼叫
                    messages.append(result.model_dump())  # 附加 assistant
                    messages.append(
                        {
                            "role": "user",
                            "content": "Your last message was not an answer. Call a tool now (file_search / read_file), then call submit_answer with the specific fact.",
                        }
                    )
                    continue
                # Check if it looks like a final answer (short, factual)
                if len(content.split()) <= 30:  # 短文字視為答案
                    await self._status(f"Answer: {content[:100]}")  # 回報答案
                    return content  # 回傳答案
                # Long text without tool call — prompt to use tools
                messages.append(result.model_dump())
                messages.append(
                    {
                        "role": "user",
                        "content": "You must call a tool. Use file_search to find the answer, then submit_answer with the specific fact.",
                    }
                )
                continue

            # Neither tool call nor text — prompt again
            messages.append({"role": "user", "content": "Call submit_answer with your answer."})  # 提示提交答案

        # Exhausted steps — try to extract from last assistant message
        last_content = ""  # 最後內容
        for msg in reversed(messages):  # 反向搜尋
            if msg.get("role") == "assistant" and msg.get("content"):  # assistant 訊息
                last_content = msg["content"].strip()  # 取得內容
                if last_content:  # 有內容
                    break  # 停止搜尋
        if last_content and self._is_usable_answer(last_content) and len(last_content.split()) <= 50:  # 可用答案
            return last_content  # 回傳最後答案
        return "(not found within step limit)"  # 未找到
