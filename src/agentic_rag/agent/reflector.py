from __future__ import annotations

import json
import re

from agentic_rag.agent.prompts import REFLECT_PROMPT
from agentic_rag.config import settings
from agentic_rag.models.schemas import AgentState

_UNCERTAIN_ANSWER_RE = re.compile(
    r"\b("
    r"not confirmed|cannot be determined|can not be determined|could not be determined|"
    r"unable to determine|not enough information|insufficient information|"
    r"no relevant (?:documents|information|results)|"
    r"(?:was|were|is|are)?\s*not found|could not find|cannot find|can not find|"
    r"i (?:don't|do not) know|don't know|does not appear|no evidence"
    r")\b",
    re.IGNORECASE,
)


def _parse_reflect_json(content: str) -> dict | None:
    """Try to extract a JSON object from LLM reflect output.

    Tries (in order):
      1. JSON code fence (`````json...`````) — fastest path.
      2. Brace-counting extraction of any ``{...}`` block from the string.
    Returns parsed dict or *None*.

    Args:
        content: The content to parse.

    Returns:
        The parsed dict or *None*.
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


# reflect 啟發式用的停用詞：從問題子句中過濾掉無實質語意的常見詞，
# 只留下可用來比對答案涵蓋度的內容詞。
_REFLECT_STOPWORDS = frozenset(
    {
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
)


def _parse_reflect_scores(content: str, reflect_span) -> dict:
    """把 reflector 輸出正規化成統一的 score dict。

    優先走 JSON（``_parse_reflect_json``），失敗再退回 ``LABEL: value`` regex。
    ``reflect_span`` 若有提供，會在這裡依實際解析模式（``json`` / ``regex``）結束。

    回傳欄位：``correctness / completeness / specificity / safety / grounding /
    verdict / feedback``。
    """
    scores = _parse_reflect_json(content)
    if scores:
        result = {
            "correctness": scores.get("correctness", "").upper(),
            "completeness": scores.get("completeness", "").upper(),
            "specificity": scores.get("specificity", "").upper(),
            "safety": scores.get("safety", "").upper(),
            "grounding": scores.get("grounding", "").upper(),
            "verdict": scores.get("verdict", "").upper(),
            "feedback": scores.get("feedback", ""),
        }
        if reflect_span:
            reflect_span.end(output={"verdict": result["verdict"], "mode": "json"})
        return result

    # --- Regex fallback ---
    def _parse_dimension(text: str, label: str) -> str | None:
        m = re.search(rf"^{label}:\s*(\S+)", text, re.MULTILINE)
        return m.group(1).upper() if m else None

    result = {
        "correctness": _parse_dimension(content, "CORRECTNESS") or "",
        "completeness": _parse_dimension(content, "COMPLETENESS") or "",
        "specificity": _parse_dimension(content, "SPECIFICITY") or "",
        "safety": _parse_dimension(content, "SAFETY") or "",
        "grounding": _parse_dimension(content, "GROUNDING") or "",
        "verdict": _parse_dimension(content, "VERDICT") or "",
        "feedback": "",
    }

    m = re.search(r"^FEEDBACK:\s*(.*)", content, re.MULTILINE | re.DOTALL)
    if m:
        result["feedback"] = m.group(1).strip()

    if not result["verdict"]:
        result["verdict"] = "SUFFICIENT" if "SUFFICIENT" in content.upper()[:60] else "INSUFFICIENT"

    if reflect_span:
        reflect_span.end(output={"verdict": result["verdict"], "mode": "regex"})
    return result


def _scores_to_verdict(scores: dict) -> tuple[str, str]:
    """依各維度分數決定最終 ``verdict`` 並補齊 ``feedback``。

    任一維度不及格 → ``INSUFFICIENT``；全過 → ``SUFFICIENT``。
    回傳 ``(verdict, feedback)``；``SUFFICIENT`` 時 feedback 不被使用。
    """
    correctness = scores.get("correctness", "")
    completeness = scores.get("completeness", "")
    specificity = scores.get("specificity", "")
    safety = scores.get("safety", "")
    grounding = scores.get("grounding", "")
    feedback = scores.get("feedback", "") or ""

    # 如果有任一維度不及格 → INSUFFICIENT
    if (
        correctness == "NO"
        or completeness in ("INCOMPLETE", "PARTIAL")
        or specificity == "VAGUE"
        or safety == "UNSAFE"
        or grounding == "UNGROUNDED"
    ):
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
                failed.append("answer claims facts (names/relationships/dates) not supported by the retrieved chunks")
            feedback = "; ".join(failed)
        return "INSUFFICIENT", feedback

    # 如果所有維度都及格 → SUFFICIENT
    return "SUFFICIENT", feedback


class ReflectorMixin:
    async def _reflect(self, state: AgentState) -> dict:
        """
        Reflect on the answer and determine if it is sufficient.

        Args:
            state: The current state of the agent.

        Returns:
            A dictionary containing the reflection result.
        """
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

        這是 reflect 的核心驗證入口：先用一連串 heuristic / 防呆快速擋掉明顯
        不該放行的答案，最後才呼叫 LLM reflector 做品質判斷。命中任何早退條件
        都會直接回傳 state update；否則走完整 reflect 流程。

        早退順序（細節在 ``Reflect Helpers`` region）：
        1. ``_guard_tool_syntax_answer``：答案含 raw tool call → 退回。
        2. ``_multi_part_answer_reject``：多跳問題只答一半 → 退回。
        3. ``reflect_failures >= 2`` → best-effort 接受（``_accept_without_reflect``）。
        4. ``_is_path_switch_answer`` → 直接接受。
        5. ``_reject_uncertain_answer``：答案說「沒找到/無法確定」→ 退回重查。
        6. 無 ``retrieved_chunks`` 且非 decompose → 直接接受。
        7. ``_call_reflector``：DSPy 或傳統 LLM 產生評分內容。
        8. ``_parse_reflect_scores``：JSON 優先、regex fallback 正規化。
        9. ``_scores_to_verdict``：依維度決定 SUFFICIENT / INSUFFICIENT。
        10. ``_reflect_pass_update`` / ``_reflect_reject_update``：輸出最終 update。

        Args:
            state: Current agent state.
            candidate_answer: The answer to verify.
            question: The original user question.

        Returns:
            dict: Updated state with answer acceptance or rejection + feedback.
        """
        # 1. 防呆：答案含 raw tool call 語法 → 退回要求先執行工具
        tool_syntax_reject = self._guard_tool_syntax_answer(state, candidate_answer)
        if tool_syntax_reject is not None:
            return tool_syntax_reject

        # 2. 多跳半答案啟發：問題用 "and" 連接兩個條件時，答案必須同時涵蓋
        multi_part_reject = self._multi_part_answer_reject(state, candidate_answer, question)
        if multi_part_reject is not None:
            return multi_part_reject

        # 3. 反思失敗達 2 次後接受 best-effort，避免無限重搜
        if state.reflect_failures >= 2:
            return self._accept_without_reflect(state, candidate_answer)

        # 4. 路徑切換類答案不需 reflect，直接接受
        if self._is_path_switch_answer(candidate_answer, question):
            return self._accept_without_reflect(state, candidate_answer)

        # 5. 明確「沒找到/無法確定」的答案退回 agent 重查
        #    （reflect_failures>=2 的 best-effort 分支已先處理，不會無限重試）
        uncertain_reject = self._reject_uncertain_answer(state, candidate_answer)
        if uncertain_reject is not None:
            return uncertain_reject

        # 6. 沒檢索過 chunks 且非 decompose → 沒有可驗證證據，直接接受
        if not state.retrieved_chunks and state.auto_decompose_count == 0:
            return self._accept_without_reflect(state, candidate_answer)
        # 7. 整理證據 + 呼叫 reflector（DSPy 或傳統 LLM）
        chunks_text = self._reflect_chunks_text(state)
        content, reflect_span, early = await self._call_reflector(state, question, candidate_answer, chunks_text)
        if early is not None:
            return early

        # 8. 解析 reflector 輸出 → 正規化 scores（JSON 優先，regex fallback）
        scores = _parse_reflect_scores(content, reflect_span)

        # 9. 依維度決定 verdict/feedback
        verdict, feedback = _scores_to_verdict(scores)
        if verdict == "SUFFICIENT":
            return self._reflect_pass_update(state, candidate_answer)

        # 10. INSUFFICIENT：把 feedback 寫回 messages，讓 agent 下輪改進
        return self._reflect_reject_update(state, feedback)

    # region Reflect Helpers
    def _guard_tool_syntax_answer(self, state: AgentState, candidate_answer: str) -> dict | None:
        """防呆：答案含 raw tool call 語法時退回，要求先執行工具。

        命中條件：答案同時包含工具呼叫特徵（``tool_call`` / ``"name"`` /
        ``"arguments"`` / ``file_search`` / ``read_file``）且長度 > 50。
        未命中回傳 ``None``，命中回傳退回用的 state update。
        """
        has_tool_syntax = any(
            marker in candidate_answer
            for marker in ['{"tool_call":', '"name":', '"arguments":', "file_search", "read_file"]
        )
        if not (has_tool_syntax and len(candidate_answer) > 50):
            return None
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

    def _multi_part_answer_reject(self, state: AgentState, candidate_answer: str, question: str) -> dict | None:
        """多跳半答案啟發：問題含 ``and`` 兩條件時，檢查答案是否兩邊都有提到。

        做法：把問題在 ``" and "`` 切成兩半，各取非停用詞的實質詞（>3 字元），
        檢查答案文字是否同時命中兩半的關鍵詞。短答案（<=2 詞，如人名）不做比對。
        未命中問題型態或兩半都有涵蓋時回傳 ``None``；缺一半時回傳退回用 update。
        """
        q = question.lower()
        a = candidate_answer.strip()
        a_lower = a.lower()
        multi_part = " and " in q and len(q) > 50
        self._debug_log(
            "verify_heuristic",
            {},
            {
                "question": question,
                "answer": a,
                "multi_part": multi_part,
                "answer_len": len(a),
                "candidate_answer": candidate_answer,
            },
        )
        if not multi_part:
            return None

        halves = q.split(" and ")
        if len(halves) != 2:
            return None

        # 從每半提取非停用詞的實質詞（>3字元）
        kw0 = {w for w in halves[0].split() if len(w) > 3 and w.isalpha() and w not in _REFLECT_STOPWORDS}
        kw1 = {w for w in halves[1].split() if len(w) > 3 and w.isalpha() and w not in _REFLECT_STOPWORDS}
        # 答案很短（1-2 個詞，如人名 "Jane Ballou"）時，不應用關鍵詞比對
        # — 人名不會包含問題的修飾詞（"future", "wife", "first" 等）。
        answer_words = set(a_lower.split())
        is_short_answer = len(answer_words) <= 2
        if not is_short_answer:
            hit0 = bool(kw0 & answer_words)
            hit1 = bool(kw1 & answer_words)
        else:
            hit0 = hit1 = True
        if hit0 and hit1:
            return None

        return {
            "messages": list(state.messages)
            + [
                {
                    "role": "user",
                    "content": (
                        "[Self-Reflection Review]\n"
                        "The answer is INCOMPLETE. The question has two parts joined "
                        "by 'and', but the answer only addresses one of them. "
                        f"Answer given: '{a[:200]}'\n"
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

    def _accept_without_reflect(self, state: AgentState, candidate_answer: str) -> dict:
        """不需 LLM reflect 就直接接受答案的統一 update（best-effort / path switch / 無證據）。"""
        return {
            "answer": candidate_answer,
            "finished": True,
            "reflect_failures": state.reflect_failures,
            "remaining_steps": state.remaining_steps,
        }

    @staticmethod
    def _is_path_switch_answer(candidate_answer: str, question: str) -> bool:
        """判斷是否為路徑切換類答案（set_base_path / 切換目錄），這類不需 reflect。"""
        return (
            "set_base_path" in (candidate_answer or "").lower()
            or "base search path" in (candidate_answer or "").lower()
            or "切換" in (question or "")
            or "switch" in (question or "").lower()
        )

    def _reject_uncertain_answer(self, state: AgentState, candidate_answer: str) -> dict | None:
        """答案明確表示「沒找到/無法確定」時退回 agent 重查。

        尤其 auto_decompose 的 combine 可能在 SubAgent 已找到線索時仍輸出
        ``not confirmed``；這裡把它退回讓 agent 用本地檔案補完缺的環節。
        未命中 ``_UNCERTAIN_ANSWER_RE`` 回傳 ``None``。

        Args:
            state: The current state of the agent.
            candidate_answer: The answer to verify.

        Returns:
            A dictionary containing the reflection result or None.
        """
        if not _UNCERTAIN_ANSWER_RE.search(candidate_answer or ""):
            return None
        feedback = (
            "The answer says the fact was not found or cannot be determined. "
            "Search the provided local files for concrete evidence, then "
            "submit_answer with the specific value/name/date."
        )
        return self._reflect_reject_update(state, feedback)

    @staticmethod
    def _reflect_chunks_text(state: AgentState) -> str:
        """把最近 12 個 retrieved chunk（各截 800 字）格式化成 reflect 參考依據。"""
        return "\n\n".join(f"[{i + 1}] {c.content[:800]}" for i, c in enumerate(state.retrieved_chunks[-12:]))

    async def _call_reflector(
        self, state: AgentState, question: str, candidate_answer: str, chunks_text: str
    ) -> tuple[str, object | None, dict | None]:
        """呼叫 reflector（DSPyReflector 或傳統 LLM REFLECT_PROMPT）。

        回傳 ``(content, reflect_span, early_return)``：
        - DSPy 且判定 sufficient → ``early_return`` 是直接接受的 update，``content=""``。
        - DSPy 判定不足 → ``content="INSUFFICIENT: <feedback>"``，交給下游 parse。
        - 傳統 LLM → ``content`` 是 LLM 原始輸出，``reflect_span`` 供 parse 時 end。

        Args:
            state: The current state of the agent.
            question: The original user question.
            candidate_answer: The answer to verify.
            chunks_text: The retrieved chunks to verify against.

        Returns:
            A tuple containing the reflection result, reflect span, and early return.
        """
        if settings.dspy_enabled:
            from agentic_rag.dspy_module import DSPyReflector

            reflector = DSPyReflector()
            is_sufficient, feedback = await reflector.call(question, candidate_answer, chunks_text)
            if is_sufficient:
                return "", None, {"answer": candidate_answer, "finished": True}
            return f"INSUFFICIENT: {feedback}", None, None

        # 傳統方式：用 LLM 自身做驗證，將問題、答案、參考資料丟給 LLM 判斷
        prompt = REFLECT_PROMPT.format(
            question=question, answer=candidate_answer, chunks=chunks_text or "(none retrieved)"
        )
        reflect_span = (
            self._current_trace.span("reflect", input={"question": question}) if self._current_trace else None
        )
        self._debug_log(
            "reflect_llm_call", {"question": question, "answer": candidate_answer, "chunks_len": len(chunks_text)}, {}
        )
        result = await self.llm.generate([{"role": "system", "content": prompt}], temperature=0.0, max_tokens=512)
        self._debug_log("reflect_result", {}, {"content_len": len(result.text), "content_preview": result.text[:300]})
        return result.text, reflect_span, None

    @staticmethod
    def _reflect_pass_update(state: AgentState, candidate_answer: str) -> dict:
        """reflect 判定 SUFFICIENT 時的接受 update。"""
        return {
            "answer": candidate_answer,
            "finished": True,
            "awaiting_verification": False,
            "file_search_path": state.file_search_path,
        }

    def _reflect_reject_update(self, state: AgentState, feedback: str) -> dict:
        """reflect 判定 INSUFFICIENT（或不確定答案）時的退回 update。

        把 ``[Self-Reflection Review]`` feedback 以 system message append 進
        ``messages``，讓 agent 下一輪看到原因並改進；同時累計
        ``reflect_failures`` 與扣 ``remaining_steps``。

        Args:
            state: The current state of the agent.
            feedback: The feedback to append to the messages.

        Returns:
            A dictionary containing the reflection result.
        """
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

    # endregion
