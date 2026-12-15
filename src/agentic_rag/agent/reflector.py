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


class ReflectorMixin:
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
        if _is_path_switch:
            return self._build_state_update(
                state,
                {
                    "answer": candidate_answer,
                    "finished": True,
                    "reflect_failures": state.reflect_failures,
                    "remaining_steps": state.remaining_steps,
                },
            )
        # 明確說「沒找到/無法確定」的答案不該直接放行——尤其 auto_decompose 的
        # combine 可能在 SubAgent 已找到線索時仍輸出 not confirmed；退回 agent
        # 讓它用本地檔案把缺的那一環補完。reflect_failures>=2 的 best-effort
        # 分支在上面已先處理，所以不會無限重試。
        if _UNCERTAIN_ANSWER_RE.search(candidate_answer or ""):
            feedback = (
                "The answer says the fact was not found or cannot be determined. "
                "Search the provided local files for concrete evidence, then "
                "submit_answer with the specific value/name/date."
            )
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
                "reflect_failures": state.reflect_failures + 1,
                "remaining_steps": state.remaining_steps - 1,
                "file_search_path": state.file_search_path,
            }
        if not state.retrieved_chunks and state.auto_decompose_count == 0:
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
        chunks_text = "\n\n".join(f"[{i + 1}] {c.content[:800]}" for i, c in enumerate(state.retrieved_chunks[-12:]))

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
