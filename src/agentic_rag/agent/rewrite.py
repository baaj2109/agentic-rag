from __future__ import annotations

import logging

from typing import Awaitable, Callable, Literal

from pydantic import BaseModel, Field

from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.agent.rewrite_checks import check_consistency, looks_like_followup as _looks_like_followup

looks_like_followup = _looks_like_followup

logger = logging.getLogger(__name__)

REWRITE_PROMPT = """You are a minimal query-rephrasing assistant.
Your ONLY job is to rephrase the question to resolve pronouns/ambiguity and improve clarity. You must NOT change its meaning, add facts, or reinterpret it.

Rules:
1. **Maintain Context**: Use the conversation history to resolve pronouns ("it", "they") or context.
2. **Handle System Queries**: If the question is about the agent's current state, location, tools, or search path (e.g., "Where are we?", "Current path?"), DO NOT turn it into a general technical tutorial. Keep it focused on the agent's internal state.
3. **Preserve meaning — never swap key terms**: Do not replace a meaning-bearing word with a synonym that changes the intent. "holders" (reigning champion/country that WON the cup) must NOT become "hosted" (host nation); "won" must stay "won"; "mother" must stay "mother"; "maiden name" must stay "maiden name". Only change structure/wording, never the underlying facts the question asks about. If you are unsure whether a swap changes meaning, keep the original word.
4. **Never invent facts or examples**: Do NOT add named entities, dates, clubs, "e.g." clauses, or any information that was NOT in the original question. If the question says "a club from London", do NOT name a specific club or year — leave it general.
5. **Preserve the task on follow-ups — and NEVER turn a confirmation or a meta-question about the conversation into a new research question**:
   - If the input is a continuation or follow-up that refers to a PRIOR question in the history (e.g. "答案是什麼", "我的問題是什麼", "為什麼", "繼續", "what is the answer", "why"), rewrite it as the ORIGINAL task question augmented with the follow-up intent — NEVER collapse it into an unrelated new topic.
   - If the input is a bare confirmation/acknowledgment of the agent's previous answer (e.g. "ok", "OK", "好的", "yes", "對", "繼續", "go on", "and?"), it is NOT a new question. Rewrite it as the ORIGINAL task question (the one still being worked on), so the agent continues that task instead of starting a brand-new search. Do NOT invent a sub-question from the prior answer.
   - **Meta-questions about the conversation are NOT research requests.** If the input asks about what was asked / whether something is "the question" (e.g. "這是我的問題嗎", "這是我問的問題嗎", "is this my question", "你剛問的問題是什麼", "我剛才問了什麼"), it is a clarification about the task, NOT a request to research a new entity. Do NOT extract a subtopic/entity from the history and turn it into a brand-new search question. Output a short directive such as "Continue/clarify the previous task: <ORIGINAL task question>." so the agent re-addresses the original task instead of starting new research.
6. **Distinguish new questions**: A genuinely new question (even a short one) should be rewritten on its own, not anchored to history. But a confirmation/acknowledgment (rule 5) is NEVER a new question.
7. **Output Only**: Return ONLY the rewritten text. No preamble.
8. **Format/translation follow-ups**: If the input is ONLY a request to reformat, translate, or re-present the PREVIOUS answer (e.g. "answer in Chinese", "中文回覆", "in English", "summarize your last answer"), do NOT expand it into a new research question. Output a short directive such as "Re-present the previous answer in Chinese." so the agent reuses the last answer from history instead of searching again.
9. **Never drop time anchors**: If the question contains a time reference ("as of <date>", "the last time <event>", "before <date>", "in <year>"), you MUST keep that exact time reference in the rewritten question. Do NOT delete "as of August 1, 2024" or replace "the last time X won" with "the year X won". The time anchor is part of the meaning.

Conversation History:
{history}

Current search path: {current_path}
If the user is ALREADY at this search path, do NOT rewrite the question into a directory/path-switch request — keep it as the research question it is.

Original Question: {question}
Rewritten Question:"""


# 失敗時把違規理由回饋給 LLM 的重試模板。
RETRY_PROMPT = """The previous attempt was rejected because it changed the meaning of the question.

Rejected attempt: {rejected}
Problems:
{problems}

Rewrite the ORIGINAL question again, fixing exactly those problems. Keep every
named entity, number and time reference from the original question. Do not
introduce anything that is not in the original question or the history. If the
original question is a follow-up, keep the original task question visible in
your rewrite.

Conversation History:
{history}

Current search path: {current_path}

Original Question: {question}
Rewritten Question:"""


VERIFY_PROMPT = """You are auditing a query-rewrite for SEMANTIC DRIFT.

You are given an ORIGINAL question and a REWRITTEN version. The rewrite is only
allowed to rephrase: resolve pronouns, make it self-contained, and improve
clarity. It must ask for EXACTLY the same thing.

Judge the rewrite as CONSISTENT if it preserves:
- the subject/entity being asked about
- the relation being asked about
- any named entities, numbers, dates or time anchors
- the task, for follow-ups ("what is the answer?" must stay about the original task)

Judge it as DRIFTED if it:
- swaps a meaning-bearing term for a near-synonym with a different meaning
  (e.g. "holders" -> "hosted", "mother" -> "maiden name", "first name" -> "maiden name")
- drops a time anchor or a named entity present in the original
- invents a named entity, number, or example not in the original or history
- turns a follow-up / confirmation into a brand-new research question
- turns a research question into a directory / path-switch request

Original question: {question}
Rewritten question: {rewritten}
Heuristic flags: {violations}
Conversation history:
{history}

Return your verdict."""


class RewriteVerdict(BaseModel):
    """Structured verdict from the drift judge."""

    same_intent: bool = Field(
        description="True when the rewrite asks for exactly the same thing as the original question."
    )
    reason: str = Field(default="", description="Short explanation of the verdict.")
    invented: list[str] = Field(default_factory=list, description="Entities/numbers the rewrite added.")
    dropped: list[str] = Field(default_factory=list, description="Anchors the rewrite lost.")


async def _judge_consistency(  # 以 LLM 裁判啟發式違規
    question: str, rewritten: str, violations: list[str], history: str, llm: LLMClient
) -> RewriteVerdict | None:
    """Ask the model to arbitrate a heuristic violation.

    Only invoked when the deterministic checks fire, so the common path costs
    no extra call. The judge's job is to *rescue* false positives (e.g.
    ``trophy -> championship`` tripping the coverage ratio), not to find drift
    the heuristics missed.

    Args:
        question: Original question
        rewritten: Rewritten question
        violations: List of heuristic violations
        history: Conversation history
        llm: LLM client

    Returns:
        Rewrite verdict or None if judge fails
    """
    try:  # 呼叫 LLM 進行語意裁判
        verdict = await llm.generate_structured(  # 取得結構化裁決
            [
                {
                    "role": "user",
                    "content": VERIFY_PROMPT.format(
                        question=question,
                        rewritten=rewritten,
                        violations="; ".join(violations),
                        history=history or "(no history)",
                    ),
                }
            ],
            RewriteVerdict,
            temperature=0.0,
            max_tokens=256,
        )
        return verdict  # 回傳裁決
    except Exception as exc:  # 裁判失敗不應中斷查詢  # 裁判失敗不該讓整個查詢掛掉
        if settings.debug:  # 除錯記錄  # 除錯輸出  # 除錯模式記錄
            logger.debug("  rewrite.verify_judge_error = %s", exc)  # 記錄裁判錯誤
        return None  # 裁判失敗視為無裁決


async def rewrite_question(  # 重新撰寫問題並驗證
    question: str,
    history: str = "",
    llm: LLMClient | None = None,
    current_path: str | None = None,
    task_question: str | None = None,
    verify_mode: Literal["off", "heuristic", "verify"] | None = None,
    verify_retries: int | None = None,
    on_verify: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    """Rewrite a user question for better semantic retrieval.

    The rewrite is verified against the original question before being returned.
    A rewrite that changes the meaning is rejected and the original question is
    used instead, because a drifted rewrite silently corrupts every downstream
    retrieval while looking perfectly normal in the UI.

    Args:
        question: Original user question.
        history: Formatted conversation history.
        llm: Optional LLM client instance.
        current_path: The agent's current base search path (if any). When the
            agent is already at a path, the rewrite must not turn a normal
            research question into a path-switch request.
        task_question: Sticky original task, used to keep follow-ups anchored
            and as provenance for entities resolved from earlier turns.
        verify_mode: ``off`` (no checks), ``heuristic`` (deterministic checks
            only) or ``verify`` (checks, plus an LLM judge to arbitrate
            violations). Defaults to the resolved ``GraphSpec``.
        verify_retries: How many times to re-ask the model with the rejection
            reasons before giving up and returning the original question.
            Defaults to the resolved ``GraphSpec``.
        on_verify: Optional async callback for status messages about
            rejections / rescues, so drift is observable instead of silent.

    Returns:
        str: The verified rewrite, or the original question if no acceptable
        rewrite could be produced.
    """
    if llm is None:  # 未提供 LLM 則建立預設
        llm = LLMClient()  # 預設 LLM 客戶端

    if verify_mode is None or verify_retries is None:  # 補齊驗證設定
        spec = _resolve_verify_config(verify_mode, verify_retries)  # 解析設定
        verify_mode, verify_retries = spec  # 套用設定

    _debug_rewrite_input(question, current_path, history, verify_mode, verify_retries)  # 除錯輸入

    attempts = _resolve_attempts(verify_mode, verify_retries)  # 計算嘗試次數
    rejected_text: str = ""  # 上次被拒的改寫
    last_violations: list[str] = []  # 上次違規
    for attempt in range(attempts):  # 重試迴圈
        prompt = _rewrite_prompt_for_attempt(rejected_text, last_violations, question, history, current_path)
        rewritten = await _generate_rewrite(llm, prompt, question)  # 呼叫 LLM 改寫

        if verify_mode == "off":  # 關閉驗證直接回傳
            _debug_rewrite_output(rewritten)
            return rewritten  # 回傳改寫

        violations = check_consistency(  # 檢查改寫一致性
            question, rewritten, history=history, task_question=task_question, current_path=current_path
        )
        if not violations:  # 無違規 → 接受改寫
            if attempt == 0:  # 首次即通過
                _debug_rewrite_output(rewritten)
            elif on_verify:  # 重試後通過
                await on_verify(f"Rewrite passed after retry: {rewritten[:160]}")  # 回報重試通過
            return rewritten

        last_violations = violations  # 記錄違規
        is_final_attempt = attempt == attempts - 1  # 是否最後一次
        if is_final_attempt:  # 最後一次停止重試
            break  # 跳出迴圈

        rescued = await _judge_rewrite_rescue(
            question, rewritten, violations, history, verify_mode, llm, on_verify, is_final_attempt
        )
        if rescued is not None:  # 裁判認為等價 → 保留改寫
            return rescued

        rejected_text = rewritten  # 記錄被拒改寫
        if on_verify:
            await on_verify(
                f"Rewrite rejected ({len(violations)} issue(s)), retrying: {violations[0][:140]}"
            )  # 拒絕並重試

    return await _rewrite_fallback(question, attempts, last_violations, on_verify)  # 全部失敗退回原問題


def _debug_rewrite_input(
    question: str, current_path: str | None, history: str, verify_mode: str, verify_retries: int
) -> None:
    """除錯模式輸出 rewrite 的輸入摘要（問題、路徑、歷史長度、驗證設定）。"""
    if not settings.debug:
        return
    logger.debug("\n─── [rewrite] ───")
    logger.debug("  in.question = %s", question[:200])
    if current_path:
        logger.debug("  in.current_path = %s", current_path)
    if history:
        logger.debug("  in.history_len = %d", len(history))
    logger.debug("  in.verify_mode = %s retries=%s", verify_mode, verify_retries)


def _debug_rewrite_output(rewritten: str) -> None:
    """除錯模式輸出最終採用的改寫文字。"""
    if settings.debug:
        logger.debug("  out.rewritten = %s", rewritten[:200])


def _resolve_attempts(verify_mode: str, verify_retries: int) -> int:
    """計算總嘗試次數：verify 關閉時只跑 1 次，否則為 retries+1。"""
    return max(0, int(verify_retries)) + 1 if verify_mode != "off" else 1


def _rewrite_prompt_for_attempt(
    rejected_text: str, last_violations: list[str], question: str, history: str, current_path: str | None
) -> str:
    """組合本輪 prompt：首次用 REWRITE_PROMPT，重試用 RETRY_PROMPT 附違規理由。"""
    common = {"question": question, "history": history or "(no history)", "current_path": current_path or "(none)"}
    if rejected_text:
        return RETRY_PROMPT.format(
            rejected=rejected_text, problems="\n".join(f"- {v}" for v in last_violations), **common
        )
    return REWRITE_PROMPT.format(**common)


async def _generate_rewrite(llm: LLMClient, prompt: str, question: str) -> str:
    """呼叫 LLM 取得改寫；空結果退回原問題（永遠是合法查詢）。"""
    result = await llm.generate([{"role": "user", "content": prompt}])
    rewritten = (result.text or "").strip()
    return rewritten or question


async def _judge_rewrite_rescue(
    question: str,
    rewritten: str,
    violations: list[str],
    history: str,
    verify_mode: str,
    llm: LLMClient,
    on_verify: Callable[[str], Awaitable[None]] | None,
    is_final_attempt: bool,
) -> str | None:
    """verify 模式下請 LLM 裁判仲裁 heuristic 違規；認為等價則回傳改寫供保留。

    只在「還有下一次機會」時才花裁判成本：最後一輪必然要退回，裁判無從改變結果。

    Args:
        question: The original question.
        rewritten: The rewritten question.
        violations: The violations.
        history: The history.
        verify_mode: The verify mode.
        llm: The LLM client.
        on_verify: The on_verify callback.
        is_final_attempt: Whether this is the final attempt.

    Returns:
        The rewritten question if it is equivalent, otherwise None.
    """
    if verify_mode != "verify" or is_final_attempt:
        return None
    verdict = await _judge_consistency(question, rewritten, violations, history, llm)
    if verdict is not None and verdict.same_intent:
        if on_verify:
            await on_verify(f"Rewrite kept (verified equivalent): {rewritten[:160]}")
        return rewritten
    return None


async def _rewrite_fallback(
    question: str, attempts: int, last_violations: list[str], on_verify: Callable[[str], Awaitable[None]] | None
) -> str:
    """全部嘗試都被擋下 → 回報並退回原問題（永遠是合法查詢）。

    Args:
        question: The original question.
        attempts: The number of attempts.
        last_violations: The last violations.
        on_verify: The on_verify callback.

    Returns:
        The original question.
    """
    if on_verify:
        await on_verify(
            f"Rewrite rejected after {attempts} attempt(s), using the original question "
            f"({last_violations[0][:120] if last_violations else 'unspecified'})"
        )
    if settings.debug:
        for v in last_violations:
            logger.debug("  out.rejected = %s", v)
    return question


def _resolve_verify_config(  # 解析驗證設定
    verify_mode: Literal["off", "heuristic", "verify"] | None, verify_retries: int | None
) -> tuple[Literal["off", "heuristic", "verify"], int]:
    """Fill in missing verify settings from the resolved GraphSpec/env.

    Args:
        verify_mode: Verification mode
        verify_retries: Number of retries

    Returns:
        Tuple of (verify_mode, verify_retries)
    """
    if verify_mode is not None and verify_retries is not None:  # 兩者皆提供
        return verify_mode, verify_retries
    from agentic_rag.agent.graph_spec import resolve_spec  # 延遲匯入避免循環

    spec = resolve_spec()  # 解析 GraphSpec
    return (  # 回傳解析結果
        verify_mode if verify_mode is not None else spec.rewrite_verify,
        verify_retries if verify_retries is not None else spec.rewrite_verify_retries,
    )
