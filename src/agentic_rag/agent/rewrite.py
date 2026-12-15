from __future__ import annotations

import logging

import re
from typing import Awaitable, Callable, Literal

from pydantic import BaseModel, Field

from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient
from agentic_rag.text_utils import (
    cjk_chars,
    cjk_ngrams,
    content_words,
    month_names,
    normalize,
    proper_nouns,
    years_and_numbers,
)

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


# === 驗證門檻（程式碼層調校對象，刻意不做成設定項） ===

# C3：改寫必須保留的錨點比例。分語系各算各的，再取較嚴者。
# 英文用「內容詞」；中文用「字」而非詞 —— 中文詞序可以合法翻轉
# （「誰是X的母親」→「X的母親是誰」意思不變），所以用詞組層級的覆蓋率會誤判。
EN_COVERAGE_MIN = 0.85
CJK_COVERAGE_MIN = 0.9
# C5：輸出長度暴增門檻（倍數，且需同時超過絕對字數）。
BLOWUP_RATIO = 3.0
BLOWUP_MIN_CHARS = 120

# C4 已移除：原本的 DRIFT_PAIRS 是針對 benchmark 題目的硬編碼混淆清單，
# 並非通用語意規則。語意漂移改由通用守門員處理：
#   - C1/C2/C3/C5/C6 作 deterministic 快篩（完全 global，無 per-question 資料）
#   - verify 模式下由 LLM judge (_judge_consistency / VERIFY_PROMPT) 作最終語意裁決
# 這樣新增題型不需維護清單，judge 的 prompt 以通用描述（swap meaning-bearing
# term、drop anchor、invent entity、follow-up→research、research→path-switch）
# 判斷，不綁定任何特定詞彙。
#
# C5：改寫不該出現的前導語（rule 7 要求只輸出改寫後文字）。
PREAMBLE_RE = re.compile(
    r"^\s*(sure|okay|ok|certainly|of course|here (is|are)|here's|got it|understood|"
    r"alright|great question|好的|沒問題|以下是|這是)\b",
    re.IGNORECASE,
)

# C6：路徑切換意圖偵測（改寫不得把研究問題變成切目錄請求）。
PATH_INTENT_RE = re.compile(
    r"(切換|換到|前往|cd\s|change\s+(to\s+)?(the\s+)?(directory|folder|path|dir)|"
    r"switch\s+to|go\s+to\s+(the\s+)?(directory|folder)|"
    r"目前路徑|當前路徑|current\s+(search\s+)?path|list\s+(the\s+)?files|tree\s+of)",
    re.IGNORECASE,
)

# 追問／確認語（REWRITE_PROMPT rule 5、6）。命中時改寫必須保留 task_question 的錨點。
FOLLOWUP_RE = re.compile(
    r"^\s*(那|然後|為什麼|答案是什麼|我的問題是什麼|繼續|好|對|嗯|還有呢|"
    r"what('s| is) (the )?answer|why|how so|and\??|go on|continue|ok|okay|yes|"
    r"keep going|what about it|what now|更多|再說)\s*[?.!]*\s*$",
    re.IGNORECASE,
)


def _stem(token: str) -> str:  # 將英文單字粗略還原為詞幹，避免屈折變化造成覆蓋率誤判
    """Crude stem, so "clubs"/"club" and "wins"/"win" count as retained.

    Inflection is the single largest source of accidental false positives in a
    coverage check, and handling it costs one suffix loop. Irregular forms
    (won/won, better/good) are not handled — those are rare in questions and
    guessing them would invent more problems than it solves.
    """
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def _stems(tokens: set[str]) -> set[str]:  # 將單字集合轉為詞幹集合，供覆蓋率比對
    """Collapse inflected variants so coverage compares stems to stems."""
    return {_stem(t) for t in tokens}


def _coverage(
    required: set[str], survived: set[str]
) -> tuple[float, list[str]]:  # 計算必要詞在改寫中保留的比例與缺失項目
    """Fraction of ``required`` present in ``survived``, plus what is missing."""
    if not required:
        return 1.0, []
    missing = sorted(required - survived)
    return 1.0 - (len(missing) / len(required)), missing


def looks_like_followup(question: str) -> bool:  # 判斷是否為追問或確認語
    """True for bare confirmations / anaphoric follow-ups (REWRITE_PROMPT rule 5)."""
    return bool(FOLLOWUP_RE.match(question or ""))


def check_consistency(  # 檢查改寫是否仍詢問相同問題
    original: str, rewritten: str, history: str = "", task_question: str | None = None, current_path: str | None = None
) -> list[str]:
    """Check whether a rewrite still asks the same question as the original.

    This is the enforcement layer behind REWRITE_PROMPT's rules 3/4/9: the prompt
    states them, this function *blocks* violations. Deliberately zero-LLM and
    side-effect free so it can be unit-tested and used as the gate before any
    extra model call.

    What it does and does not check:

    * Named entities, numbers and time anchors are hard constraints — a rewrite
      may not invent them (C1/C2) nor drop ones the user asked about (C1).
    * Ordinary vocabulary may be rephrased, so coverage (C3) is a ratio test
      rather than "no new words". ``trophy -> championship`` is fine;
      ``Chelsea 2021`` is not. A *total* paraphrase shares no vocabulary at all
      and is therefore flagged here even though it is legitimate — the LLM judge
      in ``verify`` mode is what rescues it.
    * Chinese has no word delimiters, so C3 counts characters instead of words.
      Characters rather than bigrams, because word order may legitimately flip
      (``誰是X的母親`` -> ``X的母親是誰``). Without any CJK handling, Chinese
      questions would get zero protection because the tokenizer returns nothing.

    Args:
        original: The user's original question.
        rewritten: The candidate rewrite.
        history: Formatted conversation history (used as provenance for
            pronouns resolved from context).
        task_question: The sticky original task, for follow-ups.
        current_path: The agent's current base search path.

    Returns:
        list[str]: Human-readable violation descriptions; empty means clean.
    """
    original = original or ""  # 避免 None
    rewritten = (rewritten or "").strip()  # 清理改寫結果

    if not rewritten:  # 空改寫直接視為違規
        return ["empty rewrite"]
    if normalize(rewritten) == normalize(original):  # 完全相同不可能漂移
        return []  # identical rewrite cannot drift

    provenance = _consistency_provenance(original, history, task_question, current_path)  # 可追溯來源
    rewritten_norm = normalize(rewritten)  # 正規化改寫文字

    # 追問（"答案是什麼"）本身沒有錨點，此時要求改寫保留 task_question 的錨點，
    # 否則 rule 5「追問要帶回原任務」完全無從檢查。
    required_text = task_question if (looks_like_followup(original) and task_question) else original

    violations: list[str] = []  # 收集違規描述
    violations += _c1_time_anchor_violations(original, rewritten_norm)  # C1 時間錨點
    violations += _c2_invented_violations(rewritten, provenance)  # C2 捏造實體
    violations += _c3_coverage_violations(required_text, rewritten)  # C3 錨點覆蓋率
    violations += _c5_degeneracy_violations(original, rewritten)  # C5 輸出退化
    violations += _c6_path_violations(original, rewritten, current_path)  # C6 路徑切換
    return violations  # 回傳違規清單


def _consistency_provenance(original: str, history: str, task_question: str | None, current_path: str | None) -> str:
    """可追溯來源（normalize 後）：原問題 + 對話歷史 + 任務錨點 + 目前路徑。

    代詞消解會引入「原問題裡沒有、但歷史裡有」的實體，這些是合法的。
    """
    return normalize(" ".join(p for p in (original, history, task_question or "", current_path or "") if p))


def _c1_time_anchor_violations(original: str, rewritten_norm: str) -> list[str]:
    """C1 時間錨點不可遺失（rule 9）：年份/數字/月份必須出現在改寫中。"""
    violations: list[str] = []
    for anchor in years_and_numbers(original) + month_names(original):
        if anchor not in rewritten_norm:
            violations.append(f"dropped time anchor {anchor!r} from the original question")
    return violations


def _c2_invented_violations(rewritten: str, provenance: str) -> list[str]:
    """C2 改寫不得捏造實體／數字（rule 4）：改寫中的實體必須來自可追溯來源。"""
    violations: list[str] = []
    for token in years_and_numbers(rewritten) + proper_nouns(rewritten):
        if token not in provenance:
            violations.append(f"invented entity/number {token!r} (not in the question, history or path)")
    return violations


def _c3_coverage_violations(required_text: str, rewritten: str) -> list[str]:
    """C3 主體錨點覆蓋率（rule 3）：英文內容詞（stemmed）與中文字元各自檢查。

    中文以「字」計覆蓋率 —— 詞序可以合法翻轉（``誰是X的母親`` →
    ``X的母親是誰``），不能用詞組/二元組比對，否則純語序調換會被誤判。
    """
    violations: list[str] = []
    # 英文：內容詞覆蓋率（經過 stemming，忽略屈折變化）
    en_required = _stems(set(content_words(required_text)))
    if en_required:
        en_survived = _stems(set(content_words(rewritten)))
        ratio, missing = _coverage(en_required, en_survived)
        if ratio < EN_COVERAGE_MIN:
            preview = ", ".join(repr(m) for m in missing[:6])
            more = f" (+{len(missing) - 6} more)" if len(missing) > 6 else ""
            violations.append(
                f"dropped key term(s) from the question: {preview}{more} "
                f"(kept only {ratio:.0%} of what the question asks about)"
            )

    # 中文：以「字」計覆蓋率
    cjk_required = set(cjk_chars(required_text))
    if cjk_required:
        cjk_survived = set(cjk_chars(rewritten))
        ratio, missing = _coverage(cjk_required, cjk_survived)
        if ratio < CJK_COVERAGE_MIN:
            preview = "".join(sorted(missing)[:8])
            violations.append(
                f"dropped character(s) from the question: {preview} "
                f"(kept only {ratio:.0%} of the characters the question asks about)"
            )
    return violations


def _c5_degeneracy_violations(original: str, rewritten: str) -> list[str]:
    """C5 輸出退化（rule 7）：前導語 / 長度暴增 / 完全沒有原問題內容。"""
    violations: list[str] = []
    if PREAMBLE_RE.match(rewritten):
        violations.append("rewrite starts with a preamble instead of returning only the rewritten question")
    if len(rewritten) > BLOWUP_MIN_CHARS and len(rewritten) > BLOWUP_RATIO * max(len(original), 1):
        violations.append(
            f"rewrite ballooned from {len(original)} to {len(rewritten)} characters, "
            "which usually means content was invented"
        )
    if not (content_words(rewritten) or cjk_ngrams(rewritten)) and (content_words(original) or cjk_ngrams(original)):
        violations.append("rewrite contains none of the question's content")
    return violations


def _c6_path_violations(original: str, rewritten: str, current_path: str | None) -> list[str]:
    """C6 不得夾帶路徑切換：原問題不是路徑意圖時，改寫也不能變成切目錄請求。"""
    if current_path and not PATH_INTENT_RE.search(original) and PATH_INTENT_RE.search(rewritten):
        return ["turned a research question into a directory/path-switch request"]
    return []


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
    """全部嘗試都被擋下 → 回報並退回原問題（永遠是合法查詢）。"""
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
