from __future__ import annotations

import re

from agentic_rag.text_utils import (
    cjk_chars,
    cjk_ngrams,
    content_words,
    month_names,
    normalize,
    proper_nouns,
    years_and_numbers,
)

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

    Args:
        original: The original question.
        history: The conversation history.
        task_question: The task question.
        current_path: The current path.

    Returns:
        The provenance string.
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

    Args:
        required_text: The required text.
        rewritten: The rewritten text.

    Returns:
        The violations.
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
