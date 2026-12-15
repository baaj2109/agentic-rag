"""Shared text-tokenisation helpers.

Lives at package level (not under ``agent/``) so both ``agent/graph.py`` and
``agent/rewrite.py`` can import it without a circular import — ``graph.py``
already imports ``rewrite.py``.

Two scripts are supported because the project is bilingual:

* Latin/Cyrillic/etc. — whitespace + punctuation tokens, filtered by
  :data:`STOPWORDS` and a minimum length.
* CJK — there are no spaces, so a token-based approach yields nothing. We emit
  character bigrams (and unigrams for very short strings) instead, which is
  enough to measure how much of a Chinese question survived a rewrite.
"""

from __future__ import annotations

import re

__all__ = [
    "STOPWORDS",
    "SENTENCE_LEADERS",
    "MIN_WORD_LEN",
    "word_tokens",
    "content_words",
    "cjk_ngrams",
    "cjk_chars",
    "month_names",
    "proper_nouns",
    "years_and_numbers",
    "normalize",
]

# 純功能詞停用詞（不含領域詞，如 first/lady/maiden/mother/president 等皆保留）
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
    "my",
    "your",
    "his",
    "her",
    "its",
    "our",
    "their",
    "this",
    "that",
    "these",
    "those",
    "who",
    "whom",
    "which",
    "what",
    "when",
    "where",
    "why",
    "how",
    "if",
    "then",
    "than",
    "but",
    "at",
    "by",
    "from",
    "into",
    "about",
    "over",
    "under",
    "again",
    "further",
    "once",
    "here",
    "there",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "too",
    "very",
    "can",
    "will",
    "just",
    "should",
    "now",
    "name",
    "names",
    "future",
    "wife",
    "whats",
    "whatis",
    "im",
    "ive",
    "dont",
    "name's",
    "names'",
}

# 句首常見的功能／疑問詞。改寫後的句子第一個字常常是這些，若當成專有名詞
# 會讓 C2（實體可追溯）誤判，所以判斷時排除。
SENTENCE_LEADERS = {
    "what",
    "where",
    "when",
    "who",
    "whom",
    "whose",
    "which",
    "why",
    "how",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "should",
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "of",
    "for",
    "to",
    "if",
    "and",
    "or",
    "but",
    "tell",
    "find",
    "list",
    "show",
    "give",
    "please",
    "continue",
    "re",
    "re-present",
    "summarize",
    "translate",
    "answer",
    "sure",
    "okay",
    "ok",
    "yes",
    "no",
    "here",
    "there",
    "now",
    "then",
}

# 太短的 token 多半是雜訊（「is」「a」「的」之類已由 STOPWORDS 處理，這裡再擋一層殘留）
MIN_WORD_LEN = 4

# 拉丁字母詞彙（含撇號形式，如 don't；支援常見重音拉丁字母，如 Brontë/Lützen）
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’][A-Za-zÀ-ÖØ-öø-ÿ]+)?")
# 年份：1xxx 或 20xx
_YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
# 獨立數字（可含千分位逗號與小數點）
_NUMBER_RE = re.compile(r"\b\d[\d,.]*\b")
# 單一 CJK 字元（中日韓）
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
# 連續 CJK 字元區塊
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
# 大寫開頭的專有名詞候選（含重音拉丁字母）
_PROPER_RE = re.compile(r"\b[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'&-]*")
# 月份名稱與縮寫（不分大小寫）
_MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lowercase + collapse whitespace, for containment checks."""
    # 轉小寫後將所有空白序列壓縮為單一空格並去除前後空白，方便做包含性檢查
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def word_tokens(text: str) -> list[str]:
    """All Latin-script word tokens, lowercased, possessives stripped."""
    # 以正規表示式找出所有拉丁字母詞彙（含撇號形式如 don't）
    raw = _WORD_RE.findall(text or "")
    # 移除所有格後綴（'s / '）並轉小寫，統一詞形
    return [w.removesuffix("'s").removesuffix("'").lower() for w in raw]


def content_words(text: str, min_len: int = MIN_WORD_LEN) -> list[str]:
    """Latin-script tokens that carry meaning: no stopwords, no tiny tokens."""
    # 過濾掉停用詞（STOPWORDS）與過短的 token，只保留有意義的內容詞
    return [w for w in word_tokens(text) if w not in STOPWORDS and len(w) >= min_len]


def cjk_ngrams(text: str) -> list[str]:
    """Character bigrams of the CJK run in ``text`` (unigrams for 1-char runs).

    Chinese has no word delimiters, so a token-based coverage check would find
    nothing at all. Bigrams approximate "words" well enough to answer "how much
    of the original question survived the rewrite".

    Only the longest contiguous CJK run is considered, so a mixed sentence like
    ``在 2024 年之後`` does not glue 在/年 into a bogus bigram.
    """
    # 找出所有連續的 CJK 字元區塊
    runs = _CJK_RUN_RE.findall(text or "")
    if not runs:
        return []
    # 只取最長的一段連續 CJK，避免把中間夾雜的非 CJK 字元黏成假 bigram
    run = max(runs, key=len)
    if len(run) == 1:
        return [run]
    # 以字元 bigram 近似「詞」，衡量改寫後保留了多少原問內容
    return [run[i] + run[i + 1] for i in range(len(run) - 1)]


def cjk_chars(text: str) -> list[str]:
    """CJK characters of the longest contiguous run, in order."""
    # 找出所有連續的 CJK 字元區塊
    runs = _CJK_RUN_RE.findall(text or "")
    if not runs:
        return []
    # 取最長連續 CJK 區塊並轉為字元列表，保留順序
    return list(max(runs, key=len))


def proper_nouns(text: str) -> list[str]:
    """Capitalised tokens that plausibly are proper nouns.

    The first token of the text is skipped when it is a sentence leader
    (``What club...`` -> ``What``) because capitalisation there is just
    sentence-initial casing, not a named entity.
    """
    found: list[str] = []
    for i, m in enumerate(_PROPER_RE.finditer(text or "")):
        word = m.group(0)
        lower = word.lower()
        # 過濾停用詞與句首功能／疑問詞，避免把一般詞當專有名詞；
        # 單字母（如代名詞 I）也不是可用的檔名線索。
        if len(lower) < 2 or lower in STOPWORDS or lower in SENTENCE_LEADERS:
            continue
        # 句首且是疑問／功能詞 → 排除；句首但不是 leader（如 "Chelsea won"）→ 保留
        if i == 0 and m.start() == 0 and lower in SENTENCE_LEADERS:
            continue
        # 轉小寫後收集，作為可追溯的實體線索
        found.append(lower)
    return found


def years_and_numbers(text: str) -> list[str]:
    """Years and standalone numbers, normalised (thousands separators removed)."""
    out: list[str] = []
    # 先收集年份（1xxx / 20xx），作為時間錨點
    for m in _YEAR_RE.finditer(text or ""):
        out.append(m.group(0))
    # 再收集其餘獨立數字，去除尾端標點；已存在的（如年份）不重複加入
    for m in _NUMBER_RE.finditer(text or ""):
        token = m.group(0).rstrip(".,")
        if token and token not in out:
            out.append(token)
    return out


def month_names(text: str) -> list[str]:
    """Month names/abbreviations present in ``text`` (used for time anchors)."""
    # 找出所有月份名稱／縮寫並轉小寫，供時間錨點使用
    return [m.group(0).lower() for m in _MONTH_RE.finditer(text or "")]


_MONTHS = month_names
