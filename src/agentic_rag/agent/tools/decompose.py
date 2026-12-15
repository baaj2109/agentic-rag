from __future__ import annotations

import json
import re
import unicodedata

from pydantic import BaseModel, Field

from agentic_rag.text_utils import content_words, proper_nouns, years_and_numbers


class SubResult(BaseModel):
    """Result of one sub-question answered by a SubAgent."""

    question: str = Field(description="The sub-question that was asked")
    answer: str = Field(description="The concrete answer found, or empty string if not found")
    evidence: list[str] = Field(
        default_factory=list, exclude=True, description="Raw local-file snippets the SubAgent saw"
    )


class DecomposeOutput(BaseModel):
    """Structured output from the decompose tool."""

    results: list[SubResult] = Field(description="Results for each sub-question")


async def decompose(
    questions: str,
    file_search_path: str | None = None,
    on_status=None,
    allow_web_search: bool = False,
    max_steps: int | None = None,
    spec=None,
    candidate_files: list[str] | None = None,
) -> DecomposeOutput:
    """Break a multi-hop question into sub-questions, answer each independently.

    Each sub-question is answered by a SubAgent that uses the full
    SYSTEM_PROMPT and tools — preserving the original agent's understanding
    of domain terminology (e.g. "holder" = defending champion, not "host").

    Args:
        questions: JSON array of sub-question strings.
        file_search_path: The current file search base path (injected by the system).
        on_status: Status callback for progress display (injected by the system).
        allow_web_search: Whether sub-agents may fall back to ``web_search``
            (kept off for benchmarks that must stay local-only).
        max_steps: Steps each SubAgent may take. Defaults to
            ``GraphSpec.sub_agent_max_steps``.
        candidate_files: Files surfaced by the planner's keyword discovery.
            Passed to every SubAgent as a hint so it does not have to rediscover
            the same articles from scratch.

    Returns:
        A structured summary of each sub-question and its answer.
    """
    from agentic_rag.agent.graph_spec import resolve_spec

    if spec is None:
        spec = resolve_spec()  # 解析執行規格（步數上限等）
    if max_steps is None:
        max_steps = spec.sub_agent_max_steps  # 預設子代理最大步數

    parsed = _parse_sub_questions(questions)  # 解析子問題清單
    if not parsed:  # 無有效子問題時直接回傳空結果
        return DecomposeOutput(results=[])

    results: list[SubResult] = []  # 各子問題的回答結果
    remaining = list(parsed)  # 剩餘待處理的子問題（含佔位符替換）

    for i in range(len(parsed)):  # 逐題由子代理回答
        if i >= len(remaining):  # 剩餘問題已處理完則停止
            break
        sub_q = remaining[i]  # 取出當前子問題
        results.append(
            await _answer_subquestion(
                sub_q,
                results,
                file_search_path=file_search_path,
                on_status=on_status,
                allow_web_search=allow_web_search,
                max_steps=max_steps,
                spec=spec,
                candidate_files=candidate_files,
            )
        )  # 記錄本題結果與證據
        _fill_remaining_placeholders(remaining, i + 1, results[-1].answer)  # 填入後續問題的佔位符

    await _report_decompose_summary(results, on_status)  # 送出完成摘要
    return DecomposeOutput(results=results)


def _parse_sub_questions(questions: str) -> list[str]:
    """把 ``questions`` 解析為子問題清單。

    優先嘗試 JSON 陣列；失敗則逐行解析（去 ``-*`` 前綴、跳過 ``#`` 註解行）。
    """
    parsed: list[str] = []  # 解析後的子問題清單
    stripped = questions.strip()  # 去除前後空白

    if stripped.startswith("["):  # 嘗試將 JSON 陣列解析為子問題
        try:
            parsed = json.loads(stripped)  # 解析 JSON 陣列
        except json.JSONDecodeError:
            pass

    if not parsed:  # 若非 JSON，則按行解析子問題
        for line in stripped.split("\n"):
            line = line.strip().strip("-*").strip()
            if line and not line.startswith("#"):
                parsed.append(line)
    return parsed


async def _answer_subquestion(
    sub_q: str,
    results: list[SubResult],
    *,
    file_search_path: str | None,
    on_status,
    allow_web_search: bool,
    max_steps: int,
    spec,
    candidate_files: list[str] | None,
) -> SubResult:
    """由一個 SubAgent 回答單一子問題，回傳 ``SubResult``（含原始證據）。

    佔位符填不進去（上一題沒抽到值）→ 把已確認的事實一併給 sub-agent，
    讓它自己從已知線索補完，而不是拿著「in ?」去送死。
    """
    from agentic_rag.agent.sub_agent import SubAgent

    agent = SubAgent(
        file_search_path=file_search_path, on_status=on_status, allow_web_search=allow_web_search, spec=spec
    )  # 建立子代理
    known_facts = _known_facts(results) if _has_unfilled_placeholder(sub_q) else ""  # 已確認事實上下文
    file_hint = _candidate_file_hint(sub_q, candidate_files or [])  # 候選檔案提示
    agent_question = f"{file_hint}\n\n{sub_q}".strip() if file_hint else sub_q
    answer = await agent.run(agent_question, max_steps=max_steps, known_facts=known_facts)  # 執行子代理取得答案
    return SubResult(question=sub_q, answer=answer, evidence=list(getattr(agent, "evidence", []) or []))


def _fill_remaining_placeholders(remaining: list[str], start: int, answer: str) -> None:
    """用剛得到的答案填入後續問題的佔位符（``[year]``/``[team]``/``[title]`` 等）。"""
    for j in range(start, len(remaining)):  # 用剛得到的答案填入後續問題的佔位符
        remaining[j] = _fill_placeholders(remaining[j], answer)  # 替換 [year] 等佔位符


async def _report_decompose_summary(results: list[SubResult], on_status) -> None:
    """送出 decompose 完成摘要；問題/答案來自 LLM，需 escape 避免 rich markup 解析。"""
    if not on_status:
        return
    # 問題/答案來自 LLM，可能含 [bracket] 等 rich markup，必須 escape 後才送進 UI
    from rich.markup import escape

    summary = "\n\n".join(  # 組合各子問題與答案
        f"Sub {i + 1}: {escape(r.question)}\n  → {escape(r.answer)}" for i, r in enumerate(results)
    )
    await on_status(f"[bold green]Decompose complete:[/bold green]\n{summary}")  # 送出完成摘要


def _normalize_for_match(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def _candidate_file_hint(question: str, candidate_files: list[str], limit: int = 4) -> str:
    """Render the most relevant discovered files as a hint for one SubAgent."""
    if not candidate_files:
        return ""

    term_infos: list[tuple[str, float, bool]] = []
    for term in content_words(question, min_len=3):
        term_infos.append((_normalize_for_match(term), 1.0, False))
    for term in proper_nouns(question):
        normalized = _normalize_for_match(term)
        if normalized and not (re.fullmatch(r"[ivxlcdm]+", normalized) and len(normalized) <= 3):
            term_infos.append((normalized, 2.0, False))
    for term in years_and_numbers(question):
        term_infos.append((_normalize_for_match(term), 3.0, False))

    file_tokens: dict[str, set[str]] = {}
    file_stems: dict[str, str] = {}
    for filename in candidate_files:
        stem = re.sub(r"\.[A-Za-z0-9]+$", "", filename)
        stem_norm = _normalize_for_match(stem)
        if stem_norm:
            file_stems[filename] = stem_norm
            file_tokens[filename] = set(stem_norm.split())

    scores: dict[str, float] = {}
    for term_norm, weight, _ in term_infos:
        if not term_norm:
            continue
        is_phrase = " " in term_norm
        matches = [
            filename
            for filename, stem_norm in file_stems.items()
            if (term_norm in stem_norm if is_phrase else term_norm in file_tokens[filename])
        ]
        if not matches:
            continue
        # Rare terms are more discriminative: "tapestry" should beat "war".
        idf = 1.0 / len(matches)
        for filename in matches:
            scores[filename] = scores.get(filename, 0.0) + weight * idf

    question_norm = _normalize_for_match(question)
    scored = [
        (score + (10.0 if file_stems.get(filename, "") in question_norm else 0.0), filename)
        for filename, score in scores.items()
    ]
    if scored:
        chosen = [f for _, f in sorted(scored, key=lambda item: (item[0], -len(item[1])), reverse=True)[:limit]]
    else:
        chosen = candidate_files[:limit]
    if not chosen:
        return ""
    return "Candidate files (prefer these for this sub-question):\n" + "\n".join(f"- {f}" for f in chosen)


def _has_unfilled_placeholder(text: str) -> bool:
    """Whether *text* still contains an unresolved placeholder.

    Catches the supported ``[year]``/``[team]``/``[title]`` markers as well as
    the broken form the planner sometimes emits (``in ?``).
    """
    return bool(re.search(r"\[(year|team|title)\]", text, re.IGNORECASE)) or bool(  # 檢查顯式佔位符
        re.search(r"\b(?:in|during|at|of)\s+(?:the\s+)?\?", text, re.IGNORECASE)  # 或 "in ?" 形式
    )


def _known_facts(results: list[SubResult]) -> str:
    """Render earlier sub-answers as context for a later sub-agent."""
    lines = [
        f"- {r.question} → {r.answer}" for r in results if r.answer and not r.answer.startswith("(")
    ]  # 整理先前答案為上下文
    return "\n".join(lines)  # 以換行串接成文字


def _fill_placeholders(text: str, answer: str) -> str:
    """Replace placeholders like [year] in *text* with values extracted from *answer*.

    Handles:
      - Explicit placeholders: ``[year]``, ``[team]``, ``[title]``
      - Natural language: "the year", "that year", "the same year"
      - Broken placeholders: "in ?", "in the ?", "during ?" → year
    """
    # Detect broken/missing year placeholder: "in ?", "in the ?", "during ?"
    has_year_placeholder = (  # 判斷是否含年份佔位符
        "[" in text
        or "year" in text.lower()
        or re.search(r"\bin\s+(?:the\s+)?\?\s*$", text)
        or re.search(r"\bduring\s+(?:the\s+)?\?\s*$", text)
    )
    if not has_year_placeholder:  # 無年份佔位符則不處理
        return text
    year = _extract_year(answer)  # 從答案中提取年份
    if year:  # 若成功提取，替換各形式佔位符
        text = text.replace("[year]", year)
        text = text.replace("[Year]", year)
        text = text.replace("[YEAR]", year)
        text = text.replace("the year", year)
        text = re.sub(r"\bthat year\b", year, text)
        text = re.sub(r"\bthe same year\b", year, text)
        # Fix broken placeholders: "in ?" → "in 2021?"
        text = re.sub(r"\bin\s+(the\s+)?\?(?=\s*$)", f"in \\g<1>{year}?", text)
        text = re.sub(r"\bduring\s+(the\s+)?\?(?=\s*$)", f"in \\g<1>{year}?", text)
    team = _extract_team(answer)  # 從答案中提取隊伍名稱
    if team:
        text = text.replace("[team]", team)  # 替換隊伍佔位符
        text = text.replace("[Team]", team)
    title = _extract_entity(answer)  # 從答案中提取實體名稱
    if title:
        text = text.replace("[title]", title)  # 替換標題佔位符
        text = text.replace("[Title]", title)
    return text


def _extract_year(text: str) -> str | None:
    """Extract the most relevant year from a string."""
    all_years = re.findall(r"(\d{4})", text)  # 找出所有四位數年份
    if not all_years:  # 若無年份則回傳 None
        return None
    return all_years[-1]  # 取最後一個年份作為最相關值


def _extract_team(text: str) -> str | None:
    """Extract the first bold-marked or capitalized team/club name."""
    m = re.search(r"\*\*([A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*)\*\*", text)
    if m:
        return m.group(1)
    m = re.search(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})", text)
    return m.group(1) if m else None


def _extract_entity(question: str) -> str | None:
    """Extract the most likely entity keyword from a sub-question."""
    m = re.search(r"\(([A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*)*)\)", question)
    if m:
        return m.group(1).strip()
    m = re.search(r'"([^"]+)"', question)
    if m:
        return m.group(1).strip()
    m = re.search(
        r"(?:mother|wife|father|husband)\s+of\s+(?:the\s+)?([A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*)*[a-zA-Z)])", question
    )
    if m:
        return m.group(1).strip()
    m = re.search(r"([A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*){1,3})", question)
    if m:
        return m.group(1).strip()
    return None
