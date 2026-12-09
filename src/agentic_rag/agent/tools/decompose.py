from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field


class SubResult(BaseModel):
    """Result of one sub-question answered by a SubAgent."""

    question: str = Field(description="The sub-question that was asked")
    answer: str = Field(description="The concrete answer found, or empty string if not found")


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

    Returns:
        A structured summary of each sub-question and its answer.
    """
    from agentic_rag.agent.graph_spec import resolve_spec
    from agentic_rag.agent.sub_agent import SubAgent

    if spec is None:
        spec = resolve_spec()
    if max_steps is None:
        max_steps = spec.sub_agent_max_steps

    parsed: list[str] = []

    stripped = questions.strip()

    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            pass

    if not parsed:
        for line in stripped.split("\n"):
            line = line.strip().strip("-*").strip()
            if line and not line.startswith("#"):
                parsed.append(line)

    if not parsed:
        return DecomposeOutput(results=[])

    results: list[SubResult] = []
    remaining = list(parsed)

    for i in range(len(parsed)):
        if i >= len(remaining):
            break
        sub_q = remaining[i]

        agent = SubAgent(
            file_search_path=file_search_path, on_status=on_status, allow_web_search=allow_web_search, spec=spec
        )
        # 佔位符填不進去（上一題沒抽到值）→ 把已確認的事實一併給 sub-agent，
        # 讓它自己從已知線索補完，而不是拿著「in ?」去送死。
        answer = await agent.run(
            sub_q, max_steps=max_steps, known_facts=_known_facts(results) if _has_unfilled_placeholder(sub_q) else ""
        )
        results.append(SubResult(question=sub_q, answer=answer))

        # Fill placeholders in remaining questions from the answer just obtained
        for j in range(i + 1, len(remaining)):
            remaining[j] = _fill_placeholders(remaining[j], answer)

    if on_status:
        # 問題/答案來自 LLM，可能含 [bracket] 等 rich markup，必須 escape 後才送進 UI
        from rich.markup import escape

        summary = "\n\n".join(
            f"Sub {i + 1}: {escape(r.question)}\n  → {escape(r.answer)}" for i, r in enumerate(results)
        )
        await on_status(f"[bold green]Decompose complete:[/bold green]\n{summary}")

    return DecomposeOutput(results=results)


def _has_unfilled_placeholder(text: str) -> bool:
    """Whether *text* still contains an unresolved placeholder.

    Catches the supported ``[year]``/``[team]``/``[title]`` markers as well as
    the broken form the planner sometimes emits (``in ?``).
    """
    return bool(re.search(r"\[(year|team|title)\]", text, re.IGNORECASE)) or bool(
        re.search(r"\b(?:in|during|at|of)\s+(?:the\s+)?\?", text, re.IGNORECASE)
    )


def _known_facts(results: list[SubResult]) -> str:
    """Render earlier sub-answers as context for a later sub-agent."""
    lines = [f"- {r.question} → {r.answer}" for r in results if r.answer and not r.answer.startswith("(")]
    return "\n".join(lines)


def _fill_placeholders(text: str, answer: str) -> str:
    """Replace placeholders like [year] in *text* with values extracted from *answer*.

    Handles:
      - Explicit placeholders: ``[year]``, ``[team]``, ``[title]``
      - Natural language: "the year", "that year", "the same year"
      - Broken placeholders: "in ?", "in the ?", "during ?" → year
    """
    # Detect broken/missing year placeholder: "in ?", "in the ?", "during ?"
    has_year_placeholder = (
        "[" in text
        or "year" in text.lower()
        or re.search(r"\bin\s+(?:the\s+)?\?\s*$", text)
        or re.search(r"\bduring\s+(?:the\s+)?\?\s*$", text)
    )
    if not has_year_placeholder:
        return text
    year = _extract_year(answer)
    if year:
        text = text.replace("[year]", year)
        text = text.replace("[Year]", year)
        text = text.replace("[YEAR]", year)
        text = text.replace("the year", year)
        text = re.sub(r"\bthat year\b", year, text)
        text = re.sub(r"\bthe same year\b", year, text)
        # Fix broken placeholders: "in ?" → "in 2021?"
        text = re.sub(r"\bin\s+(the\s+)?\?(?=\s*$)", f"in \\g<1>{year}?", text)
        text = re.sub(r"\bduring\s+(the\s+)?\?(?=\s*$)", f"in \\g<1>{year}?", text)
    team = _extract_team(answer)
    if team:
        text = text.replace("[team]", team)
        text = text.replace("[Team]", team)
    title = _extract_entity(answer)
    if title:
        text = text.replace("[title]", title)
        text = text.replace("[Title]", title)
    return text


def _extract_year(text: str) -> str | None:
    """Extract the most relevant year from a string."""
    all_years = re.findall(r"(\d{4})", text)
    if not all_years:
        return None
    return all_years[-1]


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
