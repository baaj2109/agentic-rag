from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable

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
    on_status: Callable[[str], Awaitable[None]] | None = None,
) -> DecomposeOutput:
    """Break a multi-hop question into sub-questions, answer each independently.

    Each sub-question gets its own mini agent session with isolated context,
    preventing cross-contamination (e.g. confusing Garfield's mother with his wife).
    Sub-questions can search files independently and return their findings.
    After each sub-question is answered, remaining sub-questions are checked
    for placeholders ([year], [team], etc.) and those are filled in from the
    answers already obtained — enabling dependent sub-questions.

    Args:
        questions: JSON array of sub-question strings.
        file_search_path: The current file search base path (injected by the system).
        on_status: Status callback for progress display (injected by the system).

    Returns:
        A structured summary of each sub-question and its answer.
    """
    from agentic_rag.agent.sub_agent import SubAgent
    from agentic_rag.agent.tools.file_search import file_search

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

    colors = ["cyan", "magenta", "green", "yellow", "blue"]
    results: list[SubResult] = []
    # Keep a mutable copy so we can fill placeholders in remaining questions
    remaining = list(parsed)

    for i in range(len(parsed)):
        if i >= len(remaining):
            break
        sub_q = remaining[i]
        label = f"Sub {i + 1}"
        color = colors[i % len(colors)]

        def _make_on_status(c=color, l=label):
            if on_status is None:
                return None

            async def _fn(msg: str):
                # await on_status(f"[bold {c}]{l}[/bold {c}] {msg}")
                await on_status(f"{l}: {msg}")
            return _fn

        # Pre-discover the relevant file so SubAgent doesn't have to search blind
        entity = _extract_entity(sub_q)
        if entity and file_search_path:
            try:
                search_out = await file_search(entity, base_path=file_search_path)
                top_file = _parse_top_file(search_out)
                if top_file:
                    # Also pre-read the file content so SubAgent doesn't need to call read_file
                    # (Ollama sometimes generates invalid tool call arguments for read_file)
                    from agentic_rag.agent.tools.read_file import read_file
                    import os
                    full_path = os.path.join(file_search_path, top_file)
                    file_content = await read_file(full_path, max_lines=60)
                    sub_q = f'Here is the content of "{top_file}":\n\n{file_content}\n\n---\n\n{sub_q}'
            except Exception:
                pass

        agent = SubAgent(
            file_search_path=file_search_path,
            on_status=_make_on_status(),
            label=label,
        )
        answer = await agent.run(sub_q, max_steps=12)
        results.append(SubResult(question=sub_q, answer=answer))

        # After each sub-question, fill placeholders in remaining questions
        # from the answer just obtained (supports chained dependency).
        for j in range(i + 1, len(remaining)):
            remaining[j] = _fill_placeholders(remaining[j], answer)

    if on_status:
        summary = "\n\n".join(f"Sub {i+1}: {r.question}\n  → {r.answer}" for i, r in enumerate(results))
        await on_status(f"[bold green]Decompose complete:[/bold green]\n{summary}")
    return DecomposeOutput(results=results)


def _fill_placeholders(text: str, answer: str) -> str:
    """Replace placeholders like [year] in *text* with values extracted from *answer*.

    Only explicitly supported placeholders are replaced:
      - ``[year]``  → last 4‑digit year found in *answer*
      - ``[team]``  → first capitalized team/club name in *answer*
      - ``[title]`` → first extracted entity (book title, person name, etc.) in *answer*
      - Natural language: "the year" / "that year" / "the same year" → year

    Generic ``[...]`` is NOT supported to avoid cross-contamination
    (e.g. a book title filling a ``[height]`` placeholder).
    """
    if "[" not in text and "year" not in text.lower():
        return text
    year = _extract_year(answer)
    if year:
        text = text.replace("[year]", year)
        text = text.replace("[Year]", year)
        text = text.replace("[YEAR]", year)
        text = text.replace("the year", year)
        text = re.sub(r"\bthat year\b", year, text)
        text = re.sub(r"\bthe same year\b", year, text)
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
    """Extract the most relevant year from a string.

    Prefers the last 4-digit number (which is usually the final/result year
    in a range like "2020-2021" or "2011-2012 season"). Falls back to the
    first 4-digit number.
    """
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
    """Extract the most likely entity keyword from a sub-question.

    Tries: parenthesized name → quoted name → 'mother/father of X' →
    first capitalized proper noun pair.
    """
    # 1. Parenthesized name: (Harriet Lane) or (James A. Garfield)
    m = re.search(r'\(([A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*)*)\)', question)
    if m:
        return m.group(1).strip()
    # 2. Quoted text
    m = re.search(r'"([^"]+)"', question)
    if m:
        return m.group(1).strip()
    # 3. Name after "mother/father/wife of X"
    m = re.search(r'(?:mother|wife|father|husband)\s+of\s+(?:the\s+)?([A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*)*[a-zA-Z)])', question)
    if m:
        return m.group(1).strip()
    # 4. First capitalized proper noun pair (handles middle initials like "James A. Garfield")
    m = re.search(r'([A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*){1,3})', question)
    if m:
        return m.group(1).strip()
    return None


def _parse_top_file(search_output: str) -> str | None:
    """Extract the best-matching filename from file_search output."""
    lines = search_output.split("\n")
    best_file = None
    best_count = 0
    for line in lines:
        m = re.match(r'\s+(.+?)\s+\((\d+)\s+match', line)
        if m:
            count = int(m.group(2))
            if count > best_count:
                best_count = count
                best_file = m.group(1)
    return best_file
