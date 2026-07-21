from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable


async def decompose(
    questions: str,
    file_search_path: str | None = None,
    on_status: Callable[[str], Awaitable[None]] | None = None,
) -> str:
    """Break a multi-hop question into sub-questions, answer each independently.

    Each sub-question gets its own mini agent session with isolated context,
    preventing cross-contamination (e.g. confusing Garfield's mother with his wife).
    Sub-questions can search files independently and return their findings.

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
        return "Error: no sub-questions provided."

    colors = ["cyan", "magenta", "green", "yellow", "blue"]
    results: list[str] = []
    for i, sub_q in enumerate(parsed):
        label = f"Sub {i + 1}"
        color = colors[i % len(colors)]

        def _make_on_status(c=color, l=label):
            if on_status is None:
                return None

            async def _fn(msg: str):
                await on_status(f"[bold {c}]{l}[/bold {c}] {msg}")
            return _fn

        # Pre-discover the relevant file so SubAgent doesn't have to search blind
        entity = _extract_entity(sub_q)
        if entity and file_search_path:
            try:
                search_out = await file_search(entity, base_path=file_search_path)
                top_file = _parse_top_file(search_out)
                if top_file:
                    sub_q = f'Read "{top_file}". {sub_q}'
            except Exception:
                pass

        agent = SubAgent(
            file_search_path=file_search_path,
            on_status=_make_on_status(),
            label=label,
        )
        answer = await agent.run(sub_q)
        results.append(f"Sub-question {i + 1}: {sub_q}\n  → {answer}")

    summary = "\n\n".join(results)
    if on_status:
        await on_status(f"[bold green]Decompose complete:[/bold green]\n{summary}")
    return summary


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
    m = re.search(r'(?:mother|wife|father|husband)\s+of\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)', question)
    if m:
        return m.group(1).strip()
    # 4. First capitalized proper noun pair
    m = re.search(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})', question)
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
