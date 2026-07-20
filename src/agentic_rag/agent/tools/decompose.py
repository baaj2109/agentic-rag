from __future__ import annotations

import json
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
