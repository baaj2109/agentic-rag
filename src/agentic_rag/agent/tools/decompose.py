from __future__ import annotations

import json

from agentic_rag.agent.sub_agent import SubAgent


async def decompose(questions: str, file_search_path: str | None = None) -> str:
    """Break a multi-hop question into sub-questions, answer each independently.

    Each sub-question gets its own mini agent session with isolated context,
    preventing cross-contamination (e.g. confusing Garfield's mother with his wife).
    Sub-questions can search files independently and return their findings.

    Args:
        questions: JSON array of sub-question strings,
            e.g. ``["What is the 15th first lady's mother's first name?",
            "What is Garfield's mother's maiden name?"]``
            Or a plain multi-line list (one sub-question per line).
        file_search_path: The current file search base path (injected by the system).

    Returns:
        A structured summary of each sub-question and its answer.
    """
    # Parse questions
    parsed: list[str] = []
    stripped = questions.strip()

    # Try JSON array first
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            pass

    if not parsed:
        # Fall back to line-by-line (non-empty, non-comment lines)
        for line in stripped.split("\n"):
            line = line.strip().strip("-*").strip()
            if line and not line.startswith("#"):
                parsed.append(line)

    if not parsed:
        return "Error: no sub-questions provided."

    results: list[str] = []
    for i, sub_q in enumerate(parsed):
        agent = SubAgent(file_search_path=file_search_path)
        answer = await agent.run(sub_q)
        results.append(f"Sub-question {i + 1}: {sub_q}\n  → {answer}")

    return "\n\n".join(results)
