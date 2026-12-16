from __future__ import annotations

from typing import Any


async def run_sub_agent(agent: Any, question: str, max_steps: int = 10, known_facts: str = "") -> str:
    """Run a single sub-agent session.

    Extracted from ``SubAgent.run`` so the loop can evolve independently of
    the ``SubAgent`` class. ``agent`` is a ``SubAgent`` instance providing
    ``llm``, ``tools``, ``_status``, ``_user_content``, ``_tool_defs``,
    ``_system_prompt``, ``evidence`` and the helper methods.
    """
    await agent._status(f"Starting: {question[:80]}...")

    messages: list[dict] = [
        {"role": "system", "content": agent._system_prompt},
        {"role": "user", "content": agent._user_content(question, known_facts)},
    ]
    agent.evidence = []
    tool_defs = agent._tool_defs
    api_errors = 0

    for step in range(max_steps):
        result = await agent.llm.generate(messages, tools=tool_defs)
        content = (result.text or "").strip()
        tool_calls = result.tool_calls

        if content.startswith("[LLM API error"):
            api_errors, abort = await agent._api_error_step(content, api_errors, max_steps)
            if abort is not None:
                return abort
            messages.append(
                {"role": "user", "content": "The previous call failed. Try again with a valid tool call."}
            )
            continue

        if tool_calls:
            answer, rejected = await agent._submit_answer_result(tool_calls)
            if answer is not None:
                return answer
            await agent._run_tool_calls(result, tool_calls, rejected, messages)
            continue

        if content:
            answer = await agent._handle_text_only(result, content, messages)
            if answer is not None:
                return answer
            continue

        messages.append({"role": "user", "content": "Call submit_answer with your answer."})

    return agent._fallback_answer(messages)
