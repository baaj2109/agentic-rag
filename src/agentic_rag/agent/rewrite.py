from __future__ import annotations

from agentic_rag.config import settings
from agentic_rag.llm.client import LLMClient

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
   - Example: if history shows the task was "What is my future wife's name given <multi-hop condition>?" and the input is "ok", output the original multi-hop question unchanged. Do not invent a new subject.
   - Example: if the input is "這是我的問題嗎", output "Continue the previous task: <ORIGINAL task question>." — do NOT output "詹姆斯·A·加菲尔德的母亲是谁？".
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


async def rewrite_question(question: str, history: str = "", llm: LLMClient | None = None, current_path: str | None = None) -> str:
    """Rewrite a user question for better semantic retrieval.

    Args:
        question: Original user question.
        history: Formatted conversation history.
        llm: Optional LLM client instance.
        current_path: The agent's current base search path (if any). When the
            agent is already at a path, the rewrite must not turn a normal
            research question into a path-switch request.

    Returns:
        str: Rewritten question.
    """
    if llm is None:
        llm = LLMClient()

    if settings.debug:
        print("\n─── [rewrite] ───")
        print(f"  in.question = {question[:200]}")
        if current_path:
            print(f"  in.current_path = {current_path}")
        if history:
            print(f"  in.history_len = {len(history)}")

    result = await llm.generate(
        [{"role": "user", "content": REWRITE_PROMPT.format(
            question=question, history=history or "(no history)",
            current_path=current_path or "(none)",
        )}],
    )
    rewritten = (result.get("content") or "").strip()
    if not rewritten:
        rewritten = question

    if settings.debug:
        print(f"  out.rewritten = {rewritten[:200]}")

    return rewritten
