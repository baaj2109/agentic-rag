from __future__ import annotations

import json
import re

from agentic_rag.llm.client import LLMClient

# 評分 prompt：要求 LLM 以 JSON 格式回傳 correctness 與 groundedness 分數（1-5）
# 注意：不使用 explanation 欄位，避免字串內含括弧幹擾解析
JUDGE_SYSTEM_PROMPT = """You are an impartial judge evaluating the quality of an AI agent's answer.
Score the answer on two dimensions (1-5):

1. **correctness**: Does the answer correctly address the question? Is it factually accurate?
2. **groundedness**: Is the answer specific and concrete (file paths, function names, code snippets)?

Respond with valid JSON only, no markdown fences, no extra text:
{"correctness": <int 1-5>, "groundedness": <int 1-5>}"""

JUDGE_USER_PROMPT = """Question: {question}

Agent's answer: {answer}

Expected answer should contain these keywords/concepts: {expected_hints}

Score now (respond with JSON only):"""


def _extract_json(text: str) -> dict | None:
    """Extract a JSON object from LLM response using multiple strategies.

    Order:
      1. Try parsing the entire trimmed text as JSON.
      2. Find a `````json```` code fence and parse its content.
      3. Find the first ``{`` … ``}`` pair (outermost) and parse.
    """
    if not text:  # 空回應無法解析
        return None

    # Strategy 1: 整段文字就是純 JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Strategy 2: 程式碼圍欄 ```json ... ```
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Strategy 3: 取第一個 { 到最後一個 } 之間的內容
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    return None


async def judge_answer(question: str, answer: str, expected_hints: list[str] | None = None) -> tuple[float, float]:
    """Call LLM to score answer correctness and groundedness.

    Args:
        question: The original benchmark question.
        answer: The agent's final answer.
        expected_hints: Keywords/concepts the answer should contain.

    Returns:
        Tuple of (correctness_score, groundedness_score), each 1.0–5.0.
        Falls back to 3.0 for both when parsing fails.
    """
    # 組裝評分 prompt，帶入問題、答案與預期關鍵詞
    hints = ", ".join(expected_hints) if expected_hints else "(none provided)"
    sys_prompt = JUDGE_SYSTEM_PROMPT
    user_prompt = JUDGE_USER_PROMPT.format(question=question, answer=answer or "(empty)", expected_hints=hints)

    llm = LLMClient()  # 建立 LLM 客戶端
    result = await llm.generate(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.0,
        max_tokens=1024,
    )
    content = result.text  # 取得回應文字

    parsed = _extract_json(content)  # 嘗試從回應萃取 JSON
    if parsed:
        try:
            correctness = float(parsed.get("correctness", 3))  # 取得正確性分數
            groundedness = float(parsed.get("groundedness", 3))  # 取得紮根性分數
            return min(correctness, 5.0), min(groundedness, 5.0)  # 上限 5.0
        except (TypeError, ValueError):
            pass

    return 3.0, 3.0  # 解析失敗時的預設分數
