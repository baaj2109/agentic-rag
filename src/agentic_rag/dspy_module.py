from __future__ import annotations

import json
import re
from typing import Any

import dspy

from agentic_rag.config import settings


def build_lm(
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> dspy.LM:
    """Construct a DSPy LM wrapper from the current application settings.

    Args:
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in generated output.

    Returns:
        dspy.LM: Configured language model instance.
    """
    if settings.llm_provider == "ollama":
        model = f"ollama/{settings.ollama_model}"
        api_base = settings.ollama_base_url
    elif settings.llm_provider == "openai":
        model = settings.llm_model
        api_base = "https://api.openai.com/v1"
    else:
        raise ValueError(f"Unsupported LLM provider for DSPy: {settings.llm_provider}")

    return dspy.LM(
        model=model,
        api_base=api_base,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_reflect_lm() -> dspy.LM:
    """Build a low-temperature LM suitable for reflection / binary evaluation.

    Returns:
        dspy.LM: Low-temperature model for reflection tasks.
    """
    return build_lm(temperature=0.0, max_tokens=200)


class DSPyAgentCaller:
    """Drop-in replacement for ``LLMClient.generate`` that uses a DSPy-managed LM.

    Builds a text prompt from messages + tool definitions, calls the LM, then
    attempts to parse tool calls from the raw text output so the result can be
    routed through the same LangGraph tool-execution path.
    """

    def __init__(self, lm: dspy.LM | None = None):
        self.lm = lm or build_lm()

    async def call(
        self, messages: list[dict], tools: list[dict[str, Any]]
    ) -> dict:
        """Invoke the DSPy LM and return a dict compatible with the LangGraph state.

        Returns ``{"role": "assistant", "content": ..., "tool_calls": [...]}``
        when a tool call is parsed, or plain ``{"role": "assistant", "content": ...}``.

        Args:
            messages: Chat messages in OpenAI format.
            tools: Tool definitions the agent may invoke.

        Returns:
            dict: Assistant response with optional tool_calls.
        """
        # 將 messages + tools 轉成純文字 prompt
        prompt = self._build_prompt(messages, tools)
        # 呼叫 DSPy LM 取得回應
        response = self.lm(
            prompt, temperature=self.lm.kwargs.get("temperature", 0.3)
        )
        # DSPy 回傳 list 時取第一個元素
        raw = response[0] if isinstance(response, list) else str(response)

        # 嘗試從純文字輸出中解析工具呼叫
        parsed = self._try_parse_tool_call(raw, tools)
        if parsed:
            return parsed

        # 沒有 tool call 就當作一般文字回應
        return {"role": "assistant", "content": raw}

    def _build_prompt(
        self, messages: list[dict], tools: list[dict[str, Any]]
    ) -> str:
        """Build a flat text prompt from the OpenAI-format message and tool lists.

        Args:
            messages: Chat messages.
            tools: Tool definitions.

        Returns:
            str: Formatted prompt string.
        """
        # 列出可用工具（隱藏 submit_answer，最後統一處理）
        tool_lines = [
            f"- {t['function']['name']}: {t['function']['description']}"
            for t in tools
            if t.get("function", {}).get("name") != "submit_answer"
        ]
        tool_descriptions = "\n".join(tool_lines)
        # 產生工具呼叫格式範例
        tool_examples = "\n".join(
            self._tool_example(t) for t in tools if t.get("function", {})
        )

        system_msg = messages[0]["content"] if messages else ""
        user_msg = messages[-1]["content"] if messages else ""

        # 建構完整的 prompt：system + 工具列表 + 範例格式 + 歷史對話
        prompt = (
            f"{system_msg}\n\n"
            f"## Available Tools\n{tool_descriptions}\n\n"
            f"## Tool Call Format\n"
            f"When you want to use a tool, write EXACTLY:\n"
            f"{tool_examples}\n\n"
            f"When you are done, write:\n"
            f"submit_answer: answer=your complete answer here\n"
        )

        # 加入歷史互動記錄（略過 system 和最新的 user 訊息）
        history = []
        for m in messages[1:-1]:
            role = m["role"]
            content = m.get("content", "")
            tc = m.get("tool_calls")
            if tc:
                for t in tc:
                    history.append(
                        f"[call] {t['function']['name']} args={t['function']['arguments']}"
                    )
            elif role == "tool":
                history.append(f"[result] {content[:300]}")
            elif content:
                history.append(f"[{role}] {content[:200]}")

        if history:
            # 只保留最近 12 步歷史，避免 prompt 過長
            prompt += "\n## Previous Steps\n" + "\n".join(history[-12:])

        prompt += f"\n## Current Task\n{user_msg}\n\nYour response:"
        return prompt

    @staticmethod
    def _tool_example(t: dict) -> str:
        """Generate an example usage line for a tool (e.g. ``retrieve: query=...``).

        Args:
            t: Tool definition dict.

        Returns:
            str: Example usage string.
        """
        fn = t.get("function", {})
        name = fn.get("name", "")
        props = fn.get("parameters", {}).get("properties", {})
        args = ", ".join(f"{k}=..." for k in props)
        return f"  {name}: {args}"

    @staticmethod
    def _try_parse_tool_call(
        text: str, tools: list[dict[str, Any]]
    ) -> dict | None:
        """Try to extract a tool call from the LM's raw text output.

        Supports ``tool_name: key=value`` and JSON-argument formats.

        Args:
            text: Raw LM output text.
            tools: Tool definitions to check against.

        Returns:
            dict | None: Parsed tool call dict, or None if no tool call detected.
        """
        stripped = text.strip()
        if not stripped:
            return None

        # 逐一比對每個工具的呼叫格式
        for t in tools:
            fn = t.get("function", {})
            name = fn.get("name", "")
            if not name:
                continue

            props = fn.get("parameters", {}).get("properties", {})
            # 取得第一個參數名稱做為 key（大多工具只有一個必要參數）
            first_key = next(iter(props)) if props else None

            # 用 regex 比對 "工具名稱: 參數" 或 "工具名稱(參數)"
            m = re.search(
                rf"{re.escape(name)}\s*[:(=]\s*(.*?)$",
                stripped,
                re.IGNORECASE | re.MULTILINE,
            )
            if not m:
                continue

            raw_args = m.group(1).strip().rstrip(")")

            parsed_args: dict[str, Any] = {}

            # 先嘗試 JSON 解析（支援完整 JSON 參數格式）
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                pass

            # JSON 解析失敗時，嘗試 "key=value" 格式
            if not parsed_args and first_key:
                kv_m = re.match(
                    rf"(\w+)\s*=\s*(.+)", raw_args, re.DOTALL
                )
                if kv_m and kv_m.group(1) in props:
                    parsed_args[kv_m.group(1)] = kv_m.group(2).strip().strip("'\"")

            # 最後嘗試直接把整個參數當作第一個參數值
            if not parsed_args and first_key:
                parsed_args[first_key] = raw_args.strip().strip("'\"")

            if parsed_args:
                # 回傳與 LLMClient.generate 相容的格式
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{name}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(parsed_args),
                            },
                        }
                    ],
                }

        return None


class DSPyReflector:
    """DSPy-based answer-quality verifier used in the reflect node.

    Prompt the LM to classify an answer as SUFFICIENT or INSUFFICIENT,
    with up to 3 retries for empty responses.
    """

    PROMPT = (
        "Does the agent's response answer the user's question?\n"
        "\n"
        "Question: {question}\n"
        "Agent: {answer}\n"
        "Evidence: {chunks}\n"
        "\n"
        "Reply SUFFICIENT or INSUFFICIENT:"
    )

    def __init__(self, lm: dspy.LM | None = None):
        self.lm = lm or build_reflect_lm()

    async def call(self, question: str, answer: str, chunks: str) -> tuple[bool, str]:
        """Evaluate whether the answer is sufficient.

        Args:
            question: The original user question.
            answer: The agent's answer to evaluate.
            chunks: Retrieved knowledge-base chunks for context.

        Returns:
            tuple[bool, str]: (is_sufficient, feedback_or_empty_string).
        """
        prompt = self.PROMPT.format(
            question=question,
            answer=answer,
            chunks=chunks or "(none)",
        )

        # 最多重試 3 次，避免空回應
        for attempt in range(3):
            if attempt > 0:
                import asyncio
                await asyncio.sleep(0.1)

            response = self.lm(prompt, temperature=0.0)
            content = response[0] if isinstance(response, list) else str(response)
            content = (content or "").strip().upper()

            if not content:
                continue

            # 判斷是否充分回答（需精確匹配，避免 INSUFFICIENT 誤判為 SUFFICIENT）
            if content == "SUFFICIENT" or content.startswith("SUFFICIENT:"):
                return True, ""

            # 解析 INSUFFICIENT 後的具體原因
            for prefix in ["INSUFFICIENT:", "INSUFFICIENT"]:
                if content.startswith(prefix.upper()):
                    feedback = content[len(prefix.upper()):].strip()
                    if len(feedback) > 3:
                        return False, feedback
                    break

        # 3 次都失敗就回傳預設 feedback
        return False, f"the answer did not fully address: {question}"


class DSPyCompilationPipeline:
    """Train the DSPyReflector via few-shot bootstrapping from logged interaction data."""

    def __init__(self, lm: dspy.LM | None = None):
        self.lm = lm or build_lm()
        dspy.configure(lm=self.lm)

    def collect_training_data(
        self,
        log_file: str,
        output_file: str,
    ) -> list[dict]:
        """Read a JSONL log file and write it to a training file.

        Args:
            log_file: Path to input JSONL log file.
            output_file: Path to output JSONL training file.

        Returns:
            list[dict]: All parsed records.
        """
        import json

        examples = []
        with open(log_file) as f:
            for line in f:
                record = json.loads(line.strip())
                examples.append(record)

        with open(output_file, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        print(f"Collected {len(examples)} training examples → {output_file}")
        return examples

    def compile_reflect(
        self,
        trainset: list[dict],
        valset: list[dict] | None = None,
    ) -> str:
        """Compile an optimised few-shot version of DSPyReflector.

        Args:
            trainset: Training examples.
            valset: Optional validation examples.

        Returns:
            str: The compiled optimised program.
        """
        reflect = DSPyReflector(self.lm)

        def metric(example, prediction, trace=None):
            return 1.0 if prediction.verdict == example.verdict else 0.0

        from dspy.teleprompt import BootstrapFewShot

        optimizer = BootstrapFewShot(metric=metric, max_bootstrapped_demos=4, max_labeled_demos=8)

        optimized = optimizer.compile(
            reflect,
            trainset=trainset,
            valset=valset,
        )

        return optimized

    def evaluate(
        self,
        testset: list[dict],
    ) -> dict:
        """Evaluate the reflect pipeline accuracy on a held-out test set.

        Args:
            testset: Test examples with expected verdicts.

        Returns:
            dict: Accuracy metrics (accuracy, correct, total).
        """
        correct = 0
        total = len(testset)
        for ex in testset:
            is_sufficient, _ = reflect.call(ex["question"], ex["answer"], ex.get("chunks", ""))
            if is_sufficient == (ex.get("expected_verdict") == "SUFFICIENT"):
                correct += 1

        accuracy = correct / total if total > 0 else 0.0
        return {"accuracy": accuracy, "correct": correct, "total": total}
