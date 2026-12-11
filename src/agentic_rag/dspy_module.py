from __future__ import annotations

import json
import re
from typing import Any

import dspy

from agentic_rag.config import settings


def build_lm(temperature: float = 0.3, max_tokens: int = 4096) -> dspy.LM:
    """Construct a DSPy LM wrapper from the current application settings.

    Args:
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in generated output.

    Returns:
        dspy.LM: Configured language model instance.
    """
    if settings.llm_provider == "ollama":  # Ollama 本地模型
        model = f"ollama/{settings.ollama_model}"  # 組合 Ollama 模型名稱
        api_base = settings.ollama_base_url  # Ollama API 基底 URL
    elif settings.llm_provider == "openai":  # OpenAI 雲端模型
        model = settings.llm_model  # OpenAI 模型名稱
        api_base = "https://api.openai.com/v1"  # OpenAI API 基底 URL
    elif settings.llm_provider == "gemini":  # Gemini 模型（OpenAI 相容介面）
        model = f"openai/{settings.gemini_model}"  # 以 openai/ 前綴指定 Gemini 模型
        api_base = "https://generativelanguage.googleapis.com/v1beta/openai/"  # Gemini OpenAI 相容端點
    elif settings.llm_provider == "openrouter":  # OpenRouter 路由服務
        model = settings.llm_model  # OpenRouter 模型名稱
        api_base = "https://openrouter.ai/api/v1"  # OpenRouter API 基底 URL
    elif settings.llm_provider == "nvidia":  # NVIDIA NIM 服務
        model = settings.llm_model  # NVIDIA 模型名稱
        api_base = "https://integrate.api.nvidia.com/v1"  # NVIDIA API 基底 URL
    elif settings.llm_provider == "opencode":  # OpenCode 推論服務
        model = settings.llm_model  # OpenCode 模型名稱
        api_base = "https://opencode.ai/inference/openai/v1"  # OpenCode API 基底 URL
    else:
        raise ValueError(f"Unsupported LLM provider for DSPy: {settings.llm_provider}")  # 不支援的提供者則拋出錯誤

    return dspy.LM(
        model=model, api_base=api_base, temperature=temperature, max_tokens=max_tokens
    )  # 建立並回傳 DSPy 語言模型實例


def build_reflect_lm() -> dspy.LM:
    """Build a low-temperature LM suitable for reflection / binary evaluation.

    Returns:
        dspy.LM: Low-temperature model for reflection tasks.
    """
    return build_lm(temperature=0.0, max_tokens=200)  # 以低溫度建立反射用語言模型


class DSPyAgentCaller:
    """Drop-in replacement for ``LLMClient.generate`` that uses a DSPy-managed LM.

    Builds a text prompt from messages + tool definitions, calls the LM, then
    attempts to parse tool calls from the raw text output so the result can be
    routed through the same LangGraph tool-execution path.
    """

    def __init__(self, lm: dspy.LM | None = None):
        """Initialize the DSPy agent caller.

        Args:
            lm: Optional DSPy language model instance. Defaults to settings-based LM.
        """
        self.lm = lm or build_lm()  # 若未提供 LM，則依 settings 建立預設 LM

    async def call(self, messages: list[dict], tools: list[dict[str, Any]]) -> dict:
        """Invoke the DSPy LM and return a dict compatible with the LangGraph state.

        Returns ``{"role": "assistant", "content": ..., "tool_calls": [...]}``
        when a tool call is parsed, or plain ``{"role": "assistant", "content": ...}``.

        Args:
            messages: Chat messages in OpenAI format.
            tools: Tool definitions the agent may invoke.

        Returns:
            dict: Assistant response with optional tool_calls.
        """
        # 將 messages + tools 轉成純文字 prompt，以便讓不支援 chat 格式的 DSPy LM 處理
        prompt = self._build_prompt(messages, tools)
        # 呼叫 DSPy LM 取得回應
        response = self.lm(prompt, temperature=self.lm.kwargs.get("temperature", 0.3))
        # DSPy 回傳 list 時取第一個元素做為回應字串
        raw = response[0] if isinstance(response, list) else str(response)

        # 嘗試從純文字輸出中解析工具呼叫（例如 "retrieve: query=..."）
        parsed = self._try_parse_tool_call(raw, tools)
        if parsed:
            return parsed

        # 如果解析不到任何工具呼叫，就當作一般 assistant 文字回應
        return {"role": "assistant", "content": raw}

    def _build_prompt(self, messages: list[dict], tools: list[dict[str, Any]]) -> str:
        """Build a flat text prompt from the OpenAI-format message and tool lists.

        Args:
            messages: Chat messages.
            tools: Tool definitions.

        Returns:
            str: Formatted prompt string.
        """
        # 列出可用工具（隱藏 submit_answer，這部分最後會統一處理格式）
        tool_lines = [
            f"- {t['function']['name']}: {t['function']['description']}"
            for t in tools
            if t.get("function", {}).get("name") != "submit_answer"
        ]
        tool_descriptions = "\n".join(tool_lines)  # 將工具描述合併為字串
        # 產生工具呼叫格式範例，讓模型知道該怎麼寫出正確的 call
        tool_examples = "\n".join(self._tool_example(t) for t in tools if t.get("function", {}))  # 產生工具呼叫格式範例

        system_msg = messages[0]["content"] if messages else ""  # 取第一則訊息作為系統提示
        user_msg = messages[-1]["content"] if messages else ""  # 取最後一則訊息作為使用者任務

        # 建構完整的 prompt：包含系統指令、工具清單、範例格式說明以及歷史對話
        prompt = (
            f"{system_msg}\n\n"
            f"## Available Tools\n{tool_descriptions}\n\n"
            f"## Tool Call Format\n"
            f"When you want to use a tool, write EXACTLY:\n"
            f"{tool_examples}\n\n"
            f"When you are done, write:\n"
            f"submit_answer: answer=your complete answer here\n"
        )

        # 加入歷史互動記錄（略過第一則 system 和最後一則 user 訊息）
        history = []
        for m in messages[1:-1]:
            role = m["role"]
            content = m.get("content", "")
            tc = m.get("tool_calls")
            if tc:
                # 記錄過去的工具調用
                for t in tc:
                    history.append(f"[call] {t['function']['name']} args={t['function']['arguments']}")
            elif role == "tool":
                # 記錄工具執行的結果（節錄前 300 字）
                history.append(f"[result] {content[:300]}")
            elif content:
                # 記錄之前的對話內容
                history.append(f"[{role}] {content[:200]}")

        if history:
            # 只保留最近 12 步歷史，防止 prompt 太長導致模型混亂或 token 超限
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
        fn = t.get("function", {})  # 取得工具 function 定義
        name = fn.get("name", "")  # 工具名稱
        props = fn.get("parameters", {}).get("properties", {})  # 參數屬性
        args = ", ".join(f"{k}=..." for k in props)  # 組合參數範例
        return f"  {name}: {args}"  # 回傳範例使用字串

    @staticmethod
    def _try_parse_tool_call(text: str, tools: list[dict[str, Any]]) -> dict | None:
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

        # 逐一比對每個工具的名稱，嘗試在輸出中尋找對應的呼叫格式
        for t in tools:
            fn = t.get("function", {})
            name = fn.get("name", "")
            if not name:
                continue

            props = fn.get("parameters", {}).get("properties", {})
            # 取得第一個參數名稱做為 key（本專案大多數工具只有一個必要參數，如 query 或 content）
            first_key = next(iter(props)) if props else None

            # 用 regex 比對 "工具名稱: 參數" 或 "工具名稱(參數)" 這種自然語言格式
            m = re.search(rf"{re.escape(name)}\s*[:(=]\s*(.*?)$", stripped, re.IGNORECASE | re.MULTILINE)
            if not m:
                continue

            raw_args = m.group(1).strip().rstrip(")")

            parsed_args: dict[str, Any] = {}

            # 策略 1：嘗試 JSON 解析（支援模型產出標準 JSON 參數格式的情況）
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                pass

            # 策略 2：如果 JSON 解析失敗，嘗試解析 "key=value" 格式
            if not parsed_args and first_key:
                kv_m = re.match(r"(\w+)\s*=\s*(.+)", raw_args, re.DOTALL)
                if kv_m and kv_m.group(1) in props:
                    parsed_args[kv_m.group(1)] = kv_m.group(2).strip().strip("'\"")

            # 策略 3：最後手段，直接把冒號後的所有文字當作第一個參數的值
            if not parsed_args and first_key:
                parsed_args[first_key] = raw_args.strip().strip("'\"")

            if parsed_args:
                # 封裝成與 LLMClient.generate 回傳格式一致的字典，確保下游邏輯透明
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{name}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(parsed_args)},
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
        """Initialize the DSPy reflector.

        Args:
            lm: Optional DSPy language model instance (recommends low temperature).
        """
        self.lm = lm or build_reflect_lm()  # 若未提供 LM，則建立低溫度反射模型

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
            question=question, answer=answer, chunks=chunks or "(none)"
        )  # 填入問題、答案與證據形成評估 prompt

        # 為了避免模型回傳空內容（在 local LLM 較常發生），設定最多重試 3 次
        for attempt in range(3):
            if attempt > 0:
                import asyncio

                await asyncio.sleep(0.1)

            response = self.lm(prompt, temperature=0.0)
            content = response[0] if isinstance(response, list) else str(response)
            content = (content or "").strip().upper()  # 去除空白並轉大寫，方便比對

            if not content:
                continue

            # 判斷是否充分回答
            # 注意：需精確匹配開頭，避免 "INSUFFICIENT" 關鍵字被 "SUFFICIENT" 誤判
            if content == "SUFFICIENT" or content.startswith("SUFFICIENT:"):
                return True, ""

            # 解析 INSUFFICIENT 原因，提取出具體的改進建議 (feedback)
            for prefix in ["INSUFFICIENT:", "INSUFFICIENT"]:
                if content.startswith(prefix.upper()):
                    feedback = content[len(prefix.upper()) :].strip()
                    if len(feedback) > 3:
                        return False, feedback
                    break

        # 如果 3 次嘗試都無法得到有效回覆，回傳預設的不足提示
        return False, f"the answer did not fully address: {question}"


class DSPyCompilationPipeline:
    """Train the DSPyReflector via few-shot bootstrapping from logged interaction data."""

    def __init__(self, lm: dspy.LM | None = None):
        """Initialize the compilation pipeline.

        Args:
            lm: The language model used for bootstrapping and optimization.
        """
        self.lm = lm or build_lm()  # 若未提供 LM，則依 settings 建立預設 LM
        dspy.configure(lm=self.lm)  # 設定 DSPy 全域使用的語言模型

    def collect_training_data(self, log_file: str, output_file: str) -> list[dict]:
        """Read a JSONL log file and write it to a training file.

        Args:
            log_file: Path to input JSONL log file.
            output_file: Path to output JSONL training file.

        Returns:
            list[dict]: All parsed records.
        """
        import json

        examples = []  # 收集所有訓練範例
        with open(log_file) as f:  # 讀取 JSONL 日誌檔
            for line in f:
                record = json.loads(line.strip())  # 解析每一行 JSON 紀錄
                examples.append(record)  # 加入範例清單

        with open(output_file, "w") as f:  # 寫出訓練檔
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")  # 逐筆寫入 JSON

        print(f"Collected {len(examples)} training examples → {output_file}")  # 印出收集數量
        return examples  # 回傳所有解析後的紀錄

    def compile_reflect(self, trainset: list[dict], valset: list[dict] | None = None) -> str:
        """Compile an optimised few-shot version of DSPyReflector.

        Args:
            trainset: Training examples.
            valset: Optional validation examples.

        Returns:
            str: The compiled optimised program.
        """
        reflect = DSPyReflector(self.lm)  # 建立待編譯的反射器

        def metric(example, prediction, trace=None):  # 評估指標：verdict 是否一致
            return 1.0 if prediction.verdict == example.verdict else 0.0

        from dspy.teleprompt import BootstrapFewShot  # 載入 BootstrapFewShot 最佳化器

        optimizer = BootstrapFewShot(metric=metric, max_bootstrapped_demos=4, max_labeled_demos=8)  # 設定最佳化器

        optimized = optimizer.compile(reflect, trainset=trainset, valset=valset)  # 編譯最佳化版本

        return optimized  # 回傳編譯後的程式

    def evaluate(self, testset: list[dict]) -> dict:
        """Evaluate the reflect pipeline accuracy on a held-out test set.

        Args:
            testset: Test examples with expected verdicts.

        Returns:
            dict: Accuracy metrics (accuracy, correct, total).
        """
        correct = 0  # 答對計數
        total = len(testset)  # 測試集總數
        reflect = DSPyReflector(self.lm)  # 建立反射器
        for ex in testset:  # 逐一評估
            is_sufficient, _ = reflect.call(ex["question"], ex["answer"], ex.get("chunks", ""))  # 執行反射評估
            if is_sufficient == (ex.get("expected_verdict") == "SUFFICIENT"):  # 與預期 verdict 比對
                correct += 1  # 答對則計數加一

        accuracy = correct / total if total > 0 else 0.0  # 計算準確率
        return {"accuracy": accuracy, "correct": correct, "total": total}  # 回傳指標
