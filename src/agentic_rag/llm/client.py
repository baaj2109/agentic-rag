from __future__ import annotations

import json
import re
import time
import uuid
from functools import cache
from typing import Any, TypeVar

from openai import AsyncOpenAI as OpenAI
from pydantic import BaseModel

from agentic_rag.config import settings
from agentic_rag.tracing import get_tracer
from agentic_rag.utils import retry

T = TypeVar("T", bound=BaseModel)


class ToolCall(BaseModel):
    """A single tool/function call from the LLM."""

    id: str = ""
    name: str = ""
    arguments: dict | str = ""


class GenerateOutput(dict):
    """Structured output from generate(). Dict-compatible for backward compatibility.

    Attributes:
        text: The LLM's text response.
        tool_calls: List of ToolCall objects.
        usage: Token usage dict.
    """

    def __init__(self, text: str = "", tool_calls: list[ToolCall] | None = None, usage: dict | None = None, **kwargs):
        super().__init__(text=text, tool_calls=tool_calls or [], usage=usage, **kwargs)
        self._text = text
        self._tool_calls = tool_calls or []
        self._usage = usage

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str):
        self._text = value
        super().__setitem__("text", value)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self._tool_calls

    @tool_calls.setter
    def tool_calls(self, value: list[ToolCall]):
        """Set the tool calls list.

        Args:
            value: List of ToolCall objects
        """
        self._tool_calls = value
        super().__setitem__("tool_calls", value)

    @property
    def usage(self) -> dict | None:
        """Get the usage dict."""
        return self._usage

    @usage.setter
    def usage(self, value: dict | None):
        """Set the usage dict.

        Args:
            value: Token usage dict
        """
        self._usage = value
        super().__setitem__("usage", value)

    def model_dump(self) -> dict:
        """Return this completion in Chat Completions message format.

        ``GenerateOutput`` is appended to the conversation history after every
        agent turn.  That history is sent back to the provider on the next
        turn, so it must be an assistant message rather than our convenient
        internal ``text/name/arguments`` representation.  In particular,
        OpenAI-compatible APIs require tool calls to be nested under
        ``function`` and their arguments to be a JSON string.
        """
        message: dict[str, Any] = {"role": "assistant", "content": self._text or None}
        if self._tool_calls:
            # 將工具呼叫轉為 OpenAI Chat Completions 格式
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": (
                            tc.arguments
                            if isinstance(tc.arguments, str)
                            else json.dumps(tc.arguments, ensure_ascii=False)
                        ),
                    },
                }
                for tc in self._tool_calls
            ]
        return message


def _debug_log(msg: str):
    """Log a debug message to the console if debug mode is enabled.

    Args:
        msg: The message to log.
    """
    if not settings.debug:
        return
    import logging

    logging.getLogger(__name__).debug("[DEBUG] %s", msg)


# Sentinel：OpenAI responses.parse 失敗、需要走 tool-calling 後備方案。
# 不能用 None，因為 output_parsed 本身可能合法回傳 None。
_OPENAI_PARSE_FAILED = object()


class LLMClient:
    """Unified LLM client that abstracts OpenAI, Anthropic, and Ollama providers.

    Handles message formatting, tool calling, and provider-specific quirks.
    """

    def __init__(self):
        """Initialize the LLM client using settings-defined provider and model."""
        # 讀取設定中的 LLM 提供者
        self.provider = settings.llm_provider
        if self.provider == "ollama":
            self.model = settings.ollama_model
        elif self.provider == "gemini":
            self.model = settings.gemini_model
        elif self.provider == "opencode":
            self.model = settings.opencode_model or settings.llm_model
        else:
            self.model = settings.llm_model
        # 建立對應的 API 客戶端
        self._client = self._build_client()
        # 取得追蹤器實例
        self._tracer = get_tracer()

    def _build_client(self):
        """Return the provider-specific API client instance.

        Returns:
            OpenAI | AsyncAnthropic: Provider client
        """
        _debug_log(f"Using LLM provider: {self.provider}")
        # OpenAI 提供者
        if self.provider == "openai":
            key = settings.openai_api_key
            _debug_log(f"OpenAI API key: ...{key[-4:]}" if key else "OpenAI API key: (not set)")
            return OpenAI(api_key=key)
        # Anthropic 提供者
        if self.provider == "anthropic":
            from anthropic import AsyncAnthropic

            key = settings.anthropic_api_key
            _debug_log(f"Anthropic API key: ...{key[-4:]}" if key else "Anthropic API key: (not set)")
            return AsyncAnthropic(api_key=key)
        # Ollama 本機模型（相容 OpenAI API）
        if self.provider == "ollama":
            # Ollama 提供相容 OpenAI 的 API 端點
            _debug_log("Ollama API key: ollama")
            return OpenAI(base_url=f"{settings.ollama_base_url}/v1", api_key="ollama")
        # OpenRouter 聚合提供者
        if self.provider == "openrouter":
            key = settings.openrouter_api_key
            _debug_log(f"OpenRouter API key: ...{key[-4:]}" if key else "OpenRouter API key: (not set)")
            return OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")
        # Google Gemini 提供者
        if self.provider == "gemini":
            key = settings.gemini_api_key
            _debug_log(f"Gemini API key: ...{key[-4:]}" if key else "Gemini API key: (not set)")
            return OpenAI(api_key=key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
        # NVIDIA 提供者
        if self.provider == "nvidia":
            key = settings.nvidia_api_key
            _debug_log(f"NVidia API key: ...{key[-4:]}" if key else "NVidia API key: (not set)")
            return OpenAI(api_key=key, base_url="https://integrate.api.nvidia.com/v1")
        # OpenCode 提供者
        if self.provider == "opencode":
            key = settings.opencode_api_key
            _debug_log(f"OpenCode API key: ...{key[-4:]}" if key else "OpenCode API key: (not set)")
            # Go 端點需要穩定的 session id；Zen 端點帶上也無害。
            self._session_id = str(uuid.uuid4())
            return OpenAI(
                api_key=key,
                base_url=settings.opencode_base_url,
                default_headers={"x-opencode-session": self._session_id},
            )

        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    async def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        tool_choice: dict | str | None = None,
    ) -> GenerateOutput:
        """Send a chat completion request and return structured output.

        Args:
            messages: Chat messages in OpenAI format.
            tools: Tool definitions for function calling.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the response.
            tool_choice: Controls which tool is called.

        Returns:
            GenerateOutput with text, tool_calls, and usage.
        """
        trace = self._tracer.start_trace("llm_call", input=messages, metadata={"provider": self.provider})
        # 啟動 Langfuse 追蹤的 generation 節點
        gen = (
            trace.start_generation(
                name="chat_completion",
                model=self.model,
                input={"messages": messages, "tools": tools},
                metadata={"provider": self.provider},
            )
            if trace
            else None
        )

        try:
            kwargs = dict(
                model=self.model, messages=messages, tools=tools, temperature=temperature, max_tokens=max_tokens
            )
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice

            usage = None
            if self.provider == "ollama":
                # Ollama 需關閉思考模式
                extra = dict(kwargs.get("extra_body") or {})
                extra["think"] = False
                kwargs["extra_body"] = extra

            if self.provider == "anthropic":
                out, usage = await self._generate_anthropic(**kwargs)
            else:
                # 呼叫 OpenAI 相容 API
                resp = await self._client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message

                text = msg.content or ""
                if not text:
                    # 若無 content，嘗試讀取 reasoning 欄位
                    for attr in ("reasoning", "reasoning_content"):
                        val = getattr(msg, attr, None)
                        if val:
                            text = val
                            break

                tool_calls = []
                if msg.tool_calls:
                    # 解析工具呼叫
                    tool_calls = [
                        ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments)
                        for tc in msg.tool_calls
                    ]

                usage = None
                if resp.usage:
                    usage = {
                        "input": resp.usage.prompt_tokens,
                        "output": resp.usage.completion_tokens,
                        "total": resp.usage.total_tokens,
                    }
                _debug_log(f"LLM usage: {usage}")

                out = GenerateOutput(text=text, tool_calls=tool_calls, usage=usage)

        except Exception as e:
            _debug_log(f"tools: {tools}")
            _debug_log(f"LLM API failed: {e}")
            out = GenerateOutput(text=f"[LLM API error: {e}]")
            usage = None

        if gen:
            gen.end(output=out.model_dump(), usage=usage)
        if trace:
            trace.end()

        return out

    async def generate_structured(
        self, messages: list[dict], schema: type[T], temperature: float = 0.0, max_tokens: int = 256
    ) -> T | None:
        """Generate structured output using provider-native mechanisms.

        - OpenAI: uses responses.parse() (native structured output)
        - Ollama/others: uses tool calling with forced tool_choice

        Args:
            messages: Chat messages in OpenAI format.
            schema: Pydantic model class defining the output schema.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the response.

        Returns:
            Parsed Pydantic model instance, or None on failure.
        """
        trace = self._tracer.start_trace("llm_call_structured", input=messages, metadata={"provider": self.provider})

        # 嘗試使用 OpenAI 原生 structured output
        if self.provider == "openai":
            parsed = await self._openai_structured_parse(messages, schema, temperature, max_tokens, trace)
            if parsed is not _OPENAI_PARSE_FAILED:  # 解析成功（含回傳 None）→ 直接結束
                return parsed

        # 工具呼叫後備方案（Ollama 與其他提供者）
        try:
            return await self._structured_via_tool_calling(messages, schema, temperature, max_tokens, trace)
        except Exception as e:
            _debug_log(f"Structured output tool calling failed: {e}")
            if trace:
                trace.end(output={"error": str(e)})
            return None

    async def _openai_structured_parse(
        self, messages: list[dict], schema: type[T], temperature: float, max_tokens: int, trace
    ) -> T | None | object:
        """OpenAI 原生 structured output（responses.parse）。

        回傳 ``_OPENAI_PARSE_FAILED`` sentinel 表示失敗需走後備方案；
        其餘回傳值（含 ``None``）視為解析完成。
        """
        try:
            response = await self._client.responses.parse(
                model=self.model, input=messages, text_format=schema, temperature=temperature, max_tokens=max_tokens
            )
            result = response.output_parsed
            if trace:
                trace.end(output={"parsed": str(result)[:300]})

            _debug_log(f"""Structured output (responses.parse)\n
                messages: {messages}\n
                response: {response}\n""")
            return result
        except Exception as e:
            _debug_log(f"responses.parse() failed, falling back to tool calling: {e}")
            return _OPENAI_PARSE_FAILED

    async def _structured_via_tool_calling(
        self, messages: list[dict], schema: type[T], temperature: float, max_tokens: int, trace
    ) -> T | None:
        """工具呼叫後備方案：強制模型呼叫 submit_result 工具取得結構化結果。

        流程：組 tool 定義 → ``generate``（tool_choice 強制）→ 有 tool_calls
        則驗證參數；沒有則嘗試從純文字內容重建（Ollama 常忽略 tool_choice）。
        """
        tool_name = "submit_result"
        tool_def = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": "Submit the structured result. Call this tool with the answer fields.",
                "parameters": schema.model_json_schema(),
            },
        }
        # Force tool_choice so the LLM must call the tool, not just talk about it
        tool_choice = {"type": "function", "function": {"name": tool_name}}
        # Ensure enough tokens for the LLM to reach the tool call
        effective_max_tokens = max(max_tokens, 1024)
        out = await self.generate(
            messages,
            tools=[tool_def],
            temperature=temperature,
            max_tokens=effective_max_tokens,
            tool_choice=tool_choice,
        )
        content = out.text.strip()
        tool_calls = out.tool_calls

        if tool_calls:
            # 從強制的工具呼叫中取出參數
            tc = tool_calls[0]
            arguments_raw = tc.arguments if isinstance(tc.arguments, str) else json.dumps(tc.arguments)
            parsed = schema.model_validate_json(arguments_raw)
            if trace:
                trace.end(output={"parsed": str(parsed)[:300]})
            _debug_log(f"""Structured output (tool calling)\n
                messages: {messages}\n
                tool_call_args: {arguments_raw}\n
                parsed: {parsed}\n""")
            return parsed

        # Ollama sometimes ignores tool_choice and outputs text directly.
        # Try to construct the model from the text content.
        if content:
            parsed = self._parse_structured_from_content(schema, content, trace)
            if parsed is not None:
                return parsed

        _debug_log(f"Structured output failed: no tool call and no JSON in content: {content[:200]}")
        if trace:
            trace.end(output={"error": "no tool call, no JSON"})
        return None

    def _parse_structured_from_content(self, schema: type[T], content: str, trace) -> T | None:
        """從純文字內容重建結構化結果（tool_choice 被忽略時的後備）。

        嘗試順序：去 ``<think>`` 標籤 → 抓第一個 ``{...}`` JSON → 驗證；
        失敗且 schema 只有單一欄位且內容簡短時，直接把文字當該欄位值。
        """
        content_clean = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        # Try JSON extraction from content
        json_match = re.search(r"\{[^{}]*\}", content_clean)
        if json_match:
            try:
                parsed = schema.model_validate_json(json_match.group(0))
                if trace:
                    trace.end(output={"parsed": str(parsed)[:300]})
                _debug_log(f"Structured output (JSON from content): {parsed}")
                return parsed
            except Exception:
                pass
        # Last resort: if content is short (likely a direct answer),
        # try to construct the model with the text as the first string field
        fields = schema.model_fields
        if len(content_clean) <= 200 and len(fields) == 1:
            field_name = list(fields.keys())[0]
            try:
                parsed = schema(**{field_name: content_clean})
                if trace:
                    trace.end(output={"parsed": str(parsed)[:300]})
                _debug_log(f"Structured output (text as single field): {parsed}")
                return parsed
            except Exception:
                pass
        return None

    def _parse_raw_content(self, content: str) -> tuple[str, list[dict]]:
        """Parse JSON tool call from content.

        Args:
            content: The raw text content from the LLM.

        Returns:
            Tuple of (cleaned_content, tool_calls_list).
        """
        import json
        import re
        import uuid

        tool_calls = []

        # 尋找 JSON 區塊，格式: {"tool_call": {...}}
        json_pattern = re.compile(r'\{"tool_call":\s*\{.*\}\}', re.DOTALL)
        match = json_pattern.search(content)

        cleaned_content = content
        if match:
            json_str = match.group(0)
            try:
                data = json.loads(json_str)
                tc = data["tool_call"]

                tool_calls.append(
                    {
                        "id": str(uuid.uuid4()),
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                    }
                )
                # 移除已解析的 JSON 區塊
                cleaned_content = content.replace(json_str, "").strip()
            except Exception as e:
                _debug_log(f"Failed to parse tool call JSON: {e}")

        return cleaned_content.strip(), tool_calls

    @staticmethod
    def _parse_action_envelope(content: str) -> dict | None:
        """Parse the structured agent-action JSON envelope from model output.

        The agent is instructed to emit exactly one JSON object per turn with the
        fields ``stage`` (``"step"`` | ``"answer"`` | ``"blocked"``), ``tool``,
        ``args``, ``done``, ``answer``, ``rationale``. This replaces the fragile
        ``[STEP_DONE]`` prose token with a deterministic, field-based control signal.

        Accepts the legacy ``{"tool_call": {...}}`` shape (treated as a ``step`` with
        ``done: false``) for backward compatibility, and is tolerant of JSON wrapped
        in code fences or surrounded by prose.

        Args:
            content: Raw model text output.

        Returns:
            dict | None: Normalized envelope ``{stage, step_index, tool, args, done,
            answer, rationale}`` or ``None`` if no valid envelope is found.
        """
        if not content:
            return None

        for blob in _json_candidates(content):
            blob = blob.strip()
            if not blob.startswith("{"):
                continue
            try:
                data = json.loads(blob)
            except Exception:  # nosec B112
                continue
            if not isinstance(data, dict):
                continue
            envelope = _normalize_action_data(data)
            if envelope is not None:
                return envelope

        return None

    async def _generate_anthropic(self, **kwargs) -> tuple[GenerateOutput, dict]:
        """Anthropic-specific generation path.

        Args:
            **kwargs: Keyword arguments including model, messages, max_tokens, tools.

        Returns:
            Tuple of (GenerateOutput, usage dict).
        """
        # Anthropic 將 system prompt 從 messages 中分離出來
        messages = kwargs.pop("messages")
        tools = kwargs.pop("tools", None)
        system = ""
        if messages and messages[0].get("role") == "system":
            system = messages.pop(0)["content"]

        create_kwargs: dict[str, Any] = dict(
            model=kwargs["model"], messages=messages, max_tokens=kwargs["max_tokens"], system=system or None
        )
        if tools:
            create_kwargs["tools"] = tools

        # 呼叫 Anthropic Messages API
        resp = await self._client.messages.create(**create_kwargs)
        text = resp.content[0].text if resp.content else ""
        usage = {
            "input": resp.usage.input_tokens,
            "output": resp.usage.output_tokens,
            "total": resp.usage.output_tokens + resp.usage.input_tokens,
        }
        return GenerateOutput(text=text, usage=usage), usage


def _json_candidates(content: str) -> list[str]:
    """收集模型輸出中可能的 JSON 區塊：程式碼區塊 + 平衡括號抽取 + 原始內容。"""
    candidates = list(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL))
    candidates.extend(_balanced_json_objects(content))
    candidates.append(content.strip())
    return candidates


def _balanced_json_objects(s: str) -> list[str]:
    """抽取字串中所有平衡的 ``{...}`` 區塊（由外而內依序）。"""
    out: list[str] = []
    depth = 0
    start: int | None = None
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    out.append(s[start : i + 1])
    return out


def _normalize_action_data(data: dict) -> dict | None:
    """把解析出的 JSON dict 正規化為 action envelope；格式不符回傳 ``None``。

    支援兩種形狀：
    - 舊版 ``{"tool_call": {...}}`` → 視為 ``stage="step"``、``done=False``。
    - 新版 ``{stage, tool, args, done, answer, ...}`` → 欄位逐一正規化
      （stage 白名單、args 字串轉 dict、answer 轉 str、step_index 轉 int）。
    """
    # 舊版 tool_call 形狀 -> 轉為 step 動作
    if "tool_call" in data and isinstance(data["tool_call"], dict):
        tc = data["tool_call"]
        return {
            "stage": "step",
            "step_index": None,
            "tool": tc.get("name"),
            "args": tc.get("arguments", {}) if isinstance(tc.get("arguments"), dict) else {},
            "done": False,
            "answer": None,
            "rationale": None,
        }

    # 至少需要一個動作訊號，避免誤配不相關 JSON
    if "stage" not in data and "tool" not in data and "answer" not in data:
        return None

    stage = str(data.get("stage", "step")).lower()
    if stage not in ("step", "answer", "blocked"):
        stage = "step"

    tool = data.get("tool")
    raw_args = data.get("args", {})
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except Exception:
            raw_args = {}
    if not isinstance(raw_args, dict):
        raw_args = {}

    done = bool(data.get("done", False))
    answer = data.get("answer")
    if answer is not None:
        answer = str(answer)

    step_index = data.get("step_index")
    if step_index is not None:
        try:
            step_index = int(step_index)
        except Exception:
            step_index = None

    return {
        "stage": stage,
        "step_index": step_index,
        "tool": tool,
        "args": raw_args,
        "done": done,
        "answer": answer,
        "rationale": data.get("rationale"),
    }


class EmbeddingClient:
    """Produces vector embeddings via OpenAI, Ollama, or a local sentence-transformers model."""

    def __init__(self):
        """Initialize the embedding client using settings-defined provider and model."""
        # 讀取設定中的嵌入提供者與模型
        self.provider = settings.embedding_provider
        self.model = settings.embedding_model
        self._client = self._build_client()
        self._tracer = get_tracer()

    def _build_client(self):
        """Return the provider-specific API client instance.

        Returns:
            OpenAI | AsyncAnthropic: Provider client
        """
        # OpenAI / Ollama 嵌入端點
        if self.provider in ("openai", "ollama"):
            base = f"{settings.ollama_base_url}/v1" if self.provider == "ollama" else "https://api.openai.com/v1"
            key = settings.openai_api_key if self.provider == "openai" else "ollama"
            return OpenAI(base_url=base, api_key=key)
        # OpenCode 嵌入端點
        if self.provider in ["opencode"]:
            key = settings.opencode_api_key
            return OpenAI(base_url="https://opencode.ai/inference/go/openai/v1", api_key=key)
        # 本機 sentence-transformers 模型
        if self.provider == "local":
            return None
        raise ValueError(f"Unsupported embedding provider: {self.provider}")

    @retry(attempts=3, delay=2.0)
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text strings into float vectors.

        Args:
            texts: List of text strings to embed.

        Returns:
            list of float vectors, one per input text.
        """
        start = time.time()
        if self.provider == "local":
            # 使用本機模型嵌入
            vectors = await self._embed_local(texts)
        else:
            # OpenAI / Ollama 走 API 嵌入
            resp = await self._client.embeddings.create(model=self.model, input=texts)
            vectors = [d.embedding for d in resp.data]

        # 紀錄 Langfuse embedding generation
        trace = self._tracer.start_trace("embedding", input=texts, metadata={"provider": self.provider})
        if trace:
            gen = trace.start_generation(
                name="text_embedding",
                model=self.model,
                input={"texts": texts},
                metadata={"latency_ms": int((time.time() - start) * 1000)},
            )
            if gen:
                gen.end(output={"dimension": len(vectors[0]) if vectors else 0, "count": len(vectors)})

        return vectors

    @staticmethod
    @cache
    def _get_local_model(model_name: str):
        """Load and cache a sentence-transformers model.

        Args:
            model_name: HuggingFace model name.

        Returns:
            SentenceTransformer: The loaded model.
        """
        from sentence_transformers import SentenceTransformer

        # 載入並快取模型
        return SentenceTransformer(model_name)

    async def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using a cached local sentence-transformers model.

        Args:
            texts: List of text strings to embed.

        Returns:
            list of float vectors.
        """
        model = self._get_local_model(self.model)
        # 本機編碼並轉為 list
        embeddings = model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()
