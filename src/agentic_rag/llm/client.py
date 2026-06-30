from __future__ import annotations

import time
from functools import cache
from typing import Any

from openai import AsyncOpenAI as OpenAI

from agentic_rag.config import settings
from agentic_rag.tracing import get_tracer
from agentic_rag.utils import retry


def _debug_log(msg: str):
    """Log a debug message to the console if debug mode is enabled.

    Args:
        msg: The message to log.
    """
    if not settings.debug:
        return
    print(f"[DEBUG] {msg}")

class LLMClient:
    """Unified LLM client that abstracts OpenAI, Anthropic, and Ollama providers.

    Handles message formatting, tool calling, and provider-specific quirks.
    """

    def __init__(self):
        """Initialize the LLM client using settings-defined provider and model."""
        self.provider = settings.llm_provider
        if self.provider == "ollama":
            self.model = settings.ollama_model
        elif self.provider == "gemini":
            self.model = settings.gemini_model
        else:
            self.model = settings.llm_model
        self._client = self._build_client()
        self._tracer = get_tracer()

    def _build_client(self):
        """Return the provider-specific API client instance.

        Returns:
            OpenAI | AsyncAnthropic: Provider client
        """
        _debug_log(f"Using LLM provider: {self.provider}")
        if self.provider == "openai":
            key = settings.openai_api_key
            _debug_log(f"OpenAI API key: ...{key[-4:]}" if key else "OpenAI API key: (not set)")
            return OpenAI(api_key=key)
        if self.provider == "anthropic":
            from anthropic import AsyncAnthropic
            key = settings.anthropic_api_key
            _debug_log(f"Anthropic API key: ...{key[-4:]}" if key else "Anthropic API key: (not set)")
            return AsyncAnthropic(api_key=key)
        if self.provider == "ollama":
            # Ollama 提供相容 OpenAI 的 API 端點
            _debug_log("Ollama API key: ollama")
            return OpenAI(base_url=f"{settings.ollama_base_url}/v1", api_key="ollama")
        if self.provider == "openrouter":
            key = settings.openrouter_api_key
            _debug_log(f"OpenRouter API key: ...{key[-4:]}" if key else "OpenRouter API key: (not set)")
            return OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")
        if self.provider == "gemini":
            key = settings.gemini_api_key
            _debug_log(f"Gemini API key: ...{key[-4:]}" if key else "Gemini API key: (not set)")
            return OpenAI(api_key=key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
        if self.provider == "nvidia":
            key = settings.nvidia_api_key
            _debug_log(f"NVidia API key: ...{key[-4:]}" if key else "NVidia API key: (not set)")
            return OpenAI(api_key=key, base_url="https://integrate.api.nvidia.com/v1")

        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    async def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> dict:
        """Send a chat completion request and return the assistant response.

        Args:
            messages: Chat messages in OpenAI format.
            tools: Tool definitions for function calling.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the response.

        Returns:
            dict with ``role``, ``content``, and optionally ``tool_calls``.
        """
        # 在 API 呼叫前建立 trace + generation observation
        trace = self._tracer.start_trace(
            "llm_call", input=messages, metadata={"provider": self.provider},
        )
        gen = trace.start_generation(
            name="chat_completion",
            model=self.model,
            input={"messages": messages, "tools": tools},
            metadata={"provider": self.provider},
        ) if trace else None

        try:
            result, usage = await self._generate_with_retry(
                model=self.model,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens
            )
        except Exception as e:
            _debug_log(f"LLM API failed after retries: {e}")
            result = {"role": "assistant", "content": f"[LLM API error after retries: {e}]"}
            usage = None

        if usage:
            result["usage"] = usage

        if gen:
            gen.end(output=result, usage=usage)
        if trace:
            trace.end()

        return result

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

                tool_calls.append({
                    "id": str(uuid.uuid4()),
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"])
                    }
                })
                cleaned_content = content.replace(json_str, "").strip()
            except Exception as e:
                _debug_log(f"Failed to parse tool call JSON: {e}")

        return cleaned_content.strip(), tool_calls

    @retry(attempts=3, delay=2.0)
    async def _generate_with_retry(self, **kwargs) -> tuple[dict, dict | None]:
        """Internal generation method with retry decorator."""
        usage = None
        if self.provider == "anthropic":
            result,usage = await self._generate_anthropic(**kwargs)
        else:

            resp = await self._client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message

            result = {"role": "assistant", "content": msg.content or ""}
            if resp.usage:
                usage = {
                    "input": resp.usage.prompt_tokens,
                    "output": resp.usage.completion_tokens,
                    "total": resp.usage.total_tokens
                }
            _debug_log(f"LLM usage: {usage}")
            # 嘗試解析 tool_calls
            tool_calls = []
            if msg.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]

            # 如果沒有原生 tool_calls，嘗試從內容解析
            if not tool_calls:
                content, parsed_tool_calls = self._parse_raw_content(result["content"])
                result["content"] = content
                tool_calls = parsed_tool_calls

            if tool_calls:
                result["tool_calls"] = tool_calls
        return result, usage

    async def _generate_anthropic(self, **kwargs) -> dict:
        """Anthropic-specific generation path.

        Anthropic uses a separate system prompt and has no native function
        calling support in this implementation.

        Args:
            **kwargs: Keyword arguments including model, messages, max_tokens, tools.

        Returns:
            dict with ``role`` and ``content``.
        """
        # Anthropic 將 system prompt 從 messages 中分離出來
        messages = kwargs.pop("messages")
        tools = kwargs.pop("tools", None)
        system = ""
        if messages and messages[0].get("role") == "system":
            system = messages.pop(0)["content"]

        create_kwargs: dict[str, Any] = dict(
            model=kwargs["model"],
            messages=messages,
            max_tokens=kwargs["max_tokens"],
            system=system or None,
        )
        if tools:
            create_kwargs["tools"] = tools

        resp = await self._client.messages.create(**create_kwargs)
        content = resp.content[0].text if resp.content else ""
        usage = {
            "input": resp.usage.input_tokens,
            "output": resp.usage.output_tokens,
            "total": resp.usage.output_tokens + resp.usage.input_tokens
        }
        return {"role": "assistant", "content": content}, usage


class EmbeddingClient:
    """Produces vector embeddings via OpenAI, Ollama, or a local sentence-transformers model."""

    def __init__(self):
        """Initialize the embedding client using settings-defined provider and model."""
        self.provider = settings.embedding_provider
        self.model = settings.embedding_model
        self._client = self._build_client()
        self._tracer = get_tracer()

    def _build_client(self):
        """Return the provider-specific API client instance.

        Returns:
            OpenAI | AsyncAnthropic: Provider client
        """
        if self.provider in ("openai", "ollama"):
            base = (
                f"{settings.ollama_base_url}/v1"
                if self.provider == "ollama"
                else "https://api.openai.com/v1"
            )
            key = settings.openai_api_key if self.provider == "openai" else "ollama"
            return OpenAI(base_url=base, api_key=key)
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
            vectors = await self._embed_local(texts)
        else:
            # OpenAI / Ollama 走 API 嵌入
            resp = await self._client.embeddings.create(model=self.model, input=texts)
            vectors = [d.embedding for d in resp.data]

        # 紀錄 Langfuse embedding generation
        trace = self._tracer.start_trace(
            "embedding", input=texts, metadata={"provider": self.provider},
        )
        if trace:
            trace.generation(
                name="text_embedding",
                model=self.model,
                input={"texts": texts},
                output={"dimension": len(vectors[0]) if vectors else 0, "count": len(vectors)},
                metadata={"latency_ms": int((time.time() - start) * 1000)},
            )
            trace.end()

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

        return SentenceTransformer(model_name)

    async def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using a cached local sentence-transformers model.

        Args:
            texts: List of text strings to embed.

        Returns:
            list of float vectors.
        """
        model = self._get_local_model(self.model)
        embeddings = model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()
