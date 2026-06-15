from __future__ import annotations

import asyncio
import time
from functools import cache
from typing import Any

from openai import AsyncOpenAI as OpenAI

from agentic_rag.config import settings
from agentic_rag.tracing import get_tracer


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
        self.model = settings.ollama_model if self.provider == "ollama" else settings.llm_model
        self._client = self._build_client()
        self._tracer = get_tracer()

    def _build_client(self):
        """Return the provider-specific API client instance.

        Returns:
            OpenAI | AsyncAnthropic: Provider client
        """
        _debug_log(f"Using LLM provider: {self.provider}")
        if self.provider == "openai":
            _debug_log(f"OpenAI API key: {settings.openai_api_key}")
            return OpenAI(api_key=settings.openai_api_key)
        if self.provider == "anthropic":
            from anthropic import AsyncAnthropic
            _debug_log(f"Anthropic API key: {settings.anthropic_api_key}")
            return AsyncAnthropic(api_key=settings.anthropic_api_key)
        if self.provider == "ollama":
            # Ollama 提供相容 OpenAI 的 API 端點
            _debug_log(f"Ollama API key: ollama")
            return OpenAI(base_url=f"{settings.ollama_base_url}/v1", api_key="ollama")
        if self.provider == "openrouter":
            key = settings.openrouter_api_key
            _debug_log(f"OpenRouter API key: ...{key[-4:]}" if key else "OpenRouter API key: (not set)")
            return OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")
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
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if tools:
            kwargs["tools"] = tools

        start = time.time()
        usage = None
        # Anthropic 有獨立處理路徑（system prompt 分開傳）
        if self.provider == "anthropic":
            result = await self._generate_anthropic(**kwargs)
        else:
            # OpenAI / Ollama 走同一套 API，最多重試 2 次
            last_error = None
            for attempt in range(3):
                try:
                    resp = await self._client.chat.completions.create(**kwargs)
                    msg = resp.choices[0].message

                    result = {"role": "assistant", "content": msg.content or ""}
                    usage = None
                    if resp.usage:
                        usage = {
                            "input": resp.usage.prompt_tokens,
                            "output": resp.usage.completion_tokens,
                        }
                    if msg.tool_calls:
                        result["tool_calls"] = [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                            }
                            for tc in msg.tool_calls
                        ]
                    break
                except Exception as e:
                    last_error = e
                    # 指數退避重試邏輯，應對網路波動或 API 限制
                    if attempt < 2:
                        wait = 2 ** attempt
                        _debug_log(f"LLM API error (attempt {attempt + 1}/3): {e}, retrying in {wait}s")
                        await asyncio.sleep(wait)
                    else:
                        _debug_log(f"LLM API failed after 3 attempts: {e}")
                        result = {"role": "assistant", "content": f"[LLM API error after 3 attempts: {e}]"}

        if usage:
            result["usage"] = usage

        # 紀錄 Langfuse LLM generation
        trace = self._tracer.start_trace(
            "llm_call", input=messages, metadata={"provider": self.provider},
        )
        if trace:
            trace.generation(
                name="chat_completion",
                model=self.model,
                input={"messages": messages, "tools": tools},
                output=result,
                usage=usage,
                metadata={"latency_ms": int((time.time() - start) * 1000)},
            )
            trace.end()

        return result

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
        return {"role": "assistant", "content": content}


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
