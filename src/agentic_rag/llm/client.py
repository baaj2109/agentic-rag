from __future__ import annotations

from functools import cache
from typing import Any

from openai import AsyncOpenAI as OpenAI

from agentic_rag.config import settings


class LLMClient:
    def __init__(self):
        self.provider = settings.llm_provider
        self.model = settings.ollama_model if self.provider == "ollama" else settings.llm_model
        self._client = self._build_client()

    def _build_client(self):
        if self.provider == "openai":
            return OpenAI(api_key=settings.openai_api_key)
        if self.provider == "anthropic":
            from anthropic import AsyncAnthropic
            return AsyncAnthropic(api_key=settings.anthropic_api_key)
        if self.provider == "ollama":
            return OpenAI(base_url=f"{settings.ollama_base_url}/v1", api_key="ollama")
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    async def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> dict:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if tools:
            kwargs["tools"] = tools

        if self.provider == "anthropic":
            return await self._generate_anthropic(**kwargs)

        resp = await self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message

        result = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        return result

    async def _generate_anthropic(self, **kwargs) -> dict:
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
    def __init__(self):
        self.provider = settings.embedding_provider
        self.model = settings.embedding_model
        self._client = self._build_client()

    def _build_client(self):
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
        if self.provider == "local":
            return await self._embed_local(texts)
        resp = await self._client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]

    @staticmethod
    @cache
    def _get_local_model(model_name: str):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)

    async def _embed_local(self, texts: list[str]) -> list[list[float]]:
        model = self._get_local_model(self.model)
        embeddings = model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()
