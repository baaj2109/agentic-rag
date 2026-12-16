"""Unit tests for ``LLMClient.generate_structured`` and its extracted helpers.

Covers the three ways a structured result can come back: provider-native
parse (skipped here — no network), forced tool calling, and the plain-text
fallbacks used when a provider ignores ``tool_choice``.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from agentic_rag.llm.client import GenerateOutput, LLMClient, ToolCall


class _Answer(BaseModel):
    answer: str
    confidence: float = 0.0


class _SingleField(BaseModel):
    answer: str


class _NullTracer:
    def start_trace(self, *args, **kwargs):
        return None


def _bare_client() -> LLMClient:
    """LLMClient without running __init__ (no API client / network needed)."""
    client = LLMClient.__new__(LLMClient)
    client.provider = "ollama"  # skip the OpenAI responses.parse path
    client.model = "fake"
    client._tracer = _NullTracer()
    return client


# === _parse_structured_from_content ===


def test_parse_content_json_object():
    client = _bare_client()
    parsed = client._parse_structured_from_content(
        _Answer, 'prefix {"answer": "Paris", "confidence": 0.9} suffix', None
    )
    assert parsed.answer == "Paris"
    assert parsed.confidence == pytest.approx(0.9)


def test_parse_content_strips_think_tags():
    client = _bare_client()
    content = '<think>let me think about this</think>{"answer": "Rome"}'
    parsed = client._parse_structured_from_content(_Answer, content, None)
    assert parsed is not None
    assert parsed.answer == "Rome"


def test_parse_content_single_field_short_text():
    client = _bare_client()
    parsed = client._parse_structured_from_content(_SingleField, "just the answer", None)
    assert parsed is not None
    assert parsed.answer == "just the answer"


def test_parse_content_multi_field_plain_text_fails():
    client = _bare_client()
    assert client._parse_structured_from_content(_Answer, "plain prose with no json", None) is None


def test_parse_content_long_text_not_used_as_single_field():
    client = _bare_client()
    long_text = "word " * 60  # >200 chars
    assert client._parse_structured_from_content(_SingleField, long_text.strip(), None) is None


# === generate_structured via tool calling ===


@pytest.mark.asyncio
async def test_generate_structured_from_tool_call():
    client = _bare_client()

    async def fake_generate(messages, **kwargs):
        assert kwargs["tool_choice"]["function"]["name"] == "submit_result"
        assert kwargs["max_tokens"] >= 1024  # bumped so reasoning models can reach the call
        return GenerateOutput(
            tool_calls=[ToolCall(id="t1", name="submit_result", arguments='{"answer": "42", "confidence": 0.7}')]
        )

    client.generate = fake_generate  # type: ignore[method-assign]
    result = await client.generate_structured([{"role": "user", "content": "hi"}], _Answer)
    assert result is not None
    assert result.answer == "42"


@pytest.mark.asyncio
async def test_generate_structured_tool_call_dict_arguments():
    client = _bare_client()

    async def fake_generate(messages, **kwargs):
        return GenerateOutput(tool_calls=[ToolCall(id="t1", name="submit_result", arguments={"answer": "dict args"})])

    client.generate = fake_generate  # type: ignore[method-assign]
    result = await client.generate_structured([{"role": "user", "content": "hi"}], _Answer)
    assert result is not None
    assert result.answer == "dict args"


@pytest.mark.asyncio
async def test_generate_structured_falls_back_to_content_json():
    client = _bare_client()

    async def fake_generate(messages, **kwargs):
        return GenerateOutput(text='The result is {"answer": "from text", "confidence": 0.5}')

    client.generate = fake_generate  # type: ignore[method-assign]
    result = await client.generate_structured([{"role": "user", "content": "hi"}], _Answer)
    assert result is not None
    assert result.answer == "from text"


@pytest.mark.asyncio
async def test_generate_structured_returns_none_when_nothing_parseable():
    client = _bare_client()

    async def fake_generate(messages, **kwargs):
        return GenerateOutput(text="I cannot help with that.")

    client.generate = fake_generate  # type: ignore[method-assign]
    result = await client.generate_structured([{"role": "user", "content": "hi"}], _Answer)
    assert result is None


@pytest.mark.asyncio
async def test_generate_structured_swallows_generate_errors():
    client = _bare_client()

    async def fake_generate(messages, **kwargs):
        raise RuntimeError("endpoint down")

    client.generate = fake_generate  # type: ignore[method-assign]
    result = await client.generate_structured([{"role": "user", "content": "hi"}], _Answer)
    assert result is None
