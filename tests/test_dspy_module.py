from __future__ import annotations

import pytest

from agentic_rag.dspy_module import (
    DSPyAgentCaller,
    DSPyReflector,
    DSPyCompilationPipeline,
    build_lm,
    build_reflect_lm,
)


class TestBuildLM:
    def test_build_lm_returns_dspy_lm(self):
        lm = build_lm()
        assert lm is not None
        assert hasattr(lm, "model")

    def test_build_reflect_lm(self):
        lm = build_reflect_lm()
        assert lm is not None


@pytest.mark.asyncio
class TestDSPyReflector:
    async def test_sufficient_answer(self):
        r = DSPyReflector()
        r.lm = lambda prompt, **kwargs: ["SUFFICIENT"]
        ok, fb = await r.call("What is 2+2?", "4", "")
        assert ok is True

    async def test_insufficient_empty_answer(self):
        r = DSPyReflector()
        r.lm = lambda prompt, **kwargs: ["INSUFFICIENT - The answer is empty"]
        ok, fb = await r.call("What is 2+2?", "", "")
        assert ok is False
        assert len(fb) > 0


@pytest.mark.asyncio
class TestDSPyAgentCaller:
    async def test_returns_dict_with_role(self):
        c = DSPyAgentCaller()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit final answer",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are a research agent."},
            {"role": "user", "content": "Say hello"},
        ]
        result = await c.call(messages, tools)
        assert result["role"] == "assistant"
        assert "content" in result


class TestDSPyCompilationPipeline:
    def test_init(self):
        p = DSPyCompilationPipeline()
        assert p is not None

    def test_collect_training_data_no_file(self):
        p = DSPyCompilationPipeline()
        with pytest.raises(FileNotFoundError):
            p.collect_training_data("nonexistent.jsonl", "out.jsonl")
