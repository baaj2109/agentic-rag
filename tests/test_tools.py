from __future__ import annotations

import pytest

from agentic_rag.agent.tools import ToolRegistry


@pytest.mark.asyncio
async def test_calculator_add():
    result = await ToolRegistry.calculator("2 + 3")
    assert result == "5"


@pytest.mark.asyncio
async def test_calculator_sqrt():
    result = await ToolRegistry.calculator("sqrt(16)")
    assert result == "4.0"


@pytest.mark.asyncio
async def test_calculator_power():
    result = await ToolRegistry.calculator("2 ** 10")
    assert result == "1024"


@pytest.mark.asyncio
async def test_calculator_complex():
    result = await ToolRegistry.calculator("(3 + 5) * 2")
    assert result == "16"


@pytest.mark.asyncio
async def test_calculator_trig():
    result = await ToolRegistry.calculator("sin(0)")
    assert result == "0.0"


@pytest.mark.asyncio
async def test_calculator_constants():
    result = await ToolRegistry.calculator("pi * 2")
    assert float(result) == pytest.approx(6.283, rel=1e-3)


@pytest.mark.asyncio
async def test_calculator_uses_power_notation():
    result = await ToolRegistry.calculator("2^3")
    assert result == "8"


@pytest.mark.asyncio
async def test_tool_registry_definitions():
    registry = ToolRegistry()
    defs = registry.get_definitions()
    assert len(defs) == 11
    names = [d["function"]["name"] for d in defs]
    assert "retrieve" in names
    assert "file_search" in names
    assert "calculator" in names
    assert "web_search" in names
    assert "list_files" in names
    assert "read_file" in names
    assert "tree" in names
    assert "submit_answer" in names


@pytest.mark.asyncio
async def test_tool_execute_unknown():
    registry = ToolRegistry()
    result = await registry.execute("nonexistent", {})
    assert "unknown tool" in result


@pytest.mark.asyncio
async def test_tool_execute_calculator():
    registry = ToolRegistry()
    result = await registry.execute("calculator", {"expression": "1 + 1"})
    assert result == "2"
