from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from agentic_rag.agent.tools import ToolRegistry
from agentic_rag.agent.tools.markitdown import markitdown
from agentic_rag.agent.tools.read_file import read_file
from agentic_rag.config import settings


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
    assert len(defs) == 13
    names = [d["function"]["name"] for d in defs]
    assert "retrieve" in names
    assert "file_search" in names
    assert "calculator" in names
    assert "web_search" in names
    assert "list_files" in names
    assert "read_file" in names
    assert "tree" in names
    assert "submit_answer" in names
    assert "markitdown" in names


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


# ── markitdown tool tests ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_markitdown_converts_text_file():
    """markitdown converts a plain text file to markdown without error."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write("Hello, world!")
        tmp = f.name
    try:
        result = await markitdown(tmp, base_path=os.path.dirname(tmp))
        assert "Converted to Markdown:" in result
        # Extract the output path from the first line
        out_line = result.split("\n\n")[0]
        out_path = out_line.replace("Converted to Markdown: ", "")
        assert out_path.endswith(".md")
        assert Path(out_path).exists()
        content = Path(out_path).read_text(encoding="utf-8")
        assert "Hello" in content
    finally:
        os.unlink(tmp)


@pytest.mark.asyncio
async def test_markitdown_security_blocked():
    """markitdown rejects files outside the base path."""
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        f.write(b"hello")
        tmp = f.name
    try:
        # Use a restrictive base_path that doesn't include tmp
        result = await markitdown(tmp, base_path="/nonexistent")
        assert "outside the current base search path" in result
        assert "Error:" in result
    finally:
        os.unlink(tmp)


@pytest.mark.asyncio
async def test_markitdown_not_found():
    """markitdown returns error for non-existent files within the base path."""
    import tempfile
    tmpdir = tempfile.mkdtemp()
    try:
        result = await markitdown("nonexistent_file.pdf", base_path=tmpdir)
        assert "Error:" in result
        assert "does not exist" in result
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


# ── read_file fallback tests ──────────────────────────────────────


@pytest.mark.asyncio
async def test_read_file_normal_utf8():
    """read_file reads a normal UTF-8 file successfully."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write("line one\nline two\nline three")
        tmp = f.name
    try:
        result = await read_file(tmp, base_path=os.path.dirname(tmp))
        assert "line one" in result
        assert "line three" in result
        assert "Error" not in result
    finally:
        os.unlink(tmp)


@pytest.mark.asyncio
async def test_read_file_fallback_on_utf8_error():
    """read_file falls back to markitdown for supported binary formats."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(b"\xff\xfe\x00\x01\x02\x03")
        tmp = f.name
    try:
        result = await read_file(tmp, base_path=os.path.dirname(tmp))
        # Should not return "Error reading file" — UnicodeDecodeError triggers fallback
        assert not result.startswith("Error reading file")
        # MarkItDown may fail to parse garbage bytes, but should try the fallback
        assert "Error converting" in result or "Error" not in result
    finally:
        os.unlink(tmp)


@pytest.mark.asyncio
async def test_read_file_unsupported_binary():
    """read_file rejects binary files with unsupported extensions."""
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(b"\xff\xfe\x00\x01\x02\x03")
        tmp = f.name
    try:
        result = await read_file(tmp, base_path=os.path.dirname(tmp))
        assert "not a supported document format" in result
        assert "Unsupported file extension" in result
    finally:
        os.unlink(tmp)
