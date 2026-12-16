"""Helper for normalising tool results into plain text."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


def tool_text(output: Any) -> str:
    """Normalise any tool result to plain text for LLM messages and tracing."""
    if isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    return str(output)
