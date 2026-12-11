"""ToolResponse - Structured tool execution result protocol.

Provides tri-state status (success/partial/error) with structured metadata,
replacing bare string returns for richer LLM context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel


class ToolStatus(Enum):
    """Tool execution status."""

    SUCCESS = "success"
    PARTIAL = "partial"  # truncated, fallback, or partially useful
    ERROR = "error"


@dataclass
class ToolResponse:
    """Structured tool execution result.

    Attributes:
        status: Execution outcome (success/partial/error).
        text: Human-readable output for the LLM.
        data: Optional structured payload for programmatic consumers.
        error_code: Machine-readable error identifier (only when status=ERROR).
        stats: Runtime metrics (time_ms, tokens, etc.).
    """

    status: ToolStatus
    text: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    stats: dict[str, Any] | None = None

    # --- convenience constructors ---

    @classmethod
    def success(cls, text: str, data: dict[str, Any] | None = None, **kw: Any) -> ToolResponse:
        # 建立成功狀態的回應
        return cls(status=ToolStatus.SUCCESS, text=text, data=data or {}, **kw)

    @classmethod
    def partial(cls, text: str, data: dict[str, Any] | None = None, **kw: Any) -> ToolResponse:
        # 建立部分成功狀態的回應
        return cls(status=ToolStatus.PARTIAL, text=text, data=data or {}, **kw)

    @classmethod
    def error(cls, text: str, error_code: str = "UNKNOWN", **kw: Any) -> ToolResponse:
        # 建立錯誤狀態的回應
        return cls(status=ToolStatus.ERROR, text=text, error_code=error_code, **kw)

    # --- serialisation ---

    @property
    def is_error(self) -> bool:
        return self.status == ToolStatus.ERROR

    @property
    def is_success(self) -> bool:
        return self.status == ToolStatus.SUCCESS

    @property
    def is_partial(self) -> bool:
        return self.status == ToolStatus.PARTIAL

    def to_tool_message(self) -> str:
        """Format as a message string for the LLM (tri-state aware)."""
        if self.status == ToolStatus.ERROR:
            # 錯誤狀態加上錯誤前綴
            return f"[Tool Error] {self.text}"
        if self.status == ToolStatus.PARTIAL:
            # 部分結果加上部分前綴
            return f"[Partial Result] {self.text}"
        # 成功狀態直接回傳文字
        return self.text

    def __str__(self) -> str:
        return f"ToolResponse(status={self.status.value}, text={self.text[:120]}...)"


def tool_text(output: Any) -> str:
    """Normalise any tool result to plain text for LLM messages and tracing.

    Tools may return a plain string, a :class:`ToolResponse`, or a pydantic
    model.  Callers that treat the result as text (``split``/``startswith``/
    slicing) must route through this helper — otherwise they raise
    ``AttributeError``/``TypeError`` and kill the agent loop.

    Args:
        output: Raw value returned by a tool.

    Returns:
        The human-readable text of the result.
    """
    if isinstance(output, ToolResponse):
        # 結構化回應轉為訊息文字
        return output.to_tool_message()
    if isinstance(output, str):
        # 純字串直接回傳
        return output
    if isinstance(output, BaseModel):
        # pydantic 模型序列化為 JSON
        return output.model_dump_json()
    # 其他型別轉為字串
    return str(output)
