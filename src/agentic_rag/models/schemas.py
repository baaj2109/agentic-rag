from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw document loaded from a source file, web page, or directory."""
    id: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = ""


class Chunk(BaseModel):
    """A text chunk produced by splitting a Document, with optional embedding."""
    id: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    document_id: str = ""


class Query(BaseModel):
    """A vector store search request."""
    text: str
    top_k: int = 5
    filters: dict[str, Any] | None = None


class AgentState(BaseModel):
    """The full state of the LangGraph agent at any point in the ReAct loop."""

    question: str
    rewritten_question: str = ""
    task_question: str | None = None
    messages: list[dict] = Field(default_factory=list)
    retrieved_chunks: list[Chunk] = Field(default_factory=list)
    answer: str = ""
    finished: bool = False
    remaining_steps: int = 30
    allow_web_search: bool = True
    file_search_path: str | None = None
    input_queue: list[str] = Field(default_factory=list)
    plan: list[str] = Field(default_factory=list)
    plan_index: int = 0
    step_results: list[str] = Field(default_factory=list)
    current_step_worked: bool = False
    reflect_failures: int = 0
    awaiting_verification: bool = False
    last_action: dict | None = None
    path_confirmed_for: str | None = None
    blocked_base_path: str | None = None
    candidate_files: list[str] = Field(default_factory=list)
    auto_decompose_count: int = 0
    last_plan_hash: str = ""
    last_system_content_hash: str = ""
