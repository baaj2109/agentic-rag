from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class Document(BaseModel):
    id: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = ""


class Chunk(BaseModel):
    id: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    document_id: str = ""


class Query(BaseModel):
    text: str
    top_k: int = 5
    filters: dict[str, Any] | None = None


class AgentState(BaseModel):
    question: str
    messages: list[dict] = Field(default_factory=list)
    retrieved_chunks: list[Chunk] = Field(default_factory=list)
    answer: str = ""
    finished: bool = False
    max_steps: int = 10
    allow_web_search: bool = True
