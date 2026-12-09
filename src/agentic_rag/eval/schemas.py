from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BenchmarkItem(BaseModel):
    """A single QA pair with expected tool sequence and answer hints.

    Attributes:
        question: The user query to feed the agent.
        category: Benchmark category (code_exploration, semantic_search, math, mixed, edge_cases).
        difficulty: Difficulty tier — basic, intermediate, or advanced.
        expected_tools: Ordered list of tools the agent should invoke.
        expected_answer_contains: Keywords / concepts that must appear in a correct answer.
        notes: Optional context about the intent of this item.
    """

    question: str
    category: str = ""
    difficulty: str = "basic"
    expected_tools: list[str] = Field(default_factory=list)
    expected_answer_contains: list[str] = Field(default_factory=list)
    notes: str = ""


class ToolCallRecord(BaseModel):
    """Record of a single tool invocation during agent execution.

    Attributes:
        name: Tool name (e.g. list_files, retrieve).
        arguments: JSON-decoded argument dict.
        output: Raw text returned by the tool.
        error: Whether the tool returned an error message.
    """

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    error: bool = False


class EvalResult(BaseModel):
    """Outcome of running one benchmark query through the agent.

    Attributes:
        question: Original benchmark question.
        category: Benchmark category.
        answer: Final answer produced by the agent.
        finished: Whether the agent reached a terminal state.
        tool_calls: Chronological list of all tool invocations.
        reflect_failures: How many times the reflect node rejected the answer.
        total_iterations: Number of agent loop iterations consumed (initial 30 minus remaining_steps).
        latency_ms: Wall-clock time for the entire query.
        correctness_score: LLM-as-judge score for answer correctness (1-5).
        groundedness_score: LLM-as-judge score for answer specificity (1-5).
        tool_efficiency: F1 score comparing actual vs expected tool sequence.
        expected_tools: Reference tool order from the benchmark item.
        expected_answer_contains: Reference keywords from the benchmark item.
    """

    question: str
    category: str
    answer: str
    finished: bool
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    reflect_failures: int = 0
    total_iterations: int = 0
    latency_ms: float = 0.0
    correctness_score: float = 0.0
    groundedness_score: float = 0.0
    tool_efficiency: float = 0.0
    expected_tools: list[str] = Field(default_factory=list)
    expected_answer_contains: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Aggregated evaluation report across multiple queries.

    Attributes:
        total_queries: Number of benchmark items executed.
        avg_correctness: Mean LLM-judged correctness score.
        avg_groundedness: Mean LLM-judged groundedness score.
        avg_tool_efficiency: Mean tool-sequence F1 score.
        avg_latency_ms: Mean query wall-clock time in milliseconds.
        avg_iterations: Mean agent loop iterations per query.
        avg_reflect_failures: Mean reflect rejections per query.
        results: Full list of per-query EvalResult objects.
    """

    total_queries: int = 0
    avg_correctness: float = 0.0
    avg_groundedness: float = 0.0
    avg_tool_efficiency: float = 0.0
    avg_latency_ms: float = 0.0
    avg_iterations: float = 0.0
    avg_reflect_failures: float = 0.0
    results: list[EvalResult] = Field(default_factory=list)
