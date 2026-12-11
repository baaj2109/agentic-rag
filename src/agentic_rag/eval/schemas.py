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

    question: str  # 使用者查詢問題
    category: str = ""  # 基準測試分類
    difficulty: str = "basic"  # 難度等級：basic/intermediate/advanced
    expected_tools: list[str] = Field(default_factory=list)  # 預期呼叫的工具順序
    expected_answer_contains: list[str] = Field(default_factory=list)  # 答案應包含的關鍵字
    notes: str = ""  # 題目意圖說明


class ToolCallRecord(BaseModel):
    """Record of a single tool invocation during agent execution.

    Attributes:
        name: Tool name (e.g. list_files, retrieve).
        arguments: JSON-decoded argument dict.
        output: Raw text returned by the tool.
        error: Whether the tool returned an error message.
    """

    name: str  # 工具名稱
    arguments: dict[str, Any] = Field(default_factory=dict)  # 工具參數（JSON 解碼後）
    output: str = ""  # 工具回傳的原始文字
    error: bool = False  # 是否回傳錯誤訊息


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

    question: str  # 原始基準問題
    category: str  # 基準分類
    answer: str  # agent 最終答案
    finished: bool  # agent 是否正常結束
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)  # 全部工具呼叫紀錄
    reflect_failures: int = 0  # reflect 節點拒絕答案的次數
    total_iterations: int = 0  # agent 迴圈迭代次數
    latency_ms: float = 0.0  # 整體查詢耗時（毫秒）
    correctness_score: float = 0.0  # 答案正確性分數（1-5）
    groundedness_score: float = 0.0  # 答案具體性分數（1-5）
    tool_efficiency: float = 0.0  # 工具序列 F1 分數
    expected_tools: list[str] = Field(default_factory=list)  # 參考工具順序
    expected_answer_contains: list[str] = Field(default_factory=list)  # 參考關鍵字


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

    total_queries: int = 0  # 執行的基準題數
    avg_correctness: float = 0.0  # 平均正確性分數
    avg_groundedness: float = 0.0  # 平均具體性分數
    avg_tool_efficiency: float = 0.0  # 平均工具序列 F1
    avg_latency_ms: float = 0.0  # 平均查詢耗時（毫秒）
    avg_iterations: float = 0.0  # 平均迭代次數
    avg_reflect_failures: float = 0.0  # 平均 reflect 拒絕次數
    results: list[EvalResult] = Field(default_factory=list)  # 每題結果清單
