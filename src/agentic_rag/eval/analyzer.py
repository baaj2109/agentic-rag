from __future__ import annotations

from agentic_rag.eval.schemas import EvalResult


def analyze_tool_efficiency(result: EvalResult) -> float:
    """Compute F1 score between actual and expected tool sets (unordered).

    Only checks which tool types were used, ignoring invocation order
    and call count. An exact set match yields 1.0.

    Args:
        result: A single query result with tool_calls and expected_tools.

    Returns:
        F1 score in [0.0, 1.0], or 1.0 when no expected_tools is defined.
    """
    if not result.expected_tools:
        return 1.0

    actual_names = [tc.name for tc in result.tool_calls]
    expected = result.expected_tools

    if not actual_names:
        return 0.0

    unique_expected = set(expected)
    unique_actual = set(actual_names)
    matches = len(unique_expected & unique_actual)
    precision = matches / len(unique_actual) if unique_actual else 0
    recall = matches / len(unique_expected) if unique_expected else 0
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_scores(results: list[EvalResult]) -> dict:
    """Aggregate all per-query metrics into a summary statistics dict.

    Args:
        results: All EvalResult objects from a benchmark run.

    Returns:
        Dict with keys: total_queries, avg_correctness, avg_groundedness,
        avg_tool_efficiency, avg_latency_ms, avg_iterations,
        avg_reflect_failures, success_rate, error_rate.
    """
    n = len(results)
    if n == 0:
        return {}

    # 先為每個 result 計算工具效率分數
    for r in results:
        r.tool_efficiency = analyze_tool_efficiency(r)

    # 彙總各項指標的平均值
    return {
        "total_queries": n,
        "avg_correctness": sum(r.correctness_score for r in results) / n,
        "avg_groundedness": sum(r.groundedness_score for r in results) / n,
        "avg_tool_efficiency": sum(r.tool_efficiency for r in results) / n,
        "avg_latency_ms": sum(r.latency_ms for r in results) / n,
        "avg_iterations": sum(r.total_iterations for r in results) / n,
        "avg_reflect_failures": sum(r.reflect_failures for r in results) / n,
        # 成功率：agent 正常結束的比例
        "success_rate": sum(1 for r in results if r.finished) / n,
        # 錯誤率：至少一個工具回傳 Error 的比例
        "error_rate": sum(1 for r in results if any(tc.error for tc in r.tool_calls)) / n,
    }
