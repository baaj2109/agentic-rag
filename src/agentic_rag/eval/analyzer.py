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
    if not result.expected_tools:  # 未指定預期工具時視為滿分
        return 1.0

    actual_names = [tc.name for tc in result.tool_calls]  # 實際呼叫的工具名稱清單
    expected = result.expected_tools  # 預期的工具名稱清單

    if not actual_names:  # 未呼叫任何工具則得 0 分
        return 0.0

    unique_expected = set(expected)  # 預期工具集合
    unique_actual = set(actual_names)  # 實際工具集合
    matches = len(unique_expected & unique_actual)  # 兩者交集數量
    precision = matches / len(unique_actual) if unique_actual else 0  # 精確率
    recall = matches / len(unique_expected) if unique_expected else 0  # 召回率
    if precision + recall == 0:  # 避免除以零
        return 0.0
    return 2 * (precision * recall) / (precision + recall)  # F1 分數


def compute_scores(results: list[EvalResult]) -> dict:
    """Aggregate all per-query metrics into a summary statistics dict.

    Args:
        results: All EvalResult objects from a benchmark run.

    Returns:
        Dict with keys: total_queries, avg_correctness, avg_groundedness,
        avg_tool_efficiency, avg_latency_ms, avg_iterations,
        avg_reflect_failures, success_rate, error_rate.
    """
    n = len(results)  # 結果總數
    if n == 0:  # 無結果時回傳空字典
        return {}

    # 先為每個 result 計算工具效率分數
    for r in results:
        r.tool_efficiency = analyze_tool_efficiency(r)  # 計算並寫入 F1

    # 彙總各項指標的平均值
    return {
        "total_queries": n,  # 總題數
        "avg_correctness": sum(r.correctness_score for r in results) / n,  # 平均正確性
        "avg_groundedness": sum(r.groundedness_score for r in results) / n,  # 平均具體性
        "avg_tool_efficiency": sum(r.tool_efficiency for r in results) / n,  # 平均工具效率
        "avg_latency_ms": sum(r.latency_ms for r in results) / n,  # 平均耗時
        "avg_iterations": sum(r.total_iterations for r in results) / n,  # 平均迭代
        "avg_reflect_failures": sum(r.reflect_failures for r in results) / n,  # 平均 reflect 拒絕
        # 成功率：agent 正常結束的比例
        "success_rate": sum(1 for r in results if r.finished) / n,
        # 錯誤率：至少一個工具回傳 Error 的比例
        "error_rate": sum(1 for r in results if any(tc.error for tc in r.tool_calls)) / n,
    }
