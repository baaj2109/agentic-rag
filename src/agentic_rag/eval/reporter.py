from __future__ import annotations

import json
from pathlib import Path

from agentic_rag.eval.analyzer import compute_scores
from agentic_rag.eval.schemas import EvalReport, EvalResult


def build_table(results: list[EvalResult]) -> list[list[str]]:
    """Convert results into a list of table rows for terminal display.

    Each row contains: question prefix, correctness, groundedness,
    tool efficiency, latency, iterations, reflect failures, success flag,
    and a comma-separated list of errored tool names.
    """
    rows = []  # 儲存每題的表格列
    for r in results:  # 逐題轉換為表格列
        # 收集本題中有錯誤的工具名稱
        failed = [tc.name for tc in r.tool_calls if tc.error]  # 篩選出回傳錯誤的工具
        rows.append(
            [
                r.question[:50],  # 問題前 50 字元
                f"{r.correctness_score:.1f}",  # 正確性分數
                f"{r.groundedness_score:.1f}",  # 具體性分數
                f"{r.tool_efficiency:.2f}",  # 工具效率 F1
                f"{r.latency_ms / 1000:.1f}s",  # 耗時（秒）
                str(r.total_iterations),  # 迭代次數
                str(r.reflect_failures),  # reflect 拒絕次數
                "✓" if r.finished else "✗",  # 是否成功結束
                ",".join(failed) if failed else "-",  # 錯誤工具清單
            ]
        )
    return rows


def print_report(results: list[EvalResult]):
    """Render a summary panel and per-query table via Rich.

    Args:
        results: All EvalResult objects from a benchmark run.
    """
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()  # 建立 Rich 主控臺
    stats = compute_scores(results)  # 計算整體統計數據

    # 摘要面板：顯示所有查詢的整體統計
    summary = Table.grid(padding=(0, 2))  # 建立摘要表格
    summary.add_column(style="bold")  # 標籤欄
    summary.add_column()  # 數值欄
    summary.add_row("Queries", str(stats["total_queries"]))  # 總題數
    summary.add_row("Avg Correctness", f"{stats['avg_correctness']:.2f} / 5.0")  # 平均正確性
    summary.add_row("Avg Groundedness", f"{stats['avg_groundedness']:.2f} / 5.0")  # 平均具體性
    summary.add_row("Avg Tool Efficiency", f"{stats['avg_tool_efficiency']:.2f} (F1)")  # 平均工具效率
    summary.add_row("Avg Latency", f"{stats['avg_latency_ms'] / 1000:.1f}s")  # 平均耗時
    summary.add_row("Avg Iterations", f"{stats['avg_iterations']:.1f}")  # 平均迭代
    summary.add_row("Avg Reflect Failures", f"{stats['avg_reflect_failures']:.1f}")  # 平均 reflect 拒絕
    summary.add_row("Success Rate", f"{stats['success_rate'] * 100:.0f}%")  # 成功率
    summary.add_row("Error Rate", f"{stats['error_rate'] * 100:.0f}%")  # 錯誤率

    console.print(Panel(summary, title="[bold]Eval Report[/bold]"))  # 印出摘要面板

    # 明細表格：每題一行，顯示各項分數與狀態
    table = Table(title="Per-Query Results")  # 建立明細表格
    table.add_column("Question", max_width=50)  # 問題欄
    table.add_column("Corr", justify="center")  # 正確性
    table.add_column("Grd", justify="center")  # 具體性
    table.add_column("Eff", justify="center")  # 工具效率
    table.add_column("Latency", justify="center")  # 耗時
    table.add_column("Iters", justify="center")  # 迭代次數
    table.add_column("Refl", justify="center")  # reflect 拒絕
    table.add_column("OK", justify="center")  # 是否成功
    table.add_column("Errors")  # 錯誤工具

    for row in build_table(results):  # 填入每題列
        table.add_row(*row)

    console.print(table)  # 印出明細表格


def export_report(results: list[EvalReport], output_path: str | Path):
    """Write results and aggregated stats to a JSON file.

    Args:
        results: All EvalResult objects from a benchmark run.
        output_path: Destination path for the JSON report.
    """
    stats = compute_scores(results)  # 計算整體統計
    report = {"stats": stats, "results": [r.model_dump() for r in results]}  # 組合報告物件
    with open(output_path, "w") as f:  # 寫入 JSON 檔案
        json.dump(report, f, indent=2, ensure_ascii=False)  # 輸出（保留中文）
