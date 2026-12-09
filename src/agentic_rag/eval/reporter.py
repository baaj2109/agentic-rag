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
    rows = []
    for r in results:
        # 收集本題中有錯誤的工具名稱
        failed = [tc.name for tc in r.tool_calls if tc.error]
        rows.append(
            [
                r.question[:50],
                f"{r.correctness_score:.1f}",
                f"{r.groundedness_score:.1f}",
                f"{r.tool_efficiency:.2f}",
                f"{r.latency_ms / 1000:.1f}s",
                str(r.total_iterations),
                str(r.reflect_failures),
                "✓" if r.finished else "✗",
                ",".join(failed) if failed else "-",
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

    console = Console()
    stats = compute_scores(results)

    # 摘要面板：顯示所有查詢的整體統計
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold")
    summary.add_column()
    summary.add_row("Queries", str(stats["total_queries"]))
    summary.add_row("Avg Correctness", f"{stats['avg_correctness']:.2f} / 5.0")
    summary.add_row("Avg Groundedness", f"{stats['avg_groundedness']:.2f} / 5.0")
    summary.add_row("Avg Tool Efficiency", f"{stats['avg_tool_efficiency']:.2f} (F1)")
    summary.add_row("Avg Latency", f"{stats['avg_latency_ms'] / 1000:.1f}s")
    summary.add_row("Avg Iterations", f"{stats['avg_iterations']:.1f}")
    summary.add_row("Avg Reflect Failures", f"{stats['avg_reflect_failures']:.1f}")
    summary.add_row("Success Rate", f"{stats['success_rate'] * 100:.0f}%")
    summary.add_row("Error Rate", f"{stats['error_rate'] * 100:.0f}%")

    console.print(Panel(summary, title="[bold]Eval Report[/bold]"))

    # 明細表格：每題一行，顯示各項分數與狀態
    table = Table(title="Per-Query Results")
    table.add_column("Question", max_width=50)
    table.add_column("Corr", justify="center")
    table.add_column("Grd", justify="center")
    table.add_column("Eff", justify="center")
    table.add_column("Latency", justify="center")
    table.add_column("Iters", justify="center")
    table.add_column("Refl", justify="center")
    table.add_column("OK", justify="center")
    table.add_column("Errors")

    for row in build_table(results):
        table.add_row(*row)

    console.print(table)


def export_report(results: list[EvalReport], output_path: str | Path):
    """Write results and aggregated stats to a JSON file.

    Args:
        results: All EvalResult objects from a benchmark run.
        output_path: Destination path for the JSON report.
    """
    stats = compute_scores(results)
    report = {"stats": stats, "results": [r.model_dump() for r in results]}
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
