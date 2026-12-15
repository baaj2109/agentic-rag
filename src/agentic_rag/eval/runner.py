from __future__ import annotations

import json
import time
from pathlib import Path

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.eval.schemas import BenchmarkItem, EvalResult, ToolCallRecord


def load_benchmark(path: str | Path) -> list[BenchmarkItem]:
    """Load a single JSONL file or all JSONL files under a directory.

    Args:
        path: Path to a ``.jsonl`` file or a directory containing ``*.jsonl`` files.

    Returns:
        Flat list of BenchmarkItem objects merged from all found files.
    """
    path = Path(path)  # 轉換為 Path 物件
    # 自動偵測：傳目錄就跑全部 *.jsonl，傳檔案就跑單一檔案
    if path.is_dir():  # 目錄：合併所有 jsonl 檔案
        items = []
        for f in sorted(path.glob("*.jsonl")):
            items.extend(_load_single(f))
        return items
    return _load_single(path)


def _load_single(path: Path) -> list[BenchmarkItem]:
    """Parse one JSONL file into a list of BenchmarkItem objects.

    Args:
        path: Path to JSONL file

    Returns:
        List of BenchmarkItem objects
    """
    items = []  # 儲存解析項目
    with open(path) as f:
        # 逐行讀取 JSON，跳過空白行
        for line in f:  # 逐行讀取 JSON
            line = line.strip()
            if line:  # 跳過空白行
                items.append(BenchmarkItem(**json.loads(line)))
    return items


async def run_single(
    item: BenchmarkItem, graph: AgentGraph, thread_id: str = "eval", file_search_path: str | None = None
) -> EvalResult:
    """Execute one benchmark query and collect tool-call records.

    Args:
        item: The benchmark item to run.
        graph: An AgentGraph instance (shared across items for state resumption).
        thread_id: Thread ID passed to the agent graph.
        file_search_path: Optional base-path override for file tools.

    Returns:
        EvalResult with latency, messages parsed into ToolCallRecords, and reference
        fields copied from the BenchmarkItem.
    """
    start = time.perf_counter()  # 記錄開始時間
    tool_calls: list[ToolCallRecord] = []  # 儲存 tool call 紀錄

    # 抑制 status callback（批量執行不需要終端狀態更新）
    async def capture_on_status(msg: str):
        pass

    graph.on_status = capture_on_status

    state = await graph.query(
        question=item.question, thread_id=thread_id, file_search_path=file_search_path
    )  # 執行 agent 查詢
    elapsed = (time.perf_counter() - start) * 1000  # 計算延遲毫秒

    # 從 agent 的完整訊息記錄中萃取 tool call 順序與結果
    for msg in state.messages:  # 萃取 tool call 順序與結果
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})  # 取得函式資訊
                tool_calls.append(
                    ToolCallRecord(name=fn.get("name", ""), arguments=json.loads(fn.get("arguments", "{}")))
                )
        elif msg.get("role") == "tool":  # 配對 tool 回傳結果
            # 將 tool 的回傳結果配對到最近一次 tool_call
            if tool_calls:
                tool_calls[-1].output = msg.get("content", "")
                if msg.get("content", "").startswith("Error"):  # 標記錯誤回應
                    tool_calls[-1].error = True

    return EvalResult(
        question=item.question,
        category=item.category,
        answer=state.answer,
        finished=state.finished,
        tool_calls=tool_calls,
        reflect_failures=state.reflect_failures,
        total_iterations=max(0, state.max_steps - state.remaining_steps),  # consumed steps
        latency_ms=elapsed,
        expected_tools=item.expected_tools,
        expected_answer_contains=item.expected_answer_contains,
    )


async def run_benchmark(
    items: list[BenchmarkItem], file_search_path: str | None = None, verbose: bool = False
) -> list[EvalResult]:
    """Batch-run multiple benchmark queries sequentially.

    Args:
        items: The list of benchmark items to execute.
        file_search_path: Optional base-path override for file tools.
        verbose: Whether to print progress to stdout.

    Returns:
        List of EvalResult objects, one per input item.
    """
    graph = AgentGraph()  # 建立共用 graph 實例
    results: list[EvalResult] = []  # 儲存評估結果

    # 逐題執行（共用 graph 實例以維持 state 恢復）
    for i, item in enumerate(items):  # 逐題執行
        if verbose:
            print(f"  [{i + 1}/{len(items)}] {item.question[:60]}...")
        result = await run_single(item, graph, file_search_path=file_search_path)
        results.append(result)

    # 批次結束後關閉 Langfuse tracer，避免 pending traces
    await graph._tracer.ashutdown()  # 關閉 tracer，避免 pending traces
    return results
