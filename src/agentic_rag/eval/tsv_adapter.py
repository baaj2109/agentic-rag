"""Evaluate the agent on a TSV question list (Prompt / Answer / wiki_links)."""

from __future__ import annotations

import csv
from pathlib import Path

from agentic_rag.eval.frames_adapter import run_wiki_eval


def load_tsv(path: str | Path) -> list[dict]:
    """Load and normalise rows from a TSV file.

    Args:
        path: Path to TSV file

    Returns:
        List of dictionaries with keys: question, gold_answer, wiki_links
    """
    rows: list[dict] = []  # 收集正規化後的資料列
    with open(path, newline="", encoding="utf-8") as f:  # 以 UTF-8 開啟 TSV 檔案
        reader = csv.DictReader(f, delimiter="\t")  # 以 Tab 作為欄位分隔符
        for raw in reader:  # 逐列讀取原始資料
            question = (raw.get("Prompt") or "").strip()  # 取得並清理問題欄位
            gold = (raw.get("Answer") or "").strip()  # 取得並清理標準答案欄位
            if not question or not gold:  # 跳過缺少問題或答案的列
                continue
            links_raw = raw.get("wiki_links") or ""  # 取得 wiki 連結欄位
            if isinstance(links_raw, str):  # 若連結欄位為字串
                links_raw = links_raw.strip()  # 去除首尾空白
                if links_raw.startswith("["):  # 嘗試解析 Python list 字串
                    import ast

                    try:
                        links = ast.literal_eval(links_raw)  # 安全解析為 Python 物件
                    except (ValueError, SyntaxError):  # 解析失敗時將整段視為單一連結
                        links = [links_raw]
                else:  # 否則搜尋所有 wikipedia_link 開頭的欄位
                    links = []
                    for k, v in raw.items():
                        if k and k.startswith("wikipedia_link") and (v or "").strip():
                            links.append(v.strip())  # 收集非空的連結
            else:  # 非字串則轉為 list
                links = list(links_raw) if links_raw else []
            links = [u for u in links if isinstance(u, str) and u.strip()]  # 過濾出有效的字串連結
            rows.append({"question": question, "gold_answer": gold, "wiki_links": links})  # 加入正規化結果
    return rows


async def run_tsv_eval(
    path: str | Path,
    limit: int = 0,
    max_steps: int = 30,
    output: str | None = None,
    verbose: bool = True,
    workers: int = 1,
    disable_nodes: str = "",
    disable_tools: str = "",
) -> list:
    """
    Load and normalize TSV data

    Args:
        path: Path to TSV file
        limit: Maximum number of rows to process
        max_steps: Maximum number of steps for each query
        output: Output file path
        verbose: Whether to print progress
        workers: Number of workers for parallel processing
        disable_nodes: Comma-separated graph nodes to bypass (e.g. auto_decompose)
        disable_tools: Comma-separated tools to disable (e.g. decompose)

    Returns:
        List of evaluation results
    """
    rows = load_tsv(path)  # 載入並正規化 TSV 資料
    total = len(rows)  # 記錄原始總筆數
    if limit and limit < total:  # 若指定限制則截取前 limit 筆
        rows = rows[:limit]
    print(f"Running {len(rows)} queries from {path} ({len(rows)}/{total} total)")  # 印出執行進度
    return await run_wiki_eval(
        rows,
        max_steps=max_steps,
        output=output,
        verbose=verbose,
        category="tsv",
        workers=workers,
        disable_nodes=disable_nodes,
        disable_tools=disable_tools,
    )  # 委派給 wiki 評測流程
