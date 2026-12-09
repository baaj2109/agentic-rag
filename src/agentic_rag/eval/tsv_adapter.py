"""Evaluate the agent on a TSV question list (Prompt / Answer / wiki_links).

The TSV format matches the FRAMES-style benchmark: each row has a ``Prompt``,
an ``Answer`` and a ``wiki_links`` column (a Python-list string of Wikipedia
URLs).  Articles are downloaded to a temporary directory and the agent answers
using only local files, mirroring ``frames_adapter``.
"""

from __future__ import annotations

import ast
import csv
import asyncio
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote

import httpx

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.eval.frames_adapter import (
    CACHE_DIR,
    _ensure_article,
    _extract_wikipedia_title,
    _frames_accuracy,
)
from agentic_rag.eval.schemas import EvalResult, ToolCallRecord
from agentic_rag.llm.client import LLMClient


def load_tsv(path: str | Path) -> list[dict]:
    """Load and normalise rows from a TSV file.

    Returns a list of dicts with keys: question, gold_answer, wiki_links.
    Rows without a Prompt or Answer are skipped.
    """
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for raw in reader:
            question = (raw.get("Prompt") or "").strip()
            gold = (raw.get("Answer") or "").strip()
            if not question or not gold:
                continue
            links_raw = raw.get("wiki_links") or raw.get("wikipedia_link_1") or ""
            if isinstance(links_raw, str):
                links_raw = links_raw.strip()
                if links_raw.startswith("["):
                    try:
                        links = ast.literal_eval(links_raw)
                    except (ValueError, SyntaxError):
                        links = [links_raw]
                else:
                    # fall back to individual wikipedia_link_* columns
                    links = []
                    for k, v in raw.items():
                        if k and k.startswith("wikipedia_link") and (v or "").strip():
                            links.append(v.strip())
            else:
                links = list(links_raw) if links_raw else []
            links = [u for u in links if isinstance(u, str) and u.strip()]
            rows.append({"question": question, "gold_answer": gold, "wiki_links": links})
    return rows


async def run_tsv_eval(
    path: str | Path,
    limit: int = 0,
    max_steps: int = 30,
    output: str | None = None,
    verbose: bool = True,
) -> list[EvalResult]:
    """Run agent evaluation on a TSV question list."""
    rows = load_tsv(path)
    total = len(rows)
    if limit and limit < total:
        rows = rows[:limit]
    n_queries = len(rows)
    print(f"Running {n_queries} queries from {path} ({n_queries}/{total} total)")

    async def _auto_confirm(question: str) -> str:
        return "yes"

    graph = AgentGraph(on_ask_user=_auto_confirm)
    judge_llm = LLMClient()
    results: list[EvalResult] = []

    headers = {"User-Agent": "agentic-rag/0.1.0 (eval; mailto:user@example.com)"}
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
        for i, sample in enumerate(rows):
            question = sample["question"]
            gold_answer = sample["gold_answer"]
            raw_links = sample["wiki_links"]

            if verbose:
                print(f"\n  [{i + 1}/{n_queries}] {question[:80]}...")

            tmp_dir = Path(tempfile.mkdtemp(prefix="tsv_"))
            articles_written = 0
            try:
                for url in raw_links:
                    title = _extract_wikipedia_title(url)
                    if not title:
                        continue
                    html = await _ensure_article(client, title)
                    if html.strip():
                        safe = re.sub(r'[\\/*?:"<>|]', "_", title)
                        (tmp_dir / f"{safe}.html").write_text(html, encoding="utf-8")
                        articles_written += 1

                if verbose:
                    print(f"    Articles: {articles_written}  Gold: {gold_answer[:60]}")

                file_list = "\n".join(f"  - {f.name}" for f in sorted(tmp_dir.iterdir()))
                strategy = f"""Available local files (each is a Wikipedia article in HTML format):
{file_list}

Rules:
1. For each sub-fact, pick the file whose name most directly matches.
2. Use file_search("keyword") to find matches, then read the matched file with read_file(path, offset=N, max_lines=10).
3. Switch files if a file's content doesn't match your sub-fact; do NOT read the same file more than 3 times.
4. When all sub-facts are found, combine them and call submit_answer.

"""
                start = time.perf_counter()

                async def noop(msg: str):
                    pass

                graph.on_status = noop
                state = await graph.query(
                    question=question,
                    thread_id=f"tsv_{i}",
                    allow_web_search=False,
                    file_search_path=str(tmp_dir),
                    system_prompt_suffix=strategy,
                    max_steps=max_steps,
                )
                elapsed = (time.perf_counter() - start) * 1000
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            accuracy = await _frames_accuracy(state.answer or "", gold_answer, question, judge_llm)

            tool_calls: list[ToolCallRecord] = []
            for msg in state.messages:
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments", "{}"))
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                        tool_calls.append(ToolCallRecord(name=fn.get("name", ""), arguments=args))
                elif msg.get("role") == "tool":
                    if tool_calls:
                        tool_calls[-1].output = msg.get("content", "")
                        if msg.get("content", "").startswith("Error"):
                            tool_calls[-1].error = True

            results.append(
                EvalResult(
                    question=question,
                    category="tsv",
                    answer=state.answer or "",
                    finished=state.finished,
                    tool_calls=tool_calls,
                    reflect_failures=state.reflect_failures,
                    total_iterations=max(0, max_steps - state.remaining_steps),
                    latency_ms=elapsed,
                    correctness_score=accuracy,
                    groundedness_score=0.0,
                    tool_efficiency=0.0,
                    expected_tools=[],
                    expected_answer_contains=[gold_answer],
                )
            )

            if verbose:
                acc_label = "✓" if accuracy == 1.0 else "✗"
                print(f"    Acc: {acc_label}  ({elapsed / 1000:.1f}s, {max(0, max_steps - state.remaining_steps)} steps)")

    await graph._tracer.ashutdown()

    n = len(results)
    if n == 0:
        print("No queries evaluated.")
        return results
    avg_acc = sum(r.correctness_score for r in results) / n
    avg_lat = sum(r.latency_ms for r in results) / n
    avg_iter = sum(r.total_iterations for r in results) / n
    print(f"\n{'=' * 60}")
    print(f"TSV Eval Summary ({n} queries)")
    print(f"  Avg accuracy:   {avg_acc:.1%}")
    print(f"  Avg latency:    {avg_lat / 1000:.1f}s")
    print(f"  Avg iterations: {avg_iter:.1f}")
    print(f"{'=' * 60}")

    if output:
        from agentic_rag.eval.reporter import export_report

        export_report(results, output)
        print(f"\nReport saved to {output}")

    return results