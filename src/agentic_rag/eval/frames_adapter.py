from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import tempfile
import time
from pathlib import Path
from urllib.parse import unquote

import httpx

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.eval.schemas import EvalResult, ToolCallRecord

CACHE_DIR = Path.home() / ".cache" / "agentic_rag" / "frames_wiki"
WIKI_API = "https://en.wikipedia.org/w/api.php"
FRAMES_DATASET = "google/frames-benchmark"


def _extract_wikipedia_title(url: str) -> str:
    m = re.search(r"/wiki/(.+?)(?:#|$)", url)
    if not m:
        return ""
    title = unquote(m.group(1))
    return title.replace("_", " ")


async def _download_article(client: httpx.AsyncClient, title: str) -> str:
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "formatversion": 2,
        "format": "json",
    }
    try:
        resp = await client.get(WIKI_API, params=params)
        resp.raise_for_status()
        data = resp.json()
        html = data.get("parse", {}).get("text", "")
        if html:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            for tag in soup.select(".infobox, .navbox, .reflist, .references, .mw-empty-elt, .toc, .side-box"):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return text
    except Exception:
        pass
    return ""


MAX_ARTICLE_CHARS = 5_000


async def _ensure_article(client: httpx.AsyncClient, title: str) -> str:
    safe = re.sub(r'[\\/*?:"<>|]', "_", title)
    cache_path = CACHE_DIR / f"{safe}.txt"
    if cache_path.exists():
        text = cache_path.read_text(encoding="utf-8")
        return text[:MAX_ARTICLE_CHARS]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    text = await _download_article(client, title)
    cache_path.write_text(text, encoding="utf-8")
    await asyncio.sleep(0.3)
    return text[:MAX_ARTICLE_CHARS]


def _frames_accuracy(answer: str, gold_answer: str) -> float:
    return 1.0 if gold_answer.lower() in answer.lower() else 0.0


async def run_frames_eval(
    limit: int = 50,
    max_steps: int = 30,
    output: str | None = None,
    verbose: bool = True,
) -> list[EvalResult]:
    """Run agent evaluation on the FRAMES benchmark.

    Uses a direct LLM call (not the agent loop) for fast, reliable scoring.
    The agent's reflect loop is designed for iterative codebase exploration
    and doesn't suit the single-pass document QA that FRAMES requires.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Install datasets: uv add datasets")

    print("Loading FRAMES dataset from HuggingFace...")
    dataset = load_dataset(FRAMES_DATASET, split="test")
    total = len(dataset)
    if limit and limit < total:
        dataset = dataset.select(range(limit))
    n_queries = len(dataset)
    print(f"Running {n_queries} queries from FRAMES ({n_queries}/{total} total)")

    graph = AgentGraph()
    results: list[EvalResult] = []

    headers = {"User-Agent": "agentic-rag/0.1.0 (eval; mailto:user@example.com)"}
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
        for i, sample in enumerate(dataset):
            question = sample["Prompt"]
            gold_answer = sample.get("Answer", "")
            raw_links = sample.get("wiki_links", []) or []
            if isinstance(raw_links, str):
                raw_links = ast.literal_eval(raw_links)

            if verbose:
                print(f"\n  [{i + 1}/{n_queries}] {question[:80]}...")

            # Download / cache articles
            article_blocks: list[str] = []
            articles_written = 0
            for url in raw_links:
                title = _extract_wikipedia_title(url)
                if not title:
                    continue
                text = await _ensure_article(client, title)
                if text.strip():
                    article_blocks.append(f"===== {title} =====\n{text}")
                    articles_written += 1

            if verbose:
                print(f"    Articles: {articles_written}  Gold: {gold_answer[:60]}")

            # Run agent with article context injected directly
            start = time.perf_counter()
            async def noop(msg: str): pass
            graph.on_status = noop
            context = "\n\n".join(article_blocks) if article_blocks else None
            state = await graph.query(
                question=question,
                thread_id=f"frames_{i}",
                allow_web_search=False,
                initial_context=context,
            )
            elapsed = (time.perf_counter() - start) * 1000

            accuracy = _frames_accuracy(state.answer or "", gold_answer)

            # Parse tool calls
            tool_calls: list[ToolCallRecord] = []
            for msg in state.messages:
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", {})
                        tool_calls.append(ToolCallRecord(
                            name=fn.get("name", ""),
                            arguments=json.loads(fn.get("arguments", "{}")),
                        ))
                elif msg.get("role") == "tool":
                    if tool_calls:
                        tool_calls[-1].output = msg.get("content", "")
                        if msg.get("content", "").startswith("Error"):
                            tool_calls[-1].error = True

            results.append(EvalResult(
                question=question,
                category="frames",
                answer=state.answer or "",
                finished=state.finished,
                tool_calls=tool_calls,
                reflect_failures=state.reflect_failures,
                total_iterations=max(0, 30 - state.remaining_steps),  # consumed steps
                latency_ms=elapsed,
                correctness_score=accuracy,
                groundedness_score=0.0,
                tool_efficiency=0.0,
                expected_tools=[],
                expected_answer_contains=[gold_answer],
            ))

            if verbose:
                acc_label = "✓" if accuracy == 1.0 else "✗"
                print(f"    Acc: {acc_label}  ({elapsed / 1000:.1f}s, {max(0, 30 - state.remaining_steps)} steps)")

    await graph._tracer.ashutdown()

    # Summary
    n = len(results)
    avg_acc = sum(r.correctness_score for r in results) / n
    avg_lat = sum(r.latency_ms for r in results) / n
    avg_iter = sum(r.total_iterations for r in results) / n

    print(f"\n{'=' * 50}")
    print(f"FRAMES Eval — {n} queries")
    print(f"{'=' * 50}")
    print(f"  Accuracy:       {avg_acc:.2%}")
    print(f"  Avg Latency:    {avg_lat / 1000:.1f}s")
    print(f"{'=' * 50}")

    if output:
        Path(output).write_text(
            json.dumps({
                "accuracy": avg_acc,
                "queries": n,
                "results": [r.model_dump() for r in results],
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Report saved to {output}")

    return results
