from __future__ import annotations

import ast
import asyncio
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import unquote

import httpx

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.eval.judge import _extract_json
from agentic_rag.eval.schemas import EvalResult, ToolCallRecord
from agentic_rag.llm.client import LLMClient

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
    params = {"action": "parse", "page": title, "prop": "text", "formatversion": 2, "format": "json"}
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
            return str(soup)
    except Exception:  # nosec B110
        pass
    return ""


async def _ensure_article(client: httpx.AsyncClient, title: str) -> str:
    safe = re.sub(r'[\\/*?:"<>|]', "_", title)
    cache_path = CACHE_DIR / f"{safe}.html"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    html = await _download_article(client, title)
    # 空內容（下載失敗/頁面不存在）不寫入 cache，避免污染 — 下次可重試
    if html.strip():
        cache_path.write_text(html, encoding="utf-8")
    await asyncio.sleep(0.3)
    return html


JUDGE_SYSTEM_PROMPT = (
    "You are an impartial grader for a factual QA benchmark. "
    "Decide whether the agent's answer is correct given the gold answer. "
    "The answer is correct if it conveys the same fact as the gold answer, "
    "allowing for differences in formatting, phrasing, units, or extra "
    "surrounding text. Respond with valid JSON only, no markdown fences: "
    '{"correct": true} or {"correct": false}'
)

JUDGE_USER_PROMPT = (
    "Question: {question}\n\n"
    "Gold answer: {gold}\n\n"
    "Agent's answer: {answer}\n\n"
    "Is the agent's answer correct? Respond with JSON only:"
)


def _substring_match(answer: str, gold_answer: str) -> bool:
    return bool(gold_answer) and gold_answer.lower() in answer.lower()


async def _frames_accuracy(answer: str, gold_answer: str, question: str, llm: LLMClient) -> float:
    """Binary correctness: cheap substring shortcut, else LLM judge.

    A substring hit counts as correct immediately. Otherwise an LLM judge
    decides, tolerating formatting/phrasing differences (numbers-as-words,
    dates, units). Falls back to the substring result if judging fails.
    """
    if _substring_match(answer, gold_answer):
        return 1.0
    if not (answer or "").strip():
        return 0.0
    try:
        result = await llm.generate(
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_PROMPT.format(
                        question=question, gold=gold_answer or "(empty)", answer=answer
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=64,
        )
        parsed = _extract_json(result.text)
        if parsed is not None and "correct" in parsed:
            return 1.0 if bool(parsed["correct"]) else 0.0
    except Exception:  # nosec B110
        pass
    return 0.0


async def run_wiki_eval(
    rows: list[dict],
    max_steps: int = 30,
    output: str | None = None,
    verbose: bool = True,
    category: str = "frames",
) -> list[EvalResult]:
    """Shared evaluation loop over a list of {question, gold_answer, wiki_links}."""
    n_queries = len(rows)
    print(f"Running {n_queries} queries")

    async def _auto_confirm(question: str) -> str:
        return "yes"

    graph = AgentGraph(on_ask_user=_auto_confirm)
    judge_llm = LLMClient()
    results: list[EvalResult] = []

    headers = {"User-Agent": "agentic-rag/0.1.0 (eval; mailto:user@example.com)"}
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
        for i, sample in enumerate(rows):
            question = sample["question"] if "question" in sample else sample["Prompt"]
            gold_answer = sample.get("gold_answer", sample.get("Answer", ""))
            raw_links = sample.get("wiki_links", sample.get("wiki_links", []))
            if isinstance(raw_links, str):
                try:
                    raw_links = ast.literal_eval(raw_links)
                except (ValueError, SyntaxError):
                    raw_links = [raw_links]

            if verbose:
                print(f"\n  [{i + 1}/{n_queries}] {question[:80]}...")

            tmp_dir = Path(tempfile.mkdtemp(prefix="wiki_"))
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
                    thread_id=f"{category}_{i}",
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
                    category=category,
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
                acc_label = "\u2713" if accuracy == 1.0 else "\u2717"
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
    print(f"{category} Eval Summary ({n} queries)")
    print(f"  Avg accuracy:   {avg_acc:.1%}")
    print(f"  Avg latency:    {avg_lat / 1000:.1f}s")
    print(f"  Avg iterations: {avg_iter:.1f}")
    print(f"{'=' * 60}")

    if output:
        from agentic_rag.eval.reporter import export_report

        export_report(results, output)
        print(f"\nReport saved to {output}")

    return results


async def run_frames_eval(
    limit: int = 50, max_steps: int = 30, output: str | None = None, verbose: bool = True
) -> list[EvalResult]:
    """Run agent evaluation on the FRAMES benchmark.

    Loads the HuggingFace dataset, normalises rows, and delegates to
    :func:`run_wiki_eval`.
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

    rows = []
    for sample in dataset:
        raw_links = sample.get("wiki_links", []) or []
        if isinstance(raw_links, str):
            try:
                raw_links = ast.literal_eval(raw_links)
            except (ValueError, SyntaxError):
                raw_links = [raw_links]
        rows.append(
            {
                "question": sample["Prompt"],
                "gold_answer": sample.get("Answer", ""),
                "wiki_links": raw_links,
            }
        )

    print(f"Running {len(rows)} queries from FRAMES ({len(rows)}/{total} total)")
    return await run_wiki_eval(rows, max_steps=max_steps, output=output, verbose=verbose, category="frames")
