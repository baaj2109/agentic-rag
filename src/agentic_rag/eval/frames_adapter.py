from __future__ import annotations

import ast
import asyncio
import json
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import httpx

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.agent.graph_spec import resolve_spec
from agentic_rag.eval.judge import _extract_json
from agentic_rag.eval.schemas import EvalResult, ToolCallRecord
from agentic_rag.llm.client import LLMClient
from agentic_rag.storage.vector_store import NullVectorStore

CACHE_DIR = Path.home() / ".cache" / "agentic_rag" / "frames_wiki"
WIKI_API = "https://en.wikipedia.org/w/api.php"
FRAMES_DATASET = "google/frames-benchmark"

# Local-wiki benchmark: keep only the tools that can touch the downloaded
# articles. Vector/web/path/queue tools are pure distractions here.
EVAL_DISABLED_TOOLS = frozenset(
    {"ask_user", "set_base_path", "get_base_path", "add_to_queue", "tree", "markitdown", "retrieve", "web_search"}
)


def _extract_wikipedia_title(url: str) -> str:
    m = re.search(r"/wiki/(.+?)(?:#|$)", url)  # 從 URL 萃取 wiki 標題
    if not m:  # 無法解析標題
        return ""
    title = unquote(m.group(1))  # URL 解碼
    return title.replace("_", " ")  # 底線轉空白


async def _download_article(client: httpx.AsyncClient, title: str) -> str:
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "formatversion": 2,
        "format": "json",
    }  # Wikipedia API 參數
    try:
        resp = await client.get(WIKI_API, params=params)  # 呼叫 Wikipedia API
        resp.raise_for_status()  # 檢查 HTTP 狀態
        data = resp.json()  # 解析 JSON 回應
        html = data.get("parse", {}).get("text", "")  # 取得文章 HTML
        if html:  # 有內容才解析
            from bs4 import BeautifulSoup  # 延遲匯入

            soup = BeautifulSoup(html, "html.parser")  # 解析 HTML
            # 保留 .infobox：population/employees/date/area 等結構化事實常在裡面，
            # read_table 也需要 <table> 才能抽出 ranking/list 類答案。
            for tag in soup.select(".navbox, .reflist, .references, .mw-empty-elt, .toc, .side-box"):
                tag.decompose()  # 刪除雜訊元素
            return str(soup)  # 回傳清理後 HTML
    except Exception:  # nosec B110
        pass  # 下載或解析失敗
    return ""  # 回傳空字串


async def _ensure_article(client: httpx.AsyncClient, title: str) -> str:
    """Ensure an article is downloaded and cached.

    Args:
        client: HTTP client
        title: Article title

    Returns:
        Article HTML content
    """
    safe = re.sub(r'[\\/*?:"<>|]', "_", title)  # 清理檔名非法字元
    cache_dir = CACHE_DIR / "v2"  # v2：保留 infobox 的新版 cache，避免吃到舊的無 infobox HTML
    cache_path = cache_dir / f"{safe}.html"  # cache 檔案路徑
    if cache_path.exists():  # 命中 cache 直接回傳
        return cache_path.read_text(encoding="utf-8")
    cache_dir.mkdir(parents=True, exist_ok=True)  # 建立 cache 目錄
    html = await _download_article(client, title)  # 下載文章
    # 空內容（下載失敗/頁面不存在）不寫入 cache，避免污染 — 下次可重試
    if html.strip():  # 僅在有內容時寫入 cache
        cache_path.write_text(html, encoding="utf-8")
    await asyncio.sleep(0.3)  # 禮貌性延遲，避免請求過快
    return html  # 回傳 HTML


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
    """Check if gold answer is a substring of answer.

    Args:
        answer: Agent's answer
        gold_answer: Gold answer

    Returns:
        True if gold answer is a substring of answer
    """
    return bool(gold_answer) and gold_answer.lower() in answer.lower()  # 子字串比對捷徑


async def _frames_accuracy(answer: str, gold_answer: str, question: str, llm: LLMClient) -> float:
    """Binary correctness: cheap substring shortcut, else LLM judge.

    A substring hit counts as correct immediately. Otherwise an LLM judge
    decides, tolerating formatting/phrasing differences (numbers-as-words,
    dates, units). Falls back to the substring result if judging fails.
    """
    if _substring_match(answer, gold_answer):  # 子字串命中直接視為正確
        return 1.0
    if not (answer or "").strip():  # 空答案直接錯誤
        return 0.0
    try:
        result = await llm.generate(  # 呼叫 LLM 評分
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
        parsed = _extract_json(result.text)  # 萃取 JSON
        if parsed is not None and "correct" in parsed:  # 依 LLM 判斷
            return 1.0 if bool(parsed["correct"]) else 0.0
    except Exception:  # nosec B110
        pass  # 評分失敗
    return 0.0  # 預設錯誤


@dataclass
class _EvalShared:
    """``run_wiki_eval`` 內部共享的不變設定（每個 worker / 單題都會用到）。"""

    category: str
    max_steps: int
    verbose: bool
    n_queries: int
    disabled_tools: set[str]
    judge_llm: LLMClient


async def _eval_auto_confirm(question: str) -> str:
    """eval 模式的 ask_user 自動確認（永遠回答 yes，不阻塞批次）。"""
    return "yes"


def _sample_fields(sample: dict) -> tuple[str, str, list]:
    """從 eval row 取出 ``(question, gold_answer, wiki_links)``。

    支援 ``question/Prompt`` 與 ``gold_answer/Answer`` 欄位名；``wiki_links``
    若是字串會嘗試 ``ast.literal_eval`` 解析成 list，失敗則視為單一連結。
    """
    question = sample["question"] if "question" in sample else sample["Prompt"]
    gold_answer = sample.get("gold_answer", sample.get("Answer", ""))
    raw_links = sample.get("wiki_links", [])
    if isinstance(raw_links, str):
        try:
            raw_links = ast.literal_eval(raw_links)
        except (ValueError, SyntaxError):
            raw_links = [raw_links]
    return question, gold_answer, raw_links


async def _download_sample_articles(client: httpx.AsyncClient, raw_links: list, tmp_dir: Path) -> int:
    """把 sample 的 wiki_links 全部下載成 HTML 檔到 ``tmp_dir``，回傳實際寫入數。"""
    written = 0
    for url in raw_links:  # 下載每篇 wiki 文章
        title = _extract_wikipedia_title(url)  # 萃取標題
        if not title:  # 無標題則跳過
            continue
        html = await _ensure_article(client, title)  # 確保文章已下載
        if html.strip():  # 有內容才寫入檔案
            safe = re.sub(r'[\\/*?:"<>|]', "_", title)  # 清理檔名
            (tmp_dir / f"{safe}.html").write_text(html, encoding="utf-8")  # 寫入 HTML 檔
            written += 1  # 計數已寫入文章
    return written


def _build_eval_strategy(tmp_dir: Path, disabled_tools: set[str]) -> str:
    """產生 eval 專用 ``system_prompt_suffix``：列出本地檔案、allowed/blocked tools 與規則。"""
    file_list = "\n".join(f"  - {f.name}" for f in sorted(tmp_dir.iterdir()))  # 列出檔案
    allowed_tools = [
        t
        for t in ("file_search", "read_file", "list_files", "read_table", "calculator", "decompose", "submit_answer")
        if t not in disabled_tools
    ]
    blocked_tools = sorted(disabled_tools)
    return f"""Available local files (each is a Wikipedia article in HTML format):
{file_list}

Allowed tools for this benchmark: {", ".join(allowed_tools)}.
Do NOT use {", ".join(blocked_tools)}.

Rules:
1. For each sub-fact, pick the file whose name most directly matches.
2. Use file_search("keyword") to find matches, then read the matched file with read_file(path, offset=N, max_lines=10).
3. For counts, rankings, populations, dates, tables, or lists, prefer read_table(path, keyword=...) or read_file around the table/list lines; do not rely on file_search snippets alone.
4. Switch files if a file's content doesn't match your sub-fact; do NOT read the same file more than 3 times.
5. submit_answer must contain only the final requested value(s): for a number/name/date output just that value; for multiple items output exactly the requested items in the question's order. Never output "not confirmed", reasoning, partial notes, or extra candidates.
6. When all sub-facts are found, combine them and call submit_answer.

"""


def _tool_call_records(state) -> list[ToolCallRecord]:
    """從 ``state.messages`` 萃取 ``ToolCallRecord``（含 tool output / error 旗標）。"""
    tool_calls: list[ToolCallRecord] = []
    for msg in state.messages:  # 萃取 tool calls
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments", "{}"))
                except (json.JSONDecodeError, TypeError):
                    args = {}
                tool_calls.append(ToolCallRecord(name=fn.get("name", ""), arguments=args))  # 記錄 tool call
        elif msg.get("role") == "tool":
            if tool_calls:
                tool_calls[-1].output = msg.get("content", "")
                if msg.get("content", "").startswith("Error"):
                    tool_calls[-1].error = True
    return tool_calls


def _eval_error_result(sample: dict, exc: Exception, category: str) -> EvalResult:
    """單題拋例外時產生 0 分的 ERROR ``EvalResult``（不拖垮整批）。"""
    question = sample.get("question", sample.get("Prompt", ""))
    gold_answer = sample.get("gold_answer", sample.get("Answer", ""))
    return EvalResult(
        question=question,
        category=category,
        answer=f"ERROR: {exc}",
        finished=False,
        tool_calls=[],
        reflect_failures=0,
        total_iterations=0,
        latency_ms=0.0,
        correctness_score=0.0,
        groundedness_score=0.0,
        tool_efficiency=0.0,
        expected_tools=[],
        expected_answer_contains=[gold_answer],
    )


async def _run_eval_sample(
    shared: _EvalShared, client: httpx.AsyncClient, graph: AgentGraph, i: int, sample: dict
) -> EvalResult:
    """跑單一 eval 題：下載文章 → strategy prompt → ``graph.query`` → judge → ``EvalResult``。"""
    question, gold_answer, raw_links = _sample_fields(sample)
    if shared.verbose:
        print(f"\n  [{i + 1}/{shared.n_queries}] {question[:80]}...")

    tmp_dir = Path(tempfile.mkdtemp(prefix="wiki_"))  # 建立暫存目錄
    try:
        articles_written = await _download_sample_articles(client, raw_links, tmp_dir)
        if shared.verbose:
            print(f"    Articles: {articles_written}  Gold: {gold_answer[:60]}")

        strategy = _build_eval_strategy(tmp_dir, shared.disabled_tools)
        start = time.perf_counter()  # 記錄開始時間

        async def noop(msg: str):
            pass

        graph.on_status = noop
        state = await graph.query(  # 執行 agent 查詢
            question=question,
            thread_id=f"{shared.category}_{i}",
            allow_web_search=False,
            file_search_path=str(tmp_dir),
            system_prompt_suffix=strategy,
            max_steps=shared.max_steps,
        )
        elapsed = (time.perf_counter() - start) * 1000  # 計算延遲
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)  # 清理暫存目錄

    accuracy = await _frames_accuracy(state.answer or "", gold_answer, question, shared.judge_llm)  # 計算正確性
    tool_calls = _tool_call_records(state)

    return EvalResult(
        question=question,
        category=shared.category,
        answer=state.answer or "",
        finished=state.finished,
        tool_calls=tool_calls,
        reflect_failures=state.reflect_failures,
        total_iterations=max(0, state.max_steps - state.remaining_steps),
        latency_ms=elapsed,
        correctness_score=accuracy,
        groundedness_score=0.0,
        tool_efficiency=0.0,
        expected_tools=[],
        expected_answer_contains=[gold_answer],
    )


def _print_eval_summary(ordered: list[EvalResult], category: str) -> None:
    """印出 eval 彙總統計（avg accuracy / latency / iterations）。"""
    n = len(ordered)
    avg_acc = sum(r.correctness_score for r in ordered) / n  # 平均正確率
    avg_lat = sum(r.latency_ms for r in ordered) / n  # 平均延遲
    avg_iter = sum(r.total_iterations for r in ordered) / n  # 平均迭代數
    print(f"\n{'=' * 60}")
    print(f"{category} Eval Summary ({n} queries)")
    print(f"  Avg accuracy:   {avg_acc:.1%}")
    print(f"  Avg latency:    {avg_lat / 1000:.1f}s")
    print(f"  Avg iterations: {avg_iter:.1f}")
    print(f"{'=' * 60}")


async def run_wiki_eval(
    rows: list[dict],
    max_steps: int = 30,
    output: str | None = None,
    verbose: bool = True,
    category: str = "frames",
    workers: int = 1,
    disable_nodes: str = "",
    disable_tools: str = "",
) -> list[EvalResult]:
    """Shared evaluation loop over a list of {question, gold_answer, wiki_links}.

    流程：setup spec/shared → 每個 worker 建獨立 ``AgentGraph`` 依序跑題目
    （``_run_eval_sample``）→ 單題例外記成 ERROR result → 彙總統計並匯出。

    Args:
        rows: List of dictionaries with keys: question, gold_answer, wiki_links
        max_steps: Maximum number of steps for each query
        output: Output file path
        verbose: Whether to print progress
        category: Benchmark category
        workers: Number of workers for parallel processing
        disable_nodes: Comma-separated graph nodes to bypass (e.g. auto_decompose)
        disable_tools: Comma-separated tools to disable (e.g. decompose)

    Returns:
        List of evaluation results
    """
    n_queries = len(rows)
    workers = max(1, min(workers, n_queries)) if n_queries else 1
    suffix = f" with {workers} workers" if workers > 1 else ""
    print(f"Running {n_queries} queries{suffix}")  # 印出查詢數量

    disabled_tools = set(EVAL_DISABLED_TOOLS)
    if disable_tools:
        disabled_tools.update(part.strip() for part in disable_tools.split(",") if part.strip())

    # FRAMES questions are already self-contained; rewriting only adds latency
    # and can drop precise entity names. Benchmark spec also trims the toolset.
    spec = resolve_spec().merged(
        disabled_nodes=disable_nodes,
        disabled_tools=disabled_tools,
        rewrite_enabled=False,
        sub_agent_max_steps=8,  # FRAMES 子問題常需要 file_search→read_file→再查證，5 步太緊
    )
    shared = _EvalShared(
        category=category,
        max_steps=max_steps,
        verbose=verbose,
        n_queries=n_queries,
        disabled_tools=disabled_tools,
        judge_llm=LLMClient(),  # 評分用 LLM 客戶端
    )
    results: list[EvalResult | None] = [None] * n_queries  # 依原始順序儲存結果
    done = 0
    progress_lock = asyncio.Lock()

    async def _worker(client: httpx.AsyncClient, indices: list[int]) -> None:
        nonlocal done
        graph = AgentGraph(
            on_ask_user=_eval_auto_confirm, spec=spec, store=NullVectorStore()
        )  # 每個 worker 獨立 graph，避免共享可變狀態
        try:
            for i in indices:
                sample = rows[i]
                try:
                    result = await _run_eval_sample(shared, client, graph, i, sample)
                except Exception as exc:  # 單題失敗不拖垮整批，記成 0 分
                    result = _eval_error_result(sample, exc, category)
                    if verbose:
                        print(f"    ERROR: {exc}")
                results[i] = result
                async with progress_lock:
                    done += 1
                    if verbose:
                        acc_label = "✓" if result.correctness_score == 1.0 else "✗"
                        print(
                            f"    Acc: {acc_label}  ({result.latency_ms / 1000:.1f}s, {result.total_iterations} steps)"
                            f"  [{done}/{n_queries}]"
                        )
        finally:
            await graph._tracer.ashutdown()  # 關閉 worker 的 tracer

    headers = {"User-Agent": "agentic-rag/0.1.0 (eval; mailto:user@example.com)"}  # HTTP 標頭
    index_groups = [list(range(w, n_queries, workers)) for w in range(workers)]
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:  # HTTP 客戶端
        await asyncio.gather(*(_worker(client, idxs) for idxs in index_groups if idxs))

    ordered = [r for r in results if r is not None]
    if len(ordered) == 0:  # 無結果則提早返回
        print("No queries evaluated.")
        return ordered
    _print_eval_summary(ordered, category)

    if output:  # 有指定輸出路徑則匯出報告
        from agentic_rag.eval.reporter import export_report

        export_report(ordered, output)  # 匯出報告
        print(f"\nReport saved to {output}")

    return ordered


async def run_frames_eval(
    limit: int = 50, max_steps: int = 30, output: str | None = None, verbose: bool = True
) -> list[EvalResult]:
    """Run agent evaluation on the FRAMES benchmark.

    Loads the HuggingFace dataset, normalises rows, and delegates to
    :func:`run_wiki_eval`.

    Args:
        limit: Maximum number of rows to process
        max_steps: Maximum number of steps for each query
        output: Output file path
        verbose: Whether to print progress

    Returns:
        List of evaluation results
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Install datasets: uv add datasets")  # 提示安裝 datasets

    print("Loading FRAMES dataset from HuggingFace...")  # 載入資料集
    dataset = load_dataset(FRAMES_DATASET, split="test")  # nosec B615  # 載入 test split
    total = len(dataset)  # 總筆數
    if limit and limit < total:  # 限制筆數
        dataset = dataset.select(range(limit))

    rows = []  # 儲存正規化後的資料
    for sample in dataset:  # 正規化每筆資料
        raw_links = sample.get("wiki_links", []) or []  # 取得 wiki 連結
        if isinstance(raw_links, str):
            try:
                raw_links = ast.literal_eval(raw_links)  # 解析字串為 list
            except (ValueError, SyntaxError):
                raw_links = [raw_links]
        rows.append(
            {"question": sample["Prompt"], "gold_answer": sample.get("Answer", ""), "wiki_links": raw_links}
        )  # 組裝 row

    print(f"Running {len(rows)} queries from FRAMES ({len(rows)}/{total} total)")  # 印出執行資訊
    return await run_wiki_eval(rows, max_steps=max_steps, output=output, verbose=verbose, category="frames")  # 委派執行
