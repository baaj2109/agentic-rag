"""Evaluate the agent on a TSV question list (Prompt / Answer / wiki_links)."""

from __future__ import annotations

import csv
from pathlib import Path

from agentic_rag.eval.frames_adapter import run_wiki_eval


def load_tsv(path: str | Path) -> list[dict]:
    """Load and normalise rows from a TSV file."""
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for raw in reader:
            question = (raw.get("Prompt") or "").strip()
            gold = (raw.get("Answer") or "").strip()
            if not question or not gold:
                continue
            links_raw = raw.get("wiki_links") or ""
            if isinstance(links_raw, str):
                links_raw = links_raw.strip()
                if links_raw.startswith("["):
                    import ast

                    try:
                        links = ast.literal_eval(links_raw)
                    except (ValueError, SyntaxError):
                        links = [links_raw]
                else:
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
) -> list:
    rows = load_tsv(path)
    total = len(rows)
    if limit and limit < total:
        rows = rows[:limit]
    print(f"Running {len(rows)} queries from {path} ({len(rows)}/{total} total)")
    return await run_wiki_eval(rows, max_steps=max_steps, output=output, verbose=verbose, category="tsv")