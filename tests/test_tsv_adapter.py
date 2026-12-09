from __future__ import annotations

import tempfile
from pathlib import Path

from agentic_rag.eval.tsv_adapter import load_tsv


def test_load_tsv_basic():
    content = (
        "Prompt\tAnswer\twiki_links\n"
        'Q1\tA1\t["https://en.wikipedia.org/wiki/Foo"]\n'
        'Q2\tA2\t\n'
    )
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as f:
        f.write(content)
        path = f.name
    rows = load_tsv(path)
    assert len(rows) == 2
    assert rows[0]["question"] == "Q1"
    assert rows[0]["gold_answer"] == "A1"
    assert rows[0]["wiki_links"] == ["https://en.wikipedia.org/wiki/Foo"]
    assert rows[1]["wiki_links"] == []


def test_load_tsv_skips_empty():
    content = "Prompt\tAnswer\twiki_links\n\tA1\t[]\nQ2\t\t[]\n"
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as f:
        f.write(content)
        path = f.name
    rows = load_tsv(path)
    assert rows == []