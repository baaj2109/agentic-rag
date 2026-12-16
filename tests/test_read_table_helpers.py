"""Unit tests for the extracted ``read_table`` helpers (row matching,
single-table formatting, multi-table extraction)."""

from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from agentic_rag.agent.tools.read_table import _extract_tables, _format_table, _matching_row_indices


@pytest.fixture
def soup() -> BeautifulSoup:
    html = """
    <table>
      <tr><th>Name</th><th>Score</th></tr>
      <tr><td>Alice</td><td>10</td></tr>
      <tr><td>Bob</td><td>20</td></tr>
      <tr><td>Carol</td><td>30</td></tr>
      <tr><td>Dave</td><td>40</td></tr>
      <tr><td>Erin</td><td>50</td></tr>
    </table>
    """
    return BeautifulSoup(html, "html.parser")


def test_matching_row_indices_finds_keyword(soup):
    rows = soup.find("table").find_all("tr")
    assert _matching_row_indices(rows, "carol") == [3]


def test_matching_row_indices_empty_keyword_matches_all(soup):
    rows = soup.find("table").find_all("tr")
    # kw 正規化（strip/lower）由 _extract_tables 負責；此處空字串 = 全選
    assert _matching_row_indices(rows, "") == list(range(6))


def test_matching_row_indices_is_case_insensitive_on_row_text(soup):
    rows = soup.find("table").find_all("tr")
    # 呼叫端傳入的 kw 已是小寫；row 文字會被 lower() 後比對
    assert _matching_row_indices(rows, "alice") == [1]


def test_format_table_outputs_header_and_context(soup):
    table = soup.find("table")
    lines = _format_table(table, ti=0, kw="carol", max_rows=20)
    assert lines[0] == "--- Table 1 ---"
    assert "Name | Score" in lines
    # matched row (Carol, idx 3) plus ±2 context rows -> indices 1..5
    assert any("Carol" in line and "30" in line for line in lines)
    assert any("Alice" in line for line in lines)  # context row above
    assert any("Erin" in line for line in lines)  # context row below


def test_format_table_keyword_no_match_returns_empty(soup):
    table = soup.find("table")
    assert _format_table(table, ti=0, kw="zzz-no-match", max_rows=20) == []


def test_format_table_no_keyword_matches_all_rows(soup):
    table = soup.find("table")
    # 空關鍵字 → 所有列都算命中；上下文視窗上限是 max_rows + 4
    lines = _format_table(table, ti=0, kw="", max_rows=1)
    assert any("Dave" in line for line in lines)
    assert not any("Erin" in line for line in lines)  # capped at max_rows + 4 rows


def test_format_table_empty_table_returns_empty():
    empty = BeautifulSoup("<table></table>", "html.parser").find("table")
    assert _format_table(empty, ti=0, kw="", max_rows=20) == []


def test_extract_tables_keyword_is_normalized(soup):
    # _extract_tables 會 strip().lower() 關鍵字 → 大小寫/空白不影響匹配
    lines = _extract_tables(soup, keyword="  CAROL  ", max_rows=10)
    assert any("Carol" in line for line in lines)


def test_extract_tables_multiple_tables(soup):
    second = BeautifulSoup("<table><tr><th>X</th></tr><tr><td>target-value</td></tr></table>", "html.parser").find(
        "table"
    )
    soup.append(second)
    lines = _extract_tables(soup, keyword="target-value", max_rows=10)
    # 第一個表格沒有命中關鍵字 → 不輸出；第二個表格命中 → Table 2
    assert not any("--- Table 1 ---" in line for line in lines)
    assert any("--- Table 2 ---" in line for line in lines)
    assert any("target-value" in line for line in lines)


def test_extract_tables_no_tables_returns_empty():
    plain = BeautifulSoup("<p>no tables here</p>", "html.parser")
    assert _extract_tables(plain, keyword="", max_rows=10) == []
