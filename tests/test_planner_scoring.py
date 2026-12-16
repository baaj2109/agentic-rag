"""Unit tests for the extracted ``planner._discover`` scoring helpers
(content hits, filename hits, ranking)."""

from __future__ import annotations

from agentic_rag.agent.planner import _collect_content_hits, _merge_filename_hits, _rank_discovered_files


def test_collect_content_hits_parses_match_lines():
    outputs = [
        ("tapestry", "- Bayeux_Tapestry.html (3 matches)\n- other.html (1 matches)\nno match line"),
        ("war", "- Bayeux_Tapestry.html (2 matches)"),
    ]
    file_terms, file_weights = _collect_content_hits(outputs, {"tapestry": 2.0, "war": 1.0})

    assert file_terms["Bayeux_Tapestry.html"] == {"tapestry", "war"}
    # tapestry hit weight 2.0 + war hit weight 1.0; other.html only got tapestry (2.0)
    assert file_weights["Bayeux_Tapestry.html"] == 3.0
    assert file_weights["other.html"] == 2.0


def test_collect_content_hits_only_top3_per_keyword():
    output = "".join(f"- f{i}.txt (1 matches)\n" for i in range(6))
    file_terms, _ = _collect_content_hits([("kw", output)], {"kw": 1.0})
    assert len(file_terms) == 3  # hits_this_kw[:3]


def test_collect_content_hits_skips_unmatched_lines():
    file_terms, file_weights = _collect_content_hits([("kw", "Error: path missing\nSummary line")], {"kw": 1.0})
    assert file_terms == {}
    assert file_weights == {}


def test_merge_filename_hits_adds_terms_and_score():
    file_terms: dict[str, set[str]] = {}
    file_weights: dict[str, float] = {}
    _merge_filename_hits({"Pope_Paul_II.html": (5.0, ["Pope Paul II", "pope"])}, file_terms, file_weights)
    assert file_terms["Pope_Paul_II.html"] == {"Pope Paul II", "pope"}
    assert file_weights["Pope_Paul_II.html"] == 5.0


def test_merge_filename_hits_accumulates_with_content_hits():
    file_terms: dict[str, set[str]] = {"a.html": {"war"}}
    file_weights: dict[str, float] = {"a.html": 2.0}
    _merge_filename_hits({"a.html": (3.0, ["tapestry"])}, file_terms, file_weights)
    assert file_weights["a.html"] == 5.0
    assert file_terms["a.html"] == {"war", "tapestry"}


def test_rank_discovered_files_orders_by_weight():
    file_terms = {"low.html": {"a"}, "high.html": {"a", "b"}, "mid.html": {"a"}}
    file_weights = {"low.html": 1.0, "high.html": 9.0, "mid.html": 4.0}
    top = _rank_discovered_files(file_terms, file_weights)
    assert top[0] == "high.html"
    assert top[1] == "mid.html"
    assert top[2] == "low.html"


def test_rank_discovered_files_respects_limit():
    file_terms = {f"f{i}.html": {"x"} for i in range(15)}
    file_weights = {f"f{i}.html": float(i) for i in range(15)}
    top = _rank_discovered_files(file_terms, file_weights, limit=10)
    assert len(top) == 10
    assert top[0] == "f14.html"  # highest weight first
