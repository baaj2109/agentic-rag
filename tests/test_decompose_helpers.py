"""Unit tests for the extracted ``decompose`` tool helpers (sub-question
parsing, placeholder detection/filling, fact rendering, file hints)."""

from __future__ import annotations

import pytest

from agentic_rag.agent.tools.decompose import (
    SubResult,
    _candidate_file_hint,
    _extract_entity,
    _extract_team,
    _extract_year,
    _fill_placeholders,
    _has_unfilled_placeholder,
    _known_facts,
    _parse_sub_questions,
)


# === _parse_sub_questions ===


def test_parse_json_array():
    assert _parse_sub_questions('["who won", "what year"]') == ["who won", "what year"]


def test_parse_line_bullets_and_comments():
    text = "1. first question\n- second question\n* third question\n# a comment\n\nfourth question"
    assert _parse_sub_questions(text) == ["1. first question", "second question", "third question", "fourth question"]


def test_parse_empty_returns_empty_list():
    assert _parse_sub_questions("   \n  ") == []
    assert _parse_sub_questions("# only comments\n# here") == []


# === _has_unfilled_placeholder ===


@pytest.mark.parametrize(
    "text", ["who won in [year]?", "the [team] captain", "the [title] book", "won in ?", "during the ?"]
)
def test_unfilled_placeholders_detected(text):
    assert _has_unfilled_placeholder(text)


@pytest.mark.parametrize("text", ["who won in 1999?", "what is the answer", "plain question"])
def test_filled_or_plain_text_not_placeholder(text):
    assert not _has_unfilled_placeholder(text)


# === _fill_placeholders ===


def test_fill_year_placeholder():
    assert _fill_placeholders("who won the cup in [year]?", "They won in 1999.") == "who won the cup in 1999?"


def test_fill_natural_language_year():
    assert _fill_placeholders("who won the cup the year?", "Played in 2001.") == "who won the cup 2001?"


def test_fill_broken_in_question_mark():
    assert _fill_placeholders("who won the cup in ?", "They won in 1999.") == "who won the cup in 1999?"


def test_fill_team_and_title():
    text = "who coached [team] after [title]?"
    filled = _fill_placeholders(text, '**Arsenal** manager of "Invincibles"')
    assert "Arsenal" in filled
    assert "Invincibles" in filled


def test_no_year_placeholder_leaves_text_untouched():
    original = "who is the coach of Arsenal"
    assert _fill_placeholders(original, "Answer: 1999") == original


# === extractors ===


def test_extract_year_last_wins():
    assert _extract_year("founded in 1904, moved in 1999") == "1999"
    assert _extract_year("no digits here") is None


def test_extract_team_bold_first():
    assert _extract_team("The winner was **Manchester United** overall") == "Manchester United"
    assert _extract_team("no team mentioned") is None


def test_extract_entity_quoted_and_parenthesized():
    assert _extract_entity('who wrote "The Hobbit"?') == "The Hobbit"
    assert _extract_entity("what is the status of the animal (Deltaherpeton)?") == "Deltaherpeton"


# === _known_facts / _candidate_file_hint ===


def test_known_facts_renders_answers_skips_paren_prefixed():
    results = [
        SubResult(question="when", answer="1999"),
        SubResult(question="who", answer="(not found)"),
        SubResult(question="what", answer=""),
    ]
    assert _known_facts(results) == "- when → 1999"


def test_candidate_file_hint_matches_filename_terms():
    hint = _candidate_file_hint("what is the Bayeux tapestry about", ["Bayeux_Tapestry.html", "unrelated.txt"])
    assert "Bayeux_Tapestry.html" in hint
    assert "Candidate files" in hint


def test_candidate_file_hint_empty_without_candidates():
    assert _candidate_file_hint("anything", []) == ""
