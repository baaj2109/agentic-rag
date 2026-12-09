"""Rewrite-drift verification: a rewrite must still ask the original question.

``REWRITE_PROMPT`` states the rules ("never swap key terms", "never invent
facts", "never drop time anchors"), but a prompt cannot enforce them. These tests
cover the enforcement layer: the deterministic checks gate every rewrite, an LLM
judge only arbitrates violations, and anything that survives a retry falls back
to the original question rather than being passed downstream.

Fully offline: the LLM is a scripted fake, so no endpoint is required.
"""

from __future__ import annotations

import pytest

from agentic_rag.agent.rewrite import (
    RewriteVerdict,
    check_consistency,
    looks_like_followup,
    rewrite_question,
)
from agentic_rag.llm.client import GenerateOutput


class FakeLLM:
    """Returns queued texts for ``generate`` and queued verdicts for the judge."""

    def __init__(self, texts: list[str], verdicts: list[RewriteVerdict | None] | None = None):
        self.texts = list(texts)
        self.verdicts = list(verdicts or [])
        self.prompts: list[str] = []
        self.judge_prompts: list[str] = []

    async def generate(self, messages, **_kwargs) -> GenerateOutput:
        self.prompts.append(messages[-1]["content"])
        if not self.texts:
            raise AssertionError("rewrite_question asked for more LLM calls than the test scripted")
        return GenerateOutput(text=self.texts.pop(0))

    async def generate_structured(self, messages, _schema, **_kwargs):
        self.judge_prompts.append(messages[-1]["content"])
        if not self.verdicts:
            return None
        return self.verdicts.pop(0)


def _clean(text: str = "who is the maiden name of the first lady") -> str:
    return text


# === C1 time anchors ===


def test_time_anchor_must_survive():
    violations = check_consistency(
        "as of August 1, 2024 who held the cup?", "who held the cup?"
    )
    assert any("2024" in v for v in violations)
    assert any("august" in v for v in violations)


def test_time_anchor_kept_is_clean():
    assert check_consistency(
        "as of August 1, 2024 who held the cup?",
        "As of August 1, 2024, who held the cup?",
    ) == []


def test_time_anchor_must_not_be_invented():
    violations = check_consistency("who held the cup", "who held the cup in 1998")
    assert any("invented" in v for v in violations)


# === C2 entity provenance ===


def test_invented_entity_rejected():
    """The REWRITE_PROMPT rule 4 trap: "a club from London" -> "Chelsea 2021"."""
    violations = check_consistency("a club from London won it", "Chelsea won it in 2021")
    assert any("chelsea" in v for v in violations)
    assert any("2021" in v for v in violations)


def test_entity_from_history_is_allowed():
    """Resolving a pronoun with a name from the history is the whole point."""
    assert check_consistency(
        "Where is it implemented?",
        "Where is the JWT auth implemented?",
        history="User: How does auth work? Assistant: It uses JWT tokens.",
    ) == []


def test_sentence_initial_capital_is_not_an_entity():
    assert check_consistency(
        "who is the first lady", "What is the maiden name of the first lady"
    ) == []


# === C3 anchor coverage ===


def test_meaning_bearing_term_swapped():
    violations = check_consistency(
        "who is the maiden name of the first lady",
        "What is the first name of the first lady?",
    )
    assert any("maiden" in v for v in violations)


def test_inflection_is_not_drift():
    assert check_consistency(
        "which clubs won the trophies", "which club won the trophy"
    ) == []


def test_full_paraphrase_is_flagged_for_the_judge():
    """Word-level checks cannot see through a total paraphrase.

    Coverage is 0%, so the deterministic layer flags it; in ``verify`` mode the
    judge is what decides. Documenting the boundary so nobody "fixes" it by
    loosening the check.
    """
    assert check_consistency(
        "when did the club last win the trophy",
        "what year did the team most recently win the championship",
    )


def test_chinese_word_order_flip_is_not_drift():
    assert check_consistency("誰是第一任總統的母親", "第一任總統的母親是誰") == []


def test_chinese_topic_drift_is_caught():
    assert check_consistency("第一任總統的母親是誰", "第一夫人是誰")


# === C4 known meaning swaps ===


@pytest.mark.parametrize(
    ("original", "rewritten", "swapped"),
    [
        ("which country holds the trophy", "which country hosted the tournament", "host"),
        ("who is the mother of the first lady", "what is her maiden name", "maiden"),
        ("who was the first lady", "who was the first woman", "woman"),
    ],
)
def test_known_drift_pairs(original, rewritten, swapped):
    violations = check_consistency(original, rewritten)
    assert any(swapped in v for v in violations), violations


def test_history_term_may_replace_a_pronoun():
    """"wife" -> "mother" is drift when the question said mother, but resolution
    when the question only said wife and the history said mother."""
    assert check_consistency(
        "who is his wife",
        "who is his mother",
        history="User: the president's wife. Assistant: Her mother was Harriet Lane.",
    ) == []


# === C5 degenerate output ===


def test_preamble_rejected():
    violations = check_consistency("who is the first lady", "Sure! Here you go: who is the first lady")
    assert any("preamble" in v for v in violations)


def test_length_blowup_rejected():
    violations = check_consistency("who is the first lady", "who is the first lady " + "blah " * 60)
    assert any("ballooned" in v for v in violations)


def test_empty_rewrite_reported():
    assert check_consistency("who is the first lady", "") == ["empty rewrite"]


def test_identical_rewrite_is_clean():
    assert check_consistency("who is the first lady", "who is the first lady") == []


# === C6 path-switch smuggling ===


def test_research_question_must_not_become_a_path_request():
    violations = check_consistency(
        "who is the first lady",
        "please change directory to the frames folder",
        current_path="/data/frames",
    )
    assert any("path-switch" in v for v in violations)


def test_path_question_may_stay_a_path_question():
    assert check_consistency(
        "list the files in the current path",
        "change directory to the current path and list the files",
        current_path="/data/frames",
    ) == []


# === follow-up anchoring ===


@pytest.mark.parametrize(
    "text", ["答案是什麼", "為什麼", "繼續", "ok", "and?", "what is the answer", "why"]
)
def test_followup_detection(text):
    assert looks_like_followup(text)


def test_new_question_is_not_a_followup():
    assert not looks_like_followup("who is the first lady")


def test_followup_must_carry_the_task_question():
    """Rule 5: "答案是什麼" must not become a brand-new research question."""
    drifted = check_consistency(
        "答案是什麼",
        "What is the capital of France?",
        task_question="who is the maiden name of the first lady",
    )
    assert drifted

    assert check_consistency(
        "答案是什麼",
        "Who is the maiden name of the first lady?",
        task_question="who is the maiden name of the first lady",
    ) == []


# === the async flow ===


@pytest.mark.asyncio
async def test_clean_rewrite_costs_one_call():
    llm = FakeLLM([_clean()])
    events: list[str] = []

    async def on_verify(msg: str) -> None:
        events.append(msg)

    result = await rewrite_question(
        "who is the maiden name of the first lady",
        llm=llm, verify_mode="verify", verify_retries=1, on_verify=on_verify,
    )

    assert result == _clean()
    assert len(llm.prompts) == 1
    assert llm.judge_prompts == []  # no violation, no judge call
    assert events == []


@pytest.mark.asyncio
async def test_drifted_rewrite_is_rejected_then_retried():
    llm = FakeLLM(["Chelsea won it in 2021", "a club from London won it"])

    result = await rewrite_question(
        "a club from London won it", llm=llm, verify_mode="heuristic", verify_retries=1
    )

    assert result == "a club from London won it"
    assert len(llm.prompts) == 2
    # the retry prompt must carry the rejection reasons back to the model
    assert "Chelsea" in llm.prompts[1]
    assert "rejected" in llm.prompts[1].lower()


@pytest.mark.asyncio
async def test_falls_back_to_original_when_every_attempt_drifts():
    llm = FakeLLM(["Chelsea won it in 2021", "Arsenal won it in 2005"])
    events: list[str] = []

    async def on_verify(msg: str) -> None:
        events.append(msg)

    result = await rewrite_question(
        "a club from London won it",
        llm=llm, verify_mode="heuristic", verify_retries=1, on_verify=on_verify,
    )

    assert result == "a club from London won it"
    assert len(llm.prompts) == 2
    assert any("using the original question" in e for e in events)


@pytest.mark.asyncio
async def test_judge_rescues_a_full_paraphrase():
    """Deterministic checks flag it, the judge confirms it is equivalent."""
    paraphrase = "what year did the team most recently win the championship"
    llm = FakeLLM([paraphrase], verdicts=[RewriteVerdict(same_intent=True, reason="same relation")])

    result = await rewrite_question(
        "when did the club last win the trophy", llm=llm, verify_mode="verify", verify_retries=1
    )

    assert result == paraphrase
    assert len(llm.prompts) == 1
    assert len(llm.judge_prompts) == 1


@pytest.mark.asyncio
async def test_judge_confirms_drift_then_retry():
    llm = FakeLLM(
        ["Chelsea won it in 2021", "a club from London won it"],
        verdicts=[RewriteVerdict(same_intent=False, reason="invented Chelsea")],
    )

    result = await rewrite_question(
        "a club from London won it", llm=llm, verify_mode="verify", verify_retries=1
    )

    assert result == "a club from London won it"
    assert len(llm.prompts) == 2
    assert len(llm.judge_prompts) == 1  # no judge on the final attempt


@pytest.mark.asyncio
async def test_judge_failure_falls_back_to_retry_not_crash():
    class BrokenJudge(FakeLLM):
        async def generate_structured(self, messages, _schema, **_kwargs):
            raise RuntimeError("endpoint down")

    llm = BrokenJudge(["Chelsea won it in 2021", "a club from London won it"])

    result = await rewrite_question(
        "a club from London won it", llm=llm, verify_mode="verify", verify_retries=1
    )

    assert result == "a club from London won it"


@pytest.mark.asyncio
async def test_verify_off_skips_checks_entirely():
    llm = FakeLLM(["Chelsea won it in 2021"])

    result = await rewrite_question(
        "a club from London won it", llm=llm, verify_mode="off", verify_retries=1
    )

    assert result == "Chelsea won it in 2021"
    assert len(llm.prompts) == 1


@pytest.mark.asyncio
async def test_zero_retries_falls_back_immediately():
    llm = FakeLLM(["Chelsea won it in 2021"])

    result = await rewrite_question(
        "a club from London won it", llm=llm, verify_mode="heuristic", verify_retries=0
    )

    assert result == "a club from London won it"
    assert len(llm.prompts) == 1


@pytest.mark.asyncio
async def test_empty_model_output_falls_back_to_the_question():
    llm = FakeLLM([""])

    result = await rewrite_question(
        "who is the first lady", llm=llm, verify_mode="verify", verify_retries=1
    )

    assert result == "who is the first lady"
    assert len(llm.prompts) == 1  # identical -> no violation, no retry


# === default wiring ===


@pytest.mark.asyncio
async def test_missing_settings_come_from_the_resolved_spec(monkeypatch):
    """A direct rewrite_question() call (no explicit args) follows GraphSpec/env."""
    from agentic_rag.agent import graph_spec
    from agentic_rag.agent.rewrite import _resolve_verify_config

    monkeypatch.setattr(
        graph_spec,
        "resolve_spec",
        lambda: graph_spec.GraphSpec(rewrite_verify="heuristic", rewrite_verify_retries=3),
    )

    assert _resolve_verify_config(None, None) == ("heuristic", 3)
    # explicit arguments still win over the spec
    assert _resolve_verify_config("off", 0) == ("off", 0)
    assert _resolve_verify_config("off", None) == ("off", 3)

