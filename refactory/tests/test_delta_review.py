"""Tests for the delta review mechanism (delta rounds after repairs).

Covers design and other full modes on the walker.
Spine coverage uses the graph validation path (the spine is the lowered state_dict).
"""
from __future__ import annotations

import json
import sys

import pytest

from refactory_dsh import delta_review, nn
from refactory_dsh.design import DesignMode

QA_PASS = json.dumps({
    "status": "pass",
    "checks": [{"name": "requested behavior", "command": "source inspection",
                "status": "pass", "evidence": "the implementation returns the requested literal"}],
    "findings": [], "not_run": []})
QA_FAIL = json.dumps({
    "status": "fail",
    "checks": [{"name": "requested behavior", "command": "source inspection",
                "status": "fail", "evidence": "wrong output"}],
    "findings": ["answer.py: returns 3 instead of 2"],
    "not_run": []})


# ── unit tests for delta_review module ──────────────────────────────────────

def test_delta_facts_sets_round_marker_and_findings():
    findings = [{"id": "F1", "source": "focused_qa", "text": "wrong answer"}]
    facts = delta_review.delta_facts(findings)
    assert facts[delta_review.DELTA_ROUND] == "yes"
    assert facts[delta_review.DELTA_FINDINGS] == findings
    assert facts[delta_review.NOT_FIXED_COUNTS] == {}


def test_cleared_clears_all_delta_facts():
    cleared = delta_review.cleared()
    assert cleared[delta_review.DELTA_ROUND] == ""
    assert cleared[delta_review.DELTA_FINDINGS] == ""
    assert cleared[delta_review.NOT_FIXED_COUNTS] == ""


def test_is_unresolved_after_two_strikes():
    counts = {"F1": 1}
    assert not delta_review.is_unresolved("F1", counts)
    counts["F1"] = 2
    assert delta_review.is_unresolved("F1", counts)


def test_classify_delta_response_tracks_fixed_not_fixed_rebutted():
    findings = [{"id": "F1", "source": "qa", "text": "bug 1"},
                {"id": "F2", "source": "qa", "text": "bug 2"},
                {"id": "F3", "source": "qa", "text": "bug 3"}]
    response = {
        "prior_findings": [
            {"finding_id": "F1", "status": "fixed", "evidence": "runs correctly now"},
            {"finding_id": "F2", "status": "not_fixed", "evidence": "still broken"},
            {"finding_id": "F3", "status": "rebutted", "evidence": "correct by design"}],
        "new_findings": []}
    result = delta_review.classify_delta_response(findings, response, {})
    assert result["fixed"] == ["F1"]
    assert result["not_fixed"] == ["F2"]
    assert result["rebutted"] == ["F3"]
    assert result["unresolved"] == []
    assert result["updated_counts"]["F2"] == 1


def test_classify_delta_response_unresolved_on_second_not_fixed():
    response = {
        "prior_findings": [
            {"finding_id": "F1", "status": "not_fixed", "evidence": "still broken"}],
        "new_findings": []}
    result = delta_review.classify_delta_response([], response, {"F1": 1})
    assert result["unresolved"] == ["F1"]
    assert result["not_fixed"] == []
    assert result["updated_counts"]["F1"] == 2


def test_format_prior_findings_produces_id_lines():
    findings = [{"id": "R1", "source": "code_reviewer", "text": "off-by-one"},
                {"id": "Q1", "source": "qa_director", "text": "crash on empty"}]
    text = delta_review.format_prior_findings(findings)
    assert "R1 (code_reviewer): off-by-one" in text
    assert "Q1 (qa_director): crash on empty" in text


def test_delta_reviewer_prompt_wraps_with_conditional():
    full = "Review the code carefully."
    wrapped = delta_review.delta_reviewer_prompt(full, "focused-qa.json")
    assert "{% if delta_findings_text %}" in wrapped
    assert "{% else %}" in wrapped
    assert "Check the riskiest cases first" in wrapped
    assert "prior findings to re-check" in wrapped
    assert "only on lines the repair changed" in wrapped


def test_delta_reviewer_prompt_full_wraps_with_conditional():
    full = "{% if fix_round %}fix prompt{% else %}full review{% endif %}"
    wrapped = delta_review.delta_reviewer_prompt_full("code_reviewer", full, "reviews/code-review.md")
    assert "{% if delta_findings_text %}" in wrapped
    assert "delta round: re-review only your prior findings" in wrapped.lower()
    assert "Check the riskiest cases first" in wrapped


# ── full mode (design): delta facts on the graph ────────────────────────────

def test_full_mode_graph_has_delta_facts_in_gate_produces():
    """The full-mode gate_judges and gate_check nodes produce delta facts."""
    mode = DesignMode()
    graph = mode.build()
    for fact in delta_review.FACTS:
        assert fact in graph.nodes["gate_judges"].produces, f"gate_judges missing {fact}"
        assert fact in graph.nodes["gate_check"].produces, f"gate_check missing {fact}"


def test_full_mode_reviewers_have_delta_prompt():
    """Full-mode code_reviewer and qa_director prompts include the delta conditional."""
    mode = DesignMode()
    graph = mode.build()
    for name in ("code_reviewer", "qa_director"):
        prompt = graph.nodes[name].prompt_template
        assert "{% if delta_findings_text %}" in prompt, f"{name} missing delta conditional"
        assert "Check the riskiest cases first" in prompt, f"{name} missing riskiest-first"


def test_full_mode_state_dict_validates_with_delta_facts():
    """The lowered state_dict (what the spine reads) validates with the delta facts."""
    mode = DesignMode()
    errors = nn.validate_state(mode.state_dict(), resolve_calls=True)
    assert errors == [], errors


# ── spine coverage: delta facts validate in state_dict ──────────────────────



# ── delta overwatch ──────────────────────────────────────────────────────────

def test_format_prior_overwatch_includes_corrections_and_must_fix():
    """The prior-overwatch summary carries the corrections, must-fix items, and dismissed
    findings from the last verdict, so the delta overwatch knows what was settled."""
    from refactory_dsh import judges

    j = judges.Judgment(
        verdict="redo",
        must_fix=({"finding_id": "R1", "source": "code_reviewer", "where": "foo.py:10",
                   "what": "bug", "why": "breaks", "kind": "defect", "severity": "high",
                   "breaks": "none"},),
        corrections=({"id": "ledger-1", "met": True, "evidence": "test passes"},
                     {"id": "ledger-2", "met": False, "evidence": "not in diff"}),
        dismissed=({"finding_id": "Q1", "source": "qa", "finding": "minor",
                    "why": "not real", "rerun": "pytest", "probe": "",
                    "conflicts_with": "", "not_a_finding": ""},),
    )
    text = delta_review.format_prior_overwatch(j)
    assert "Prior verdict: redo" in text
    assert "ledger-1: met" in text
    assert "ledger-2: NOT met" in text
    assert "foo.py:10: bug" in text
    assert "Q1: minor" in text
    assert "re-ran: pytest" in text


def test_format_prior_overwatch_none_returns_placeholder():
    assert delta_review.format_prior_overwatch(None) == "(no prior overwatch verdict)"


def test_delta_overwatch_facts_set_and_clear():
    facts = delta_review.delta_overwatch_facts("prior text")
    assert facts[delta_review.DELTA_OVERWATCH] == "yes"
    assert facts[delta_review.DELTA_OVERWATCH_PRIOR] == "prior text"

    cleared = delta_review.cleared_overwatch()
    assert cleared[delta_review.DELTA_OVERWATCH] == ""
    assert cleared[delta_review.DELTA_OVERWATCH_PRIOR] == ""


def test_delta_overwatch_prompt_is_markedly_smaller():
    """The delta head is strictly smaller than the full head — the delta overwatch reads
    less context because it carries the prior verdict's accounting forward."""
    from refactory_dsh.build_loop import _OVERWATCH_DELTA_HEAD, _OVERWATCH_FULL_HEAD

    assert len(_OVERWATCH_DELTA_HEAD) < len(_OVERWATCH_FULL_HEAD)
    # The delta head is at most half the full head (it drops the brief, the full QA
    # read instructions, acceptance verification, and the correction audit explanation).
    assert len(_OVERWATCH_DELTA_HEAD) < len(_OVERWATCH_FULL_HEAD) * 0.5


def test_full_mode_graph_has_delta_overwatch_facts_in_produces():
    """The full-mode synthesize_qa and gate_judges produce the delta-overwatch facts."""
    mode = DesignMode()
    graph = mode.build()
    for fact in delta_review.OVERWATCH_FACTS:
        assert fact in graph.nodes["synthesize_qa"].produces, \
            f"synthesize_qa missing {fact}"
        assert fact in graph.nodes["gate_judges"].produces, \
            f"gate_judges missing {fact}"


def test_overwatch_prompt_has_delta_conditional():
    """The overwatch prompt template has the delta conditional."""
    mode = DesignMode()
    graph = mode.build()
    prompt = graph.nodes["overwatch"].prompt_template
    assert "{% if delta_overwatch %}" in prompt
    assert "Delta overwatch" in prompt
    assert "Your prior verdict" in prompt


def test_capture_prior_overwatch_reads_verdict_before_set_aside(tmp_path):
    """synthesize_qa captures the prior overwatch verdict before setting it aside, and a
    round-2 send-back sets the delta_overwatch fact from it."""
    from refactory_dsh import design_ops, judges

    # Write a prior overwatch verdict.
    verdict = json.dumps({
        "verdict": "redo",
        "must_fix": [{"finding_id": "R1", "source": "cr", "where": "a.py:1",
                      "what": "bug", "why": "bad", "kind": "defect",
                      "severity": "high", "breaks": "none"}],
        "follow_ups": [],
        "corrections": [{"id": "ledger-1", "met": True, "evidence": "ok"}],
        "dismissed": [],
    })
    (tmp_path / judges.OVERWATCH_VERDICT).write_text(verdict)
    # Minimal context for _capture_prior_overwatch.
    ctx = nn.RunContext(tmp_path, facts={}, task={})
    design_ops._capture_prior_overwatch(ctx)
    prior = ctx.facts.get(delta_review.DELTA_OVERWATCH_PRIOR)
    assert prior, "delta_overwatch_prior must be set"
    assert "ledger-1: met" in prior
    assert "a.py:1: bug" in prior


def test_round_2_overwatch_still_sends_back_open_finding(tmp_path, monkeypatch):
    """A finding that was open in round 1 and is still unaddressed on round 2 still
    sends back, even when the overwatch runs as a delta."""
    from refactory_dsh import design_ops, judges
    from refactory_dsh.design_ops import FINDINGS_FILE

    # Simulate gate_judges on round 2: prior verdict exists, findings from round 1
    # are still open.
    blocking = [{"finding_id": "R1", "source": "cr", "where": "a.py:1",
                 "what": "unaddressed bug", "why": "bad", "kind": "defect",
                 "severity": "high", "breaks": "none"}]
    findings = [{"id": "R1", "source": "cr", "text": "unaddressed bug"}]
    findings_path = tmp_path / FINDINGS_FILE
    findings_path.parent.mkdir(parents=True, exist_ok=True)
    findings_path.write_text(json.dumps(findings))
    ctx = nn.RunContext(tmp_path, facts={
        delta_review.DELTA_OVERWATCH_PRIOR: "Prior verdict: redo\n## Prior must-fix items\n- bug",
    }, task={})
    design_ops._set_delta_facts_full(ctx, blocking)
    # The delta overwatch fact must be set (round 2+).
    assert ctx.facts.get(delta_review.DELTA_OVERWATCH) == "yes"
    assert "Prior verdict: redo" in ctx.facts.get(delta_review.DELTA_OVERWATCH_PRIOR, "")
    # The reviewer delta facts (findings for re-review) must include the finding.
    delta_findings = ctx.facts.get(delta_review.DELTA_FINDINGS)
    assert any(f.get("id") == "R1" for f in delta_findings), \
        "the unaddressed finding R1 must be in delta_findings for send-back"


def test_proceed_clears_delta_overwatch_facts(tmp_path):
    """When gate_judges proceeds, delta_overwatch facts are cleared."""
    ctx = nn.RunContext(tmp_path, facts={
        delta_review.DELTA_OVERWATCH: "yes",
        delta_review.DELTA_OVERWATCH_PRIOR: "Prior verdict: pass",
    }, task={})
    from refactory_dsh import design_ops
    design_ops._clear_delta_facts_full(ctx)
    assert ctx.facts.get(delta_review.DELTA_OVERWATCH) == ""
    assert ctx.facts.get(delta_review.DELTA_OVERWATCH_PRIOR) == ""


def test_full_mode_state_dict_validates_with_delta_overwatch_facts():
    """The lowered state_dict (what the spine reads) validates with the delta-overwatch
    facts alongside the existing delta-review facts."""
    from refactory_dsh.create import CreateMode

    for cls in (DesignMode, CreateMode):
        mode = cls()
        errors = nn.validate_state(mode.state_dict(), resolve_calls=True)
        assert errors == [], f"{cls.__name__}: {errors}"
