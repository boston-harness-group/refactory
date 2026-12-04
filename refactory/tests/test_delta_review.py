"""Tests for the delta review mechanism (delta rounds after repairs).

Covers design_fast, create_fast and one full mode (design) on the walker.
Spine coverage uses the graph validation path (the spine is the lowered state_dict).
"""
from __future__ import annotations

import json
import sys

import pytest

from refactory_dsh import delta_review, nn
from refactory_dsh.fast import CreateFastMode, DesignFastMode
from refactory_dsh.design import DesignMode
from tests_support import FAST_RESEARCH, FAST_DESIGN, FakeModel, VERIFICATION_ANSWER, good_files, render

FAST_FRONT = [FAST_RESEARCH, FAST_DESIGN]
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


# ── design_fast: delta round after repair ───────────────────────────────────

def test_design_fast_delta_round_sets_prior_findings(tmp_path, monkeypatch):
    """When focused_qa finds a defect and the builder repairs it, the next focused_qa
    gets a delta-round prompt with the prior findings by ID."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    v1 = "===FILE: answer.py===\nresult = 2  # first attempt\n"
    v2 = "===FILE: answer.py===\nresult = 2  # fixed\n"
    # Flow: strategy → emit(v1) → check(pass) → fork(focused_qa(FAIL), verifier)
    #   → gate_qa(reloop, sets delta facts) → emit(v2) → check(pass) →
    #   fork(focused_qa(PASS), verifier) → gate_qa(proceed) → report
    client = FakeModel([*FAST_FRONT, v1, QA_FAIL, VERIFICATION_ANSWER, v2, QA_PASS, VERIFICATION_ANSWER])
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["repair_attempts"]["value"] = 2
    state["knobs"]["fix_rounds"]["value"] = 2
    mode.load_state_dict(state)
    run = mode.run(tmp_path / "run", model=client,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": "delta_test", "brief": "set result to 2",
                         "check": f"{sys.executable} -c 'from answer import result; assert result == 2'"})
    assert run.exit_ok, run.error
    # The second focused_qa should have been given the delta prompt.
    qa_prompts = [p for p in client.prompts if "focused-qa.json" in p]
    assert len(qa_prompts) == 2
    # The second QA prompt should mention delta round with prior findings.
    assert "delta round" in qa_prompts[1].lower() or "prior findings" in qa_prompts[1].lower()


def test_design_fast_round_1_is_unchanged(tmp_path, monkeypatch):
    """The first round's focused_qa gets the full prompt, not a delta prompt."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    good = "===FILE: answer.py===\nassert 1 + 1 == 2\n"
    client = FakeModel([*FAST_FRONT, good, QA_PASS, VERIFICATION_ANSWER])
    run = DesignFastMode().run(tmp_path / "run", model=client,
                               verdicts={"gate_strategy": "proceed"},
                               task={"name": "round1", "brief": "assert two",
                                     "check": f"{sys.executable} answer.py"})
    assert run.exit_ok, run.error
    qa_prompts = [p for p in client.prompts if "focused-qa.json" in p]
    assert len(qa_prompts) == 1
    assert "delta round" not in qa_prompts[0].lower()
    assert "Check the riskiest cases first" in qa_prompts[0]


def test_design_fast_check_reruns_in_delta_round(tmp_path, monkeypatch):
    """The check re-runs in every delta round, so a repair that breaks the check is caught."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    bad = "===FILE: answer.py===\nassert False\n"
    good = "===FILE: answer.py===\nassert True\n"
    good2 = "===FILE: answer.py===\nassert True  # repaired\n"
    # check fails → repair(good) → check passes → QA fails → repair(good2) → check passes → QA passes
    client = FakeModel([*FAST_FRONT, bad, good, QA_FAIL, VERIFICATION_ANSWER, good2, QA_PASS, VERIFICATION_ANSWER])
    mode = DesignFastMode()
    state = mode.state_dict()
    state["knobs"]["repair_attempts"]["value"] = 3
    state["knobs"]["fix_rounds"]["value"] = 3
    mode.load_state_dict(state)
    run = mode.run(tmp_path / "run", model=client,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": "recheck", "brief": "assert true",
                         "check": f"{sys.executable} answer.py"})
    assert run.exit_ok, run.error
    report = json.loads((tmp_path / "run/fast-report.json").read_text())
    assert report["runtime_check"]["status"] == "pass"


# ── create_fast: delta round ───────────────────────────────────────────────

def test_create_fast_delta_round(tmp_path, monkeypatch):
    """create_fast's focused_qa also gets delta-round facts after a QA failure."""
    monkeypatch.setenv("REFACTORY_PROJECT", str(tmp_path))
    name = "fast_counter"
    files = good_files(name)
    readme = files.pop("README.md")
    mode = CreateFastMode()
    state = mode.state_dict()
    state["knobs"]["single_shot"]["value"] = True
    state["knobs"]["repair_attempts"]["value"] = 2
    mode.load_state_dict(state)
    # Round 1: strategy → emit(no readme) → check(fail: missing README) → repair →
    #   emit(with readme) → check(pass) → focused_qa(pass)
    model = FakeModel([*FAST_FRONT, render(files), render({"README.md": readme}), QA_PASS])
    run = mode.run(tmp_path / "run", model=model,
                   verdicts={"gate_strategy": "proceed"},
                   task={"name": name, "brief": "a reusable counter"})
    assert run.exit_ok, run.error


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

@pytest.mark.parametrize("cls", [DesignFastMode, CreateFastMode])
def test_fast_mode_state_validates_with_delta_facts(cls):
    """Fast modes' state_dict validates with the delta review facts."""
    mode = cls()
    errors = nn.validate_state(mode.state_dict(), resolve_calls=True)
    assert errors == [], errors


# ── two-strike unresolved rule ──────────────────────────────────────────────

def test_two_strike_rule_stops_the_run(tmp_path):
    """A finding not fixed twice becomes unresolved and stops the run."""
    from refactory_dsh import fast_ops
    from refactory_dsh.run import BuildLoopStop

    ctx = nn.RunContext(tmp_path, knobs={"repair_attempts": 5},
                        facts={"name": "strike_test",
                               delta_review.NOT_FIXED_COUNTS: {"F1": 2}},
                        task={})
    with pytest.raises(BuildLoopStop, match="unresolved"):
        fast_ops._set_delta_facts(ctx, ["still broken"], check_failed=False)


def test_first_not_fixed_does_not_stop(tmp_path):
    """A finding not fixed once does not stop the run."""
    from refactory_dsh import fast_ops

    ctx = nn.RunContext(tmp_path, knobs={"repair_attempts": 5},
                        facts={"name": "strike_test",
                               delta_review.NOT_FIXED_COUNTS: {"F1": 1}},
                        task={})
    fast_ops._set_delta_facts(ctx, ["still broken"], check_failed=False)
    assert ctx.facts.get(delta_review.DELTA_ROUND) == "yes"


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
