"""Bind quality rules: prompt-only rules made into code checks.

Each behavioural test fails on 2ff6f560fb (the base) and passes after.
"""
from __future__ import annotations

import json
from pathlib import Path

from refactory_dsh import design_ops, judges, nn
from refactory_dsh.authoring_evidence import AUDIT
from refactory_dsh.invocations import EVIDENCE
from tests_support import overwatch_judgment


# ── item 1: audit fail rows wired into gate_judges ──────────────────────

def test_audit_fail_row_sends_back_at_gate_judges(tmp_path):
    """A status=fail row in the judge's evidence map → gate_judges returns
    reloop with the fail reason in its send-back.

    On 2ff6f560fb, gate_judges does not read the audit at all.
    """
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass", corrections=[
                       {"id": "ask-1", "met": True, "evidence": "test_parser.py:12"}]))
    ctx.write_json(EVIDENCE, {
        "requirements": [{"id": "ask-1", "text": "build the parser", "kind": "ask"}],
        "identity": {"root": str(tmp_path)},
    })
    ctx.write_json(AUDIT, {
        "requirements": [{
            "id": "ask-1", "status": "fail",
            "requirement": "build the parser",
            "reason": "no implementation evidence",
        }],
    })
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop", f"expected reloop, got {verdict}"
    assert "required evidence is failed" in verdict.reason


def test_audit_unverified_row_does_not_block(tmp_path):
    """An unverified row stays a follow-up — it must NOT send the change
    back through gate_judges (guard).
    """
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass", corrections=[
                       {"id": "ask-1", "met": True, "evidence": "test_parser.py:12"}]))
    ctx.write_json(EVIDENCE, {
        "requirements": [{"id": "ask-1", "text": "build the parser", "kind": "ask"}],
        "identity": {"root": str(tmp_path)},
    })
    ctx.write_json(AUDIT, {
        "requirements": [{
            "id": "ask-1", "status": "unverified",
            "requirement": "build the parser",
            "reason": "nothing ran this",
        }],
    })
    verdict = design_ops.gate_judges(ctx)
    assert verdict != "reloop" or "required evidence is failed" not in verdict.reason


def test_audit_fail_does_not_block_without_overwatch_verdict(tmp_path):
    """When the overwatch verdict is unreadable (ow is None), the audit
    fail rows must not block: the gate sends the builder back to fix the
    verdict, not for audit failures it cannot act on (guard).
    """
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_json(AUDIT, {
        "requirements": [{
            "id": "ask-1", "status": "fail",
            "requirement": "build the parser",
            "reason": "no implementation evidence",
        }],
    })
    verdict = design_ops.gate_judges(ctx)
    assert "required evidence is failed" not in str(getattr(verdict, "reason", ""))


# ── item 2: receipt findings cannot be dismissed ─────────────────────────

def test_live_run_finding_cannot_be_dismissed_as_not_a_finding():
    """An L* finding dismissed with not_a_finding is still unaccounted.

    On 2ff6f560fb, any finding could be dismissed with not_a_finding + rerun.
    """
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "L1", "source": "qa_director",
                    "finding": "live run failed", "why": "flaky test",
                    "not_a_finding": True,
                    "rerun": "re-ran: passed this time"},),
    )
    assert judges.unaccounted(judgment, ["L1"]) == ["L1"]


def test_regular_finding_can_still_be_dismissed():
    """A regular R* finding can be dismissed (guard)."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "R1", "source": "code_reviewer",
                    "finding": "quotes the format example",
                    "why": "not a real finding",
                    "not_a_finding": True,
                    "rerun": "re-ran pytest: all pass"},),
    )
    assert judges.unaccounted(judgment, ["R1"]) == []


# ── item 4: NOT_VERIFIED regex matches underscore and hyphen forms ───────

def test_not_verified_underscore_is_a_verdict_finding():
    """NOT_VERIFIED (underscore) must be caught by verdict_findings.

    On 2ff6f560fb, the regex only matches whitespace.
    """
    text = "## Review\n- some_feature NOT_VERIFIED: no probe ran it\n"
    found = design_ops.verdict_findings(text)
    assert any("NOT_VERIFIED" in f or "NOT VERIFIED" in f for f in found)


def test_not_met_underscore_is_a_verdict_finding():
    """NOT_MET with an underscore must also be caught."""
    text = "## Review\n- edge_case_handling NOT_MET: returns wrong value\n"
    assert len(design_ops.verdict_findings(text)) >= 1


def test_not_met_space_still_works():
    """NOT MET with a space must still be caught (guard)."""
    text = "## Review\n- edge_case_handling NOT MET: returns wrong value\n"
    assert len(design_ops.verdict_findings(text)) >= 1


def test_not_verified_hyphen_is_a_verdict_finding():
    """NOT-VERIFIED (hyphen) must be caught.

    On 2ff6f560fb, the regex only matches whitespace.
    """
    text = "## Review\n- some_feature NOT-VERIFIED: no probe ran it\n"
    assert len(design_ops.verdict_findings(text)) >= 1


# ── item 5: met:true with empty evidence counts as not judged ────────────

def test_met_true_empty_evidence_is_unjudged():
    """met:true with empty evidence → unjudged.

    On 2ff6f560fb, met:true with empty evidence stays met.
    """
    verdict_json = json.dumps({
        "verdict": "pass", "must_fix": [], "follow_ups": [],
        "corrections": [
            {"id": "ledger-5", "met": True, "evidence": ""},
        ],
        "dismissed": [],
    })
    parsed = judges.parse(verdict_json, judges.OVERWATCH_VERDICTS,
                          name=judges.OVERWATCH_VERDICT)
    assert parsed.unjudged
    assert any(item["id"] == "ledger-5" for item in parsed.unjudged)


def test_met_true_with_evidence_is_met():
    """met:true with actual evidence stays met (guard)."""
    verdict_json = json.dumps({
        "verdict": "pass", "must_fix": [], "follow_ups": [],
        "corrections": [
            {"id": "ledger-5", "met": True, "evidence": "test_ledger.py:42"},
        ],
        "dismissed": [],
    })
    parsed = judges.parse(verdict_json, judges.OVERWATCH_VERDICTS,
                          name=judges.OVERWATCH_VERDICT)
    assert not parsed.unjudged


# ── item 6: deleted uncheckable prompt text ──────────────────────────────

def test_overwatch_full_prompt_no_run_requirements_instruction(tmp_path):
    """The 'Run the 2-3 most critical requirements yourself' instruction is
    gone — a judge that passes without running anything produces the same
    gate output on base and after.

    On 2ff6f560fb, the overwatch full prompt contains this instruction.
    """
    from refactory_dsh.build_loop import _OVERWATCH_FULL_HEAD
    assert "2–3 most critical" not in _OVERWATCH_FULL_HEAD
    assert "2-3 most critical" not in _OVERWATCH_FULL_HEAD


def test_acceptance_baseline_no_say_so_instruction():
    """The 'say so in your summary' instruction is gone.

    On 2ff6f560fb, ACCEPTANCE_BASELINE contains this instruction.
    """
    from refactory_dsh.build_loop import ACCEPTANCE_BASELINE
    assert "say so in your summary" not in ACCEPTANCE_BASELINE


def test_delta_overwatch_no_changed_lines_restriction():
    """The 'only on lines the repair changed' restriction is gone.

    On 2ff6f560fb, the delta overwatch prompt restricts new findings.
    """
    from refactory_dsh.build_loop import _OVERWATCH_DELTA_HEAD
    assert "only on lines the repair changed" not in _OVERWATCH_DELTA_HEAD


def test_overwatch_full_prompt_no_not_re_run_instruction():
    """The 'mark each not_re_run' wording is gone.

    On 2ff6f560fb, the overwatch full prompt contains this instruction.
    """
    from refactory_dsh.build_loop import _OVERWATCH_FULL_HEAD
    assert "not_re_run" not in _OVERWATCH_FULL_HEAD


# ── item 7: failing smoke items are findings ─────────────────────────────

def _smoke_ctx(tmp_path, smoke_payload, *, item_records=None):
    """A RunContext with smoke.json (and optionally item_records.json)."""
    ctx = nn.RunContext(tmp_path, facts={})
    smoke_dir = tmp_path / "smoke" / "run1"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_payload.setdefault("workdir", str(smoke_dir))
    ctx.write_json("smoke.json", smoke_payload)
    if item_records is not None:
        (smoke_dir / "item_records.json").write_text(json.dumps(item_records))
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    return ctx


def test_failed_smoke_item_is_a_finding(tmp_path):
    """A smoke that passed with one item below full → S* findings.

    On the base, _smoke_findings does not exist.
    """
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.333, "mode": "pkg/tool"},
                     item_records=[
                         {"id": "item-0", "passed": True, "score": 1.0},
                         {"id": "item-1", "passed": False, "score": 0.0},
                         {"id": "item-2", "passed": False, "score": 0.0},
                     ])
    findings = design_ops.design_findings(ctx)
    smoke_ids = [f["id"] for f in findings if f["source"] == "smoke"]
    assert smoke_ids == ["S1", "S2"]


def test_smoke_finding_sent_back_when_judge_passes_in_silence(tmp_path):
    """Judge passes without accounting for S* → reloop.

    On the base, no S* finding is generated.
    """
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.5, "mode": "pkg/tool"},
                     item_records=[
                         {"id": "item-0", "passed": True, "score": 1.0},
                         {"id": "item-1", "passed": False, "score": 0.0},
                     ])
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass"))
    ctx.write_json(design_ops.FINDINGS_FILE, design_ops.design_findings(ctx))
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"


def test_smoke_finding_cannot_be_dismissed_as_not_a_finding():
    """S* dismissed with not_a_finding is still unaccounted.

    On the base, S* is not in receipt_ids.
    """
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "S1", "source": "smoke",
                    "finding": "smoke item failed", "why": "stochastic",
                    "not_a_finding": True,
                    "rerun": "re-ran: passed this time"},),
    )
    assert judges.unaccounted(judgment, ["S1"]) == ["S1"]


def test_smoke_finding_can_be_demoted():
    """S* kept as a non-blocking must_fix (demotion) IS accounted for —
    it goes to Known Issues, visible but not sent back.

    On the base, S* findings don't exist.
    """
    judgment = judges.Judgment(
        verdict="pass",
        must_fix=({"finding_id": "S1", "source": "smoke",
                   "where": "smoke.json", "what": "item ex2 scored 0",
                   "why": "model accuracy", "kind": "style",
                   "severity": "low", "breaks": "none"},),
    )
    assert judges.unaccounted(judgment, ["S1"]) == []


def test_smoke_ok_false_has_no_findings(tmp_path):
    """A smoke that failed entirely (ok=False) has no S* findings — the
    build loop already handles that failure (guard)."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": False, "score": None, "mode": "pkg/tool"})
    assert design_ops._smoke_findings(ctx) == []


def test_smoke_full_score_has_no_findings(tmp_path):
    """A smoke that scored 1.0 has no S* findings (guard)."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 1.0, "mode": "pkg/tool"},
                     item_records=[{"id": "ex0", "score": 1.0}])
    assert design_ops._smoke_findings(ctx) == []


def test_smoke_incident_excluded_items_are_not_findings(tmp_path):
    """An item in incident_reruns.excluded (harness incident) is skipped.

    On the base, _smoke_findings does not exist.
    """
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.667, "mode": "pkg/tool",
                      "incident_reruns": {"excluded": ["ex2"]}},
                     item_records=[
                         {"id": "ex0", "score": 1.0},
                         {"id": "ex1", "score": 1.0},
                         {"id": "ex2", "score": 0.0,
                          "error_kind": "harness_incident",
                          "error_text": "provider 529 overloaded"},
                     ])
    assert design_ops._smoke_findings(ctx) == []


def test_smoke_errored_item_unreachable_in_production(tmp_path):
    """An item with error_text causes run_smoke to set ok=False, so _smoke_findings
    returns [] — crashes are handled by the existing smoke-failure path."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": False, "score": None, "mode": "pkg/tool"},
                     item_records=[
                         {"id": "ex0", "score": 1.0},
                         {"id": "ex1", "score": None,
                          "error_text": "ValueError: unexpected output format"},
                     ])
    assert design_ops._smoke_findings(ctx) == []


def test_an_errored_smoke_item_cannot_be_demoted():
    """E* (the package raised) kept as a non-blocking must_fix is still unaccounted:
    a crash goes back, it is never only a known issue."""
    judgment = judges.Judgment(
        verdict="pass",
        must_fix=({"finding_id": "E1", "source": "smoke", "where": "smoke.json",
                   "what": "item ex1 raised ValueError", "why": "flaky", "kind": "test",
                   "severity": "low", "breaks": "none"},),
    )
    assert judges.unaccounted(judgment, ["E1"]) == ["E1"]


def test_a_harness_incident_or_timeout_is_not_the_packages_finding(tmp_path):
    """Records the harness marks as its own failure are skipped even when the rerun
    did not exclude them."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.333, "mode": "pkg/tool"},
                     item_records=[
                         {"id": "ex0", "score": 1.0},
                         {"id": "ex1", "score": 0.0, "error_kind": "harness_incident",
                          "error_text": "provider 529 overloaded"},
                         {"id": "ex2", "score": 0.0, "error_kind": "timeout",
                          "error_text": "model call timed out"},
                     ])
    assert design_ops._smoke_findings(ctx) == []


def test_corrupt_smoke_records_give_a_finding(tmp_path):
    """A low smoke score with corrupt per-item records is one finding."""
    ctx = _smoke_ctx(tmp_path, {"ok": True, "score": 0.0, "mode": "pkg/tool"})
    (Path(ctx.read_json("smoke.json", {})["workdir"]) / "item_records.json").write_text("{not json")
    assert [f["id"] for f in design_ops._smoke_findings(ctx)] == ["S1"]


def test_missing_smoke_records_no_finding(tmp_path):
    """A missing item_records.json (no Task-bound data node) is not a finding."""
    ctx = _smoke_ctx(tmp_path, {"ok": True, "score": 0.0, "mode": "pkg/tool"})
    assert design_ops._smoke_findings(ctx) == []


def test_smoke_score_none_item_not_counted(tmp_path):
    """A record with score=None (ungraded) is not a finding (guard)."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.5, "mode": "pkg/tool"},
                     item_records=[
                         {"id": "ex0", "score": 1.0},
                         {"id": "ex1", "score": None},
                     ])
    assert design_ops._smoke_findings(ctx) == []


def test_unscored_mode_has_no_smoke_findings(tmp_path):
    """An unscored mode (scored=False) with a placeholder score of 0.0 has no S* findings.

    On the base, _smoke_findings would fire S1 for this case because scored is not checked."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.0, "scored": False, "mode": "pkg/repo_change"})
    assert design_ops._smoke_findings(ctx) == []


def test_missing_steps_timeout_is_not_a_finding(tmp_path):
    """A record with a missing_steps cause of timeout is filtered by harness_timeout(),
    not just by error_kind == 'timeout'.

    On the base, the inline error_kind check misses this case."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.5, "mode": "pkg/tool"},
                     item_records=[
                         {"id": "ex0", "score": 1.0},
                         {"id": "ex1", "score": 0.0,
                          "missing_steps": {"step_x": {"cause": "timeout"}}},
                     ])
    assert design_ops._smoke_findings(ctx) == []


def test_reread_prompt_includes_dismissal_route(tmp_path):
    """The reread prompt tells the judge it may set aside non-receipt findings, and names
    receipt findings as must_fix-only.

    On the base, the prompt says only 'in a must_fix item' for all findings."""
    ctx = _smoke_ctx(tmp_path,
                     {"ok": True, "score": 0.5, "mode": "pkg/tool"},
                     item_records=[
                         {"id": "item-0", "passed": True, "score": 1.0},
                         {"id": "item-1", "passed": False, "score": 0.0},
                     ])
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass"))
    ctx.write_json(design_ops.FINDINGS_FILE, design_ops.design_findings(ctx))
    design_ops.read_overwatch(ctx)
    prompt_text = str(ctx.facts.get("overwatch_reread") or "")
    assert "set it aside" in prompt_text or "dismissed" in prompt_text
    assert "S1" in prompt_text
