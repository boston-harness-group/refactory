"""Bind quality rules: prompt-only rules made into code checks.

Each test covers one item and fails on 2ff6f560fb (the base).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import delta_review, design_ops, judges, nn
from refactory_dsh.authoring_evidence import AUDIT
from refactory_dsh.invocations import EVIDENCE
from tests_support import overwatch_judgment


# ── item 1: audit_problems wired into gate_judges ─────────────────────────

def test_audit_fail_row_blocks_at_gate_judges(tmp_path):
    """A fail row in the judge's evidence map produces a blocking ask item
    in gate_judges's send-back.

    On 2ff6f560fb, gate_judges does not call audit_problems, so a fail row
    is never checked and the audit problem does not appear in the output.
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
    design_ops.gate_judges(ctx)
    gate_text = (tmp_path / "reviews" / "overwatch-gate.txt").read_text()
    assert "required evidence is failed or unverified" in gate_text, \
        "a fail row in the evidence map must appear in gate_judges output"


def test_audit_missing_id_appears_in_gate_output(tmp_path):
    """A requirement the judge's audit does not cover appears as an unjudged
    item in gate_judges.

    On 2ff6f560fb, the missing-id problem is not checked in gate_judges.
    """
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass", corrections=[
                       {"id": "ask-1", "met": True, "evidence": "test_parser.py:12"}]))
    ctx.write_json(EVIDENCE, {
        "requirements": [
            {"id": "ask-1", "text": "build the parser", "kind": "ask"},
            {"id": "ask-2", "text": "handle empty input", "kind": "ask"},
        ],
        "identity": {"root": str(tmp_path)},
    })
    ctx.write_json(AUDIT, {
        "requirements": [{
            "id": "ask-1", "status": "pass",
            "requirement": "build the parser",
            "evidence": [{"path": "parser.py", "detail": "implemented"}],
        }],
    })
    # Create the evidence file so audit_problems can resolve paths
    (tmp_path / "parser.py").write_text("pass\n")
    design_ops.gate_judges(ctx)
    gate_text = (tmp_path / "reviews" / "overwatch-gate.txt").read_text()
    assert "no requirement evidence" in gate_text, \
        "a missing requirement in the audit must appear in gate_judges output"


# ── item 2: live-run findings and failed probes cannot be dismissed ────────

def test_live_run_finding_cannot_be_dismissed_as_not_a_finding():
    """An L* finding (live run receipt) dismissed with not_a_finding is still
    unaccounted for — the platform's receipt overrides the judge.

    On 2ff6f560fb, a not_a_finding dismissal with a rerun accounts for any
    finding, including receipt-backed ones.
    """
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "L1", "source": "qa_director",
                    "finding": "live run failed", "why": "flaky test",
                    "not_a_finding": True,
                    "rerun": "re-ran: passed this time"},),
    )
    assert judges.unaccounted(judgment, ["L1"]) == ["L1"], \
        "L* receipt-backed findings must not be dismissible as not_a_finding"


def test_failed_probe_finding_cannot_be_dismissed():
    """A dismissed entry with a probe field (failed probe) cannot account
    for the finding — the probe ran and failed; that is empirical."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "R1", "source": "code_reviewer",
                    "finding": "probe failed: empty input crashes",
                    "why": "the probe is wrong",
                    "probe": "tests/test_empty.py",
                    "not_a_finding": True,
                    "rerun": "re-ran: different crash"},),
    )
    assert judges.unaccounted(judgment, ["R1"]) == ["R1"], \
        "a dismissed failed probe must not account for the finding"


def test_regular_finding_can_still_be_dismissed():
    """A regular R* finding (not receipt-backed, no probe) can be dismissed
    with not_a_finding and a rerun — this must still work."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "R1", "source": "code_reviewer",
                    "finding": "quotes the format example",
                    "why": "not a real finding",
                    "not_a_finding": True,
                    "rerun": "re-ran pytest: all pass"},),
    )
    assert judges.unaccounted(judgment, ["R1"]) == [], \
        "a regular finding should still be dismissible"


# ── item 3: unanswered prior findings stay open ──────────────────────────

def test_unanswered_prior_finding_stays_open_in_delta(tmp_path):
    """In a delta round, a prior finding the reviewer does not mention stays
    in the round's findings — silence must not count as fixed.

    On 2ff6f560fb, design_findings does not check prior findings, so an
    unanswered one disappears.
    """
    ctx = nn.RunContext(tmp_path, facts={
        delta_review.DELTA_ROUND: "yes",
        delta_review.DELTA_FINDINGS: [
            {"id": "R1", "source": "code_reviewer", "text": "BLOCKING: a.py:1: crash on empty input"},
            {"id": "R2", "source": "code_reviewer", "text": "BLOCKING: b.py:5: data loss"},
        ],
    })
    # The reviewer only addresses R1 (writes a BLOCKING line for it),
    # but is silent about R2 — R2 must stay as a finding.
    ctx.write_text("reviews/code-review.md",
                   "## Review\nBLOCKING: a.py:1: crash on empty input (not fixed)\n")
    ctx.write_text("reviews/qa.md", "ran it; fine\n")
    findings = design_ops.design_findings(ctx)
    ids = [f["id"] for f in findings]
    assert "R2" in ids, "unanswered prior finding R2 must stay open"


def test_answered_prior_finding_does_not_duplicate(tmp_path):
    """A prior finding the reviewer mentions (by id) does not appear twice."""
    ctx = nn.RunContext(tmp_path, facts={
        delta_review.DELTA_ROUND: "yes",
        delta_review.DELTA_FINDINGS: [
            {"id": "R1", "source": "code_reviewer", "text": "BLOCKING: a.py:1: crash"},
        ],
    })
    # The reviewer mentions R1 in the review text (answered it)
    ctx.write_text("reviews/code-review.md",
                   "## Review\nR1: fixed — re-ran: no crash\n")
    ctx.write_text("reviews/qa.md", "ran it; fine\n")
    findings = design_ops.design_findings(ctx)
    r1_count = sum(1 for f in findings if f["id"] == "R1")
    assert r1_count == 0, "answered prior finding R1 should not reappear"


# ── item 4: NOT_VERIFIED regex matches underscore form ────────────────────

def test_not_verified_underscore_is_a_verdict_finding():
    """A review writing NOT_VERIFIED (underscore) must be caught by
    verdict_findings — the prompt tells QA to write it that way.

    On 2ff6f560fb, the _VERDICT regex only matches whitespace (NOT VERIFIED),
    so NOT_VERIFIED with an underscore is never caught.
    """
    text = "## Review\n- some_feature NOT_VERIFIED: no probe ran it\n"
    found = design_ops.verdict_findings(text)
    assert any("NOT_VERIFIED" in f or "NOT VERIFIED" in f for f in found), \
        "NOT_VERIFIED (underscore) must be caught by verdict_findings"


def test_not_met_underscore_is_a_verdict_finding():
    """NOT_MET with an underscore must also be caught."""
    text = "## Review\n- edge_case_handling NOT_MET: returns wrong value\n"
    found = design_ops.verdict_findings(text)
    assert len(found) >= 1, "NOT_MET (underscore) must be caught"


def test_not_met_space_still_works():
    """NOT MET with a space must still be caught (regression guard)."""
    text = "## Review\n- edge_case_handling NOT MET: returns wrong value\n"
    found = design_ops.verdict_findings(text)
    assert len(found) >= 1, "NOT MET (space) must still work"


# ── item 5: met:true with empty evidence counts as not judged ─────────────

def test_met_true_empty_evidence_is_unjudged():
    """A correction with met:true but empty evidence should be treated as
    not judged — the judge said it's met but proved nothing.

    On 2ff6f560fb, met:true with empty evidence stays as met:true,
    so the correction appears met.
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
    assert parsed.unjudged, "met:true with empty evidence must be unjudged"
    assert any(item["id"] == "ledger-5" for item in parsed.unjudged)


def test_met_true_with_evidence_is_met():
    """A correction with met:true and actual evidence stays met (guard)."""
    verdict_json = json.dumps({
        "verdict": "pass", "must_fix": [], "follow_ups": [],
        "corrections": [
            {"id": "ledger-5", "met": True, "evidence": "test_ledger.py:42"},
        ],
        "dismissed": [],
    })
    parsed = judges.parse(verdict_json, judges.OVERWATCH_VERDICTS,
                          name=judges.OVERWATCH_VERDICT)
    assert not parsed.unjudged, "met:true with evidence must stay met"


# ── item 6: deleted prompt text ───────────────────────────────────────────

def test_overwatch_prompt_does_not_tell_judge_to_run_requirements():
    """The 'Run the 2-3 most critical requirements yourself' instruction is
    deleted — it cannot be checked in code.

    On 2ff6f560fb, the overwatch full prompt contains this instruction.
    """
    from refactory_dsh.build_loop import _OVERWATCH_FULL_HEAD
    assert "2–3 most critical" not in _OVERWATCH_FULL_HEAD
    assert "2-3 most critical" not in _OVERWATCH_FULL_HEAD


def test_acceptance_baseline_does_not_say_in_your_summary():
    """The 'say so in your summary' instruction is deleted — nothing reads
    the builder's summary.

    On 2ff6f560fb, ACCEPTANCE_BASELINE contains this instruction.
    """
    from refactory_dsh.build_loop import ACCEPTANCE_BASELINE
    assert "say so in your summary" not in ACCEPTANCE_BASELINE


def test_delta_overwatch_does_not_restrict_findings_to_changed_lines():
    """The 'only on lines the repair changed' instruction contradicts
    PR #1017 and is deleted.

    On 2ff6f560fb, the delta overwatch prompt restricts new findings to
    changed lines.
    """
    from refactory_dsh.build_loop import _OVERWATCH_DELTA_HEAD
    assert "only on lines the repair changed" not in _OVERWATCH_DELTA_HEAD


# ── item 7: failing smoke items are findings ──────────────────────────────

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
    """A smoke that passed (ok=True) with one item below full score produces a
    finding the judge must account for.

    On the base, _smoke_findings does not exist and design_findings returns
    no S* finding.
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
    assert smoke_ids == ["S1", "S2"], f"expected two smoke findings, got {smoke_ids}"
    assert "item-1" in findings[0]["text"] or "item-1" in findings[1]["text"]


def test_smoke_finding_sent_back_when_judge_passes_in_silence(tmp_path):
    """A judge that passes without accounting for the S* finding gets sent
    back — same as L* and P* findings.

    On the base, no S* finding is generated so gate_judges sees nothing to
    send back.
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
    assert verdict == "reloop", f"expected reloop, got {verdict}"
    assert "smoke" in verdict.reason.lower() or "S1" in verdict.reason


def test_smoke_finding_cannot_be_dismissed_as_not_a_finding():
    """An S* finding dismissed with not_a_finding is still unaccounted —
    the smoke's receipt is empirical evidence.

    On the base, S* is not in receipt_ids so dismissal would work.
    """
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "S1", "source": "smoke",
                    "finding": "smoke item failed", "why": "stochastic",
                    "not_a_finding": True,
                    "rerun": "re-ran: passed this time"},),
    )
    assert judges.unaccounted(judgment, ["S1"]) == ["S1"], \
        "S* smoke findings must not be dismissible as not_a_finding"
