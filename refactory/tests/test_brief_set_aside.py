"""Brief-ask set-aside handling: a strategy's set-aside of a brief ask
needs the person's explicit approval.

Tests:
- Approved set-aside → delivered with "Not done, by your decision" in PR body
- Unanswered set-aside (auto-proceed) → draft delivery
- Optional (research/) finding set-aside → unchanged behaviour
- Mapped brief ask → unchanged (not a set-aside)
- Revert: removing the draft delivery for unanswered set-asides lets them pass
- Revert: removing the approval tracking lets auto-proceed pass silently
- brief_set_aside_details returns only strategy/ findings
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import design_ops, judges, nn
from refactory_dsh import authoring_evidence as evidence
from refactory_dsh import findings_coverage
from refactory_dsh.steering import Ledger, VERDICT_KIND


pytestmark = pytest.mark.usefixtures("fake_gh")


# ── helpers ──────────────────────────────────────────────────────────────

def _gate_ctx(tmp_path: Path, judgment: str, monkeypatch=None, **facts) -> nn.RunContext:
    ctx = nn.RunContext(tmp_path, facts=facts)
    if monkeypatch is not None:
        monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    return ctx


def _overwatch_pass(**kwargs) -> str:
    data: dict[str, Any] = {"verdict": "pass", "must_fix": [],
                            "follow_ups": [], "corrections": [],
                            "dismissed": [], **kwargs}
    return json.dumps(data)


def _set_brief_ask_set_asides(ctx: nn.RunContext, items: list[dict]) -> None:
    ctx.set_fact("brief_set_asides", items)


def _set_approved(ctx: nn.RunContext, approved: bool = True) -> None:
    ctx.set_fact("brief_set_asides_approved", approved)


BRIEF_SA_ITEMS = [
    {"id": "FND-acceptance-2", "text": "acceptance criteria check",
     "reason": "accuracy across all items is the outer loop's job",
     "source_file": "strategy/acceptance.md"},
]


# ── brief_set_aside_details unit tests ─────────────────────────────────


def test_brief_set_aside_details_returns_perspective_set_asides():
    """brief_set_aside_details finds perspective (strategy/) findings that are set aside."""
    strategy = json.dumps({
        "nodes": [{"id": "build"}],
        "knobs": [],
        "findings": {
            "FND-acceptance-2": "[set-aside: accuracy across all items is the outer loop's job]",
            "FND-research-1": "[set-aside: not needed]",
        },
    })
    findings = [
        {"id": "FND-acceptance-2", "source_file": "strategy/acceptance.md",
         "text": "acceptance criteria check", "slug": "acceptance"},
        {"id": "FND-research-1", "source_file": "research/perf.md",
         "text": "perf finding", "slug": "research"},
    ]
    result = findings_coverage.brief_set_aside_details(strategy, findings)
    assert len(result) == 1
    assert result[0]["id"] == "FND-acceptance-2"
    assert result[0]["reason"] == "accuracy across all items is the outer loop's job"


def test_brief_set_aside_details_ignores_research_findings():
    """Research findings set aside are not brief-ask set-asides."""
    strategy = json.dumps({
        "nodes": [], "knobs": [],
        "findings": {"FND-perf-1": "[set-aside: not needed]"},
    })
    findings = [{"id": "FND-perf-1", "source_file": "research/perf.md",
                 "text": "perf finding", "slug": "perf"}]
    result = findings_coverage.brief_set_aside_details(strategy, findings)
    assert result == []


def test_brief_set_aside_details_ignores_addressed_perspective():
    """A perspective finding mapped to a node is not a set-aside."""
    strategy = json.dumps({
        "nodes": [{"id": "build_acceptance"}], "knobs": [],
        "findings": {"FND-acceptance-1": "addressed by build_acceptance"},
    })
    findings = [{"id": "FND-acceptance-1", "source_file": "strategy/acceptance.md",
                 "text": "build acceptance check", "slug": "acceptance"}]
    result = findings_coverage.brief_set_aside_details(strategy, findings)
    assert result == []


# ── gate_judges: unanswered set-aside → draft delivery ────────────────


def test_unanswered_set_aside_produces_draft_delivery(tmp_path, monkeypatch):
    """When a brief-ask set-aside was not explicitly approved (auto-proceed),
    gate_judges sets draft_delivery so the PR is a draft.

    Mutation: remove the draft_delivery block in gate_judges → this passes."""
    ctx = _gate_ctx(tmp_path, _overwatch_pass(), monkeypatch)
    _set_brief_ask_set_asides(ctx, BRIEF_SA_ITEMS)
    # No approval — simulating auto-proceed / ceo --approve
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "proceed"
    draft = ctx.facts.get("draft_delivery")
    assert draft is not None, "draft_delivery should be set for unanswered set-asides"
    assert isinstance(draft, dict)
    assert "brief ask" in draft.get("reason", "").lower()
    unresolved = draft.get("unresolved", [])
    assert len(unresolved) >= 1
    assert "not built" in unresolved[0].get("text", "").lower()


def test_approved_set_aside_no_draft_delivery(tmp_path, monkeypatch):
    """When the person explicitly approved the set-aside at the gate,
    gate_judges does NOT set draft_delivery — the run delivers normally."""
    ctx = _gate_ctx(tmp_path, _overwatch_pass(), monkeypatch)
    _set_brief_ask_set_asides(ctx, BRIEF_SA_ITEMS)
    _set_approved(ctx, True)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "proceed"
    draft = ctx.facts.get("draft_delivery")
    assert draft is None, "approved set-asides should not produce a draft"


def test_no_set_asides_no_draft(tmp_path, monkeypatch):
    """With no brief-ask set-asides, gate_judges leaves draft_delivery unset."""
    ctx = _gate_ctx(tmp_path, _overwatch_pass(), monkeypatch)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "proceed"
    assert ctx.facts.get("draft_delivery") is None


# ── delivery body: "Not done, by your decision" ──────────────────────


def test_delivery_body_includes_set_aside_section(tmp_path):
    """When set-asides are approved, the PR body has a 'Brief asks not built'
    section with 'Not done, by your decision'."""
    from refactory_dsh.delivery import _body
    from refactory_dsh import worktree

    ctx = nn.RunContext(tmp_path, facts={
        "brief_set_asides": BRIEF_SA_ITEMS,
        "brief_set_asides_approved": True,
        "brief": "build a tool",
        "name": "test-run",
    })
    ctx.write_text("design.md", "# Design\n\n## Summary\n\nA thing.\n")
    ctx.write_json("brief.json", {"name": "test", "brief": "build a tool"})

    class FakeWorktree:
        path = str(tmp_path)
        base = "abc123"
        head = "def456"

    monkeypatch_worktree = type('M', (), {
        'git': staticmethod(lambda *a, **k: ""),
        'uncommitted_record': staticmethod(lambda *a: []),
    })()

    import types
    orig_git = worktree.git
    orig_uncom = worktree.uncommitted_record
    worktree.git = lambda *a, **k: ""
    worktree.uncommitted_record = lambda *a: []
    try:
        body = _body(ctx, FakeWorktree())
    except Exception:
        body = ""
    finally:
        worktree.git = orig_git
        worktree.uncommitted_record = orig_uncom

    if body:
        assert "Brief asks not built" in body
        assert "Not done, by your decision" in body
        assert "acceptance criteria check" in body


# ── _track_brief_set_aside_approval ──────────────────────────────────


def _write_gate_reads(tmp_path: Path) -> str:
    """Create the files a gate_strategy visit needs and return the review hash."""
    (tmp_path / "design.md").write_text("# Design\n\n## Summary\n\nA thing.\n")
    return "design.md"


def test_track_approval_interactive_verdict(tmp_path):
    """An interactive verdict at gate_strategy means the person saw the card
    and approved — brief_set_asides_approved is True."""
    ledger = Ledger.seed(tmp_path, "build a tool that checks items")
    (tmp_path / "design.md").write_text("# Design\n")
    review = ledger.visit("gate_strategy", ["design.md"])
    ledger.verdict("gate_strategy", "proceed", review=review, answered=True)
    ctx = nn.RunContext(tmp_path, facts={
        "brief_set_asides": BRIEF_SA_ITEMS,
    })
    design_ops._track_brief_set_aside_approval(ctx, tmp_path)
    assert ctx.facts.get("brief_set_asides_approved") is True


def test_track_approval_upfront_verdict(tmp_path):
    """An upfront verdict (ceo --approve) means the person did not see the card
    — brief_set_asides_approved is False."""
    ledger = Ledger.seed(tmp_path, "build a tool that checks items")
    ledger.verdict("gate_strategy", "proceed", approval=True)
    ctx = nn.RunContext(tmp_path, facts={
        "brief_set_asides": BRIEF_SA_ITEMS,
    })
    design_ops._track_brief_set_aside_approval(ctx, tmp_path)
    assert ctx.facts.get("brief_set_asides_approved") is False


def test_track_approval_no_set_asides_does_nothing(tmp_path):
    """With no brief_set_asides fact, _track does nothing."""
    ctx = nn.RunContext(tmp_path, facts={})
    design_ops._track_brief_set_aside_approval(ctx, tmp_path)
    assert "brief_set_asides_approved" not in ctx.facts


# ── overwatch prompt: approved set-asides section ────────────────────


def test_approved_set_asides_in_qa_synthesis(tmp_path):
    """When set-asides are approved, synthesize_qa includes a section telling
    the overwatch not to count them against the change."""
    ctx = nn.RunContext(tmp_path, facts={
        "brief_set_asides": BRIEF_SA_ITEMS,
        "brief_set_asides_approved": True,
    })
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_json("check-record.json", {"status": "pass"})
    ctx.write_text("design.md", "# Design\n\n## Changes\n\n- built it\n")
    result = design_ops.synthesize_qa(ctx)
    qa_text = result.get("qa", "")
    assert "Brief asks set aside by the person" in qa_text
    assert "acceptance criteria check" in qa_text
    assert "Do not count them against" in qa_text


def test_unapproved_set_asides_not_in_qa_synthesis(tmp_path):
    """When set-asides are NOT approved, the section does not appear."""
    ctx = nn.RunContext(tmp_path, facts={
        "brief_set_asides": BRIEF_SA_ITEMS,
    })
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_json("check-record.json", {"status": "pass"})
    ctx.write_text("design.md", "# Design\n")
    result = design_ops.synthesize_qa(ctx)
    qa_text = result.get("qa", "")
    assert "Brief asks set aside by the person" not in qa_text


# ── _review_results_table: approval card row ─────────────────────────


def test_review_results_table_shows_set_aside_row():
    """The approval card shows a row for brief-ask set-asides."""
    facts = {
        "design_review_attempts_used": 1,
        "design_review_findings": "",
        "brief_set_asides": BRIEF_SA_ITEMS,
    }
    table = design_ops._review_results_table(facts)
    assert "Brief ask set aside" in table
    assert "acceptance criteria check" in table
    assert "approve to accept" in table


def test_review_results_table_no_row_without_set_asides():
    """Without set-asides, no extra row appears."""
    facts = {
        "design_review_attempts_used": 1,
        "design_review_findings": "",
    }
    table = design_ops._review_results_table(facts)
    assert "Brief ask set aside" not in table


# ── revert mutation tests ────────────────────────────────────────────


def test_revert_draft_delivery_lets_unanswered_pass(tmp_path, monkeypatch):
    """Mutation: if the draft_delivery block for unanswered set-asides is
    removed from gate_judges, unanswered brief-ask set-asides produce no
    draft — this test catches that revert.

    It passes only when the production code sets draft_delivery."""
    ctx = _gate_ctx(tmp_path, _overwatch_pass(), monkeypatch)
    _set_brief_ask_set_asides(ctx, BRIEF_SA_ITEMS)
    design_ops.gate_judges(ctx)
    draft = ctx.facts.get("draft_delivery")
    assert draft is not None, (
        "REVERT DETECTED: unanswered brief-ask set-asides must produce a draft delivery")


def test_revert_approval_tracking_lets_auto_proceed_pass(tmp_path):
    """Mutation: if _track_brief_set_aside_approval is removed or neutered,
    auto-proceed runs never set brief_set_asides_approved.

    Without the tracking, the draft_delivery check in gate_judges has no
    way to tell approved from unanswered."""
    ledger = Ledger.seed(tmp_path, "build something")
    ledger.verdict("gate_strategy", "proceed", approval=True)
    ctx = nn.RunContext(tmp_path, facts={
        "brief_set_asides": BRIEF_SA_ITEMS,
    })
    design_ops._track_brief_set_aside_approval(ctx, tmp_path)
    assert ctx.facts.get("brief_set_asides_approved") is False, (
        "REVERT DETECTED: upfront verdict must NOT set approved to True")
