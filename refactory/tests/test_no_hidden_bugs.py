"""Regression: reproduced bugs must never be hidden or silently dropped.

Each test covers one fix and fails on the base commit (0e102aaf69).
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from refactory_dsh import delta_review, design_ops, judges, nn
from refactory_dsh.create_ops import blocking_findings, follow_ups, FOLLOW_UPS
from refactory_dsh.package_delivery import _add_known_issues
from tests_support import overwatch_judgment


# ── item 1: follow-ups reach Known Issues in installed packages ──────────

def test_follow_ups_appear_in_known_issues(tmp_path):
    """Follow-ups from reviews must appear in the package README's Known Issues section,
    not silently dropped on install."""
    package = tmp_path / "my_tool"
    package.mkdir()
    (package / "README.md").write_text("# My Tool\n\nDoes things.\n")
    _add_known_issues(package, "", [], follow_ups=["style nit in parser (gate)"])
    readme = (package / "README.md").read_text()
    assert "style nit in parser" in readme
    assert "Follow-ups" in readme


# ── item 2: delta not_fixed prompt says BLOCKING ─────────────────────────

def test_delta_prompt_tells_reviewer_to_write_blocking_line():
    """A not_fixed finding must include a BLOCKING line so the gate sees it."""
    prompt = delta_review.delta_reviewer_prompt("Review.", "focused-qa.json")
    assert "BLOCKING" in prompt
    full = delta_review.delta_reviewer_prompt_full("code_reviewer", "Review.", "reviews/code-review.md")
    assert "BLOCKING" in full


def test_classify_delta_response_is_removed():
    """classify_delta_response was dead code and must be deleted."""
    assert not hasattr(delta_review, "classify_delta_response")


# ── item 3: defect blocks at any severity ────────────────────────────────

def test_low_severity_defect_blocks():
    """A low-severity defect with breaks=none must block — a reproduced failure is never
    a follow-up."""
    item = {"kind": "defect", "severity": "low", "breaks": "none"}
    assert judges.blocks(item)


def test_medium_severity_defect_blocks():
    item = {"kind": "defect", "severity": "medium", "breaks": "none"}
    assert judges.blocks(item)


# ── item 4: pass verdict collects blocking items ─────────────────────────

def test_pass_verdict_still_collects_blocking_items(tmp_path):
    """When the judge says 'pass' but lists must_fix items that blocks() accepts,
    gate_judges must still see them."""
    blocking_item = {"finding_id": "R1", "source": "cr", "where": "a.py:1",
                     "what": "crash on empty input", "why": "data loss",
                     "kind": "defect", "severity": "high", "breaks": "none"}
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass", must_fix=[blocking_item]))
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == "reloop"


# ── item 5: placeholder rerun text rejected ──────────────────────────────

@pytest.mark.parametrize("text", ["n/a", "none", "not applicable", "not run",
                                   "skipped", "—", "...", "---", "N/A"])
def test_placeholder_rerun_rejected(text):
    """A dismissal with placeholder rerun text like 'n/a' does not stand."""
    assert not judges.valid_rerun(text)


def test_real_rerun_accepted():
    assert judges.valid_rerun("re-ran pytest tests/test_parser.py: all 12 pass")


def test_unaccounted_rejects_placeholder_rerun():
    """A dismissed finding with a placeholder rerun is still unaccounted for."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "FND-1", "finding": "a problem", "why": "not real",
                    "rerun": "n/a"},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == ["FND-1"]


# ── item 6: unreadable verdict → draft delivery ─────────────────────────

def test_unreadable_verdict_sets_draft_delivery(tmp_path):
    """When the judge's verdict cannot be parsed, gate_judges must set draft_delivery
    instead of proceeding as fully checked."""
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT, "this is not valid json at all")
    result = design_ops.gate_judges(ctx)
    assert str(result) == "proceed"
    draft = ctx.facts.get("draft_delivery")
    assert isinstance(draft, dict)
    assert "could not be read" in draft.get("reason", "")


# ── item 10: in-file guardedness-exempt deleted ──────────────────────────

def test_in_file_guardedness_exempt_not_honored(tmp_path, monkeypatch):
    """The in-file `# guardedness-exempt:` scanner must be deleted. The exemptions
    function must NOT read test file contents looking for the marker."""
    import refactory_dsh.design_ops as _do
    source = __import__("inspect").getsource(_do._guardedness_exemptions)
    assert "guardedness-exempt:" not in source
