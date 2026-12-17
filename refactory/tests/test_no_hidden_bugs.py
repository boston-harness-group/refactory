"""Regression: reproduced bugs must never be hidden or silently dropped.

Each test covers one fix and fails on the base commit (0e102aaf69).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from refactory_dsh import delta_review, design_ops, judges, nn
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


def test_known_issues_appear_after_the_package_description(tmp_path):
    """Known Issues must come after the README's body, not between the title and the
    package description."""
    package = tmp_path / "my_tool"
    package.mkdir()
    (package / "README.md").write_text("# My Tool\n\nDoes useful things.\n")
    _add_known_issues(package, "draft", [], follow_ups=["minor nit"])
    readme = (package / "README.md").read_text()
    desc_pos = readme.index("Does useful things")
    ki_pos = readme.index("Known Issues")
    assert ki_pos > desc_pos, f"Known Issues ({ki_pos}) before description ({desc_pos})"


# ── item 2: delta not_fixed prompt says BLOCKING ─────────────────────────

def test_delta_prompt_tells_reviewer_to_write_blocking_line():
    """A not_fixed finding must include a BLOCKING line so the gate sees it."""
    prompt = delta_review.delta_reviewer_prompt("Review.", "focused-qa.json")
    assert "BLOCKING" in prompt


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


# ── item 5: only not_a_finding with rerun accounts for a finding ─────────

def test_demotion_with_rerun_is_unaccounted():
    """A demotion (demoted_to present, finding is real) with a prose rerun does not
    account for the finding — the finding goes back as must_fix."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "FND-1", "finding": "a problem", "why": "low risk",
                    "demoted_to": "follow-up",
                    "rerun": "QA's existing test passed for the typical case"},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == ["FND-1"]


def test_not_a_finding_with_rerun_is_accounted():
    """A not_a_finding entry with a rerun accounts for the finding."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "FND-1", "finding": "quotes the format example",
                    "why": "not a real finding",
                    "not_a_finding": True,
                    "rerun": "re-ran pytest tests/test_parser.py: all 12 pass"},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == []


def test_not_a_finding_without_rerun_is_unaccounted():
    """A not_a_finding entry without a rerun is not accounted for."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "FND-1", "finding": "quotes the format example",
                    "why": "not a real finding",
                    "not_a_finding": True},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == ["FND-1"]


# ── item 5b: not_a_finding "false" is truthy after _record stringification ──

def test_not_a_finding_false_string_does_not_account(tmp_path):
    """When the judge writes `"not_a_finding": false`, _record stringifies it to "false"
    which is truthy. The gate must parse it as a bool: only a real true counts."""
    import json
    verdict = json.dumps({"verdict": "pass", "must_fix": [], "follow_ups": [],
                          "corrections": [],
                          "dismissed": [{"finding_id": "R1", "source": "cr",
                                         "finding": "crashes on empty input",
                                         "why": "it never receives empty input",
                                         "not_a_finding": False, "demoted_to": "follow-up",
                                         "rerun": "ran the sample: no crash"}]})
    parsed = judges.parse(verdict, judges.OVERWATCH_VERDICTS,
                          name=judges.OVERWATCH_VERDICT)
    assert judges.unaccounted(parsed, ["R1"]) == ["R1"], \
        "not_a_finding: false must NOT account for a finding"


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


def test_guardedness_exempt_through_real_scanner(tmp_path):
    """An in-file `# guardedness-exempt:` comment is not honoured by the real scanner.
    Only design.md's section is read."""
    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text("design.md",
                   "# Design\n\n## Test guardedness exemptions\n\n- `test_ok.py`\n")
    (Path(ctx.workdir) / "test_marked.py").write_text(
        "# guardedness-exempt: reason\ndef test_x(): pass\n")
    exemptions = design_ops._guardedness_exemptions(ctx)
    assert "test_ok.py" in exemptions, "design.md exemption must work"
    assert "test_marked.py" not in exemptions, "in-file marker must not be honoured"


# ── proof: follow-ups from gate_judges are recorded ──────────────────

def test_follow_ups_recorded_through_gate_judges(tmp_path):
    """Non-blocking follow-ups from gate_judges are recorded in FOLLOW_UPS."""
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass", follow_ups=["add a test for empty input"]))
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == "proceed"
    from refactory_dsh.create_ops import follow_ups
    items = follow_ups(ctx)
    assert any("add a test for empty input" in item for item in items)


# ── non-core review findings become follow-ups ────────────────────────

def test_non_core_review_findings_become_follow_ups(tmp_path):
    """A [non-core] finding from a reviewer that the judge's follow-ups don't already
    cover is added to the recorded follow-ups."""
    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text("reviews/code-review.md",
                   "## Findings\n\n- BLOCKING: missing docstring [non-core]\n")
    ctx.write_text("reviews/qa.md", "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT,
                   overwatch_judgment("pass", follow_ups=[]))
    verdict = design_ops.gate_judges(ctx)
    assert str(verdict) == "proceed"
    from refactory_dsh.create_ops import follow_ups
    items = follow_ups(ctx)
    assert any("missing docstring" in item and "non-core" in item for item in items)
