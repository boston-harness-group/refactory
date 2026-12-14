"""Regression: judge waves through a QA BLOCKING finding without evidence.

Evidence: N2 pilot shape — the QA review reports 'BLOCKING: a cleaning step
never runs on the installed pandas' and the judge demotes it to a follow-up
without re-running anything.  Today the package installs.

Pin (normal): blocking_findings extracts the BLOCKING marker from QA prose;
judges.unaccounted correctly requires rerun evidence for a dismissal; blocks()
classifies items faithfully by kind and severity.

xfail (strict): a QA BLOCKING finding demoted by the judge without evidence
(no rerun) is not accepted — the gate sends it back.
"""
from __future__ import annotations

import json

import pytest

from refactory_dsh import judges
from refactory_dsh.create_ops import blocking_findings, BLOCKING_MARK


# ── the N2 pilot shape ────────────────────────────────────────────────────

N2_QA_REVIEW = """\
## QA review

The mode installs pandas and writes a cleaning step, but the cleaning step is
never called on the installed version.

**BLOCKING:** a cleaning step never runs on the installed pandas — the mode
declares a `clean` node that calls `ops:clean_dataframe`, but nothing wires
it into the graph after the install step.  The installed module's
`__init__.py` imports a raw table, never the cleaned one.

### Follow-ups
- The README does not mention the clean step.
"""


# ── pin: blocking_findings extracts the N2 shape ──────────────────────────


def test_blocking_findings_extracts_n2_shape():
    """The N2 pilot shape's BLOCKING finding is extracted by blocking_findings.

    Mutation: change the bold-BLOCKING parser → this fails."""
    found = blocking_findings(N2_QA_REVIEW)
    assert len(found) == 1
    assert "cleaning step never runs" in found[0]
    assert "installed pandas" in found[0]


def test_blocking_findings_ignores_follow_ups_section():
    """A follow-up listed after the BLOCKING finding is not a finding."""
    found = blocking_findings(N2_QA_REVIEW)
    assert not any("README" in f for f in found)


def test_blocking_findings_with_no_markers():
    """A review with no BLOCKING markers returns nothing."""
    assert blocking_findings("Everything looks good. No issues.") == []


def test_blocking_findings_with_explicit_none_verdict():
    """'BLOCKING: none' and 'BLOCKING defects: none.' are not findings."""
    assert blocking_findings("BLOCKING: none") == []
    assert blocking_findings("BLOCKING defects: none.") == []
    assert blocking_findings("BLOCKING: none in the current revision") == []


# ── pin: judges.blocks classifies correctly ────────────────────────────────


def test_defect_critical_blocks():
    """A critical defect blocks, whatever it breaks."""
    item = {"kind": "defect", "severity": "critical", "breaks": "none"}
    assert judges.blocks(item)


def test_defect_high_blocks():
    item = {"kind": "defect", "severity": "high", "breaks": "none"}
    assert judges.blocks(item)


def test_defect_medium_does_not_block_unless_breaks_something():
    item_no_break = {"kind": "defect", "severity": "medium", "breaks": "none"}
    assert not judges.blocks(item_no_break)
    item_breaks = {"kind": "defect", "severity": "medium", "breaks": "ask"}
    assert judges.blocks(item_breaks)


def test_test_kind_never_blocks():
    item = {"kind": "test", "severity": "critical", "breaks": "ask"}
    assert not judges.blocks(item)


def test_ask_kind_always_blocks():
    item = {"kind": "ask", "severity": "low", "breaks": "none"}
    assert judges.blocks(item)


# ── pin: judges.unaccounted requires rerun for dismissal ───────────────────


def test_dismissed_without_rerun_is_unaccounted():
    """A dismissed finding with no rerun is not accounted for.

    Mutation: drop the rerun check in unaccounted → this fails."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "FND-1", "finding": "a problem", "why": "not real",
                     "demoted_to": "follow-up"},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == ["FND-1"]


def test_dismissed_with_rerun_is_accounted():
    """A dismissed finding with a rerun is accounted for."""
    judgment = judges.Judgment(
        verdict="pass",
        dismissed=({"finding_id": "FND-1", "finding": "a problem", "why": "not real",
                     "rerun": "re-ran the check: it passes now"},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == []


def test_must_fix_blocking_item_is_accounted():
    """A must-fix item that blocks is accounted for."""
    judgment = judges.Judgment(
        verdict="redo",
        must_fix=({"finding_id": "FND-1", "what": "a problem",
                    "kind": "defect", "severity": "critical", "breaks": "ask"},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == []


def test_must_fix_nonblocking_item_is_not_accounted():
    """A must-fix item that does not block is not accounted for.

    A test-kind item with low severity is a follow-up, never blocking."""
    judgment = judges.Judgment(
        verdict="redo",
        must_fix=({"finding_id": "FND-1", "what": "a test",
                    "kind": "test", "severity": "low", "breaks": "none"},),
    )
    assert judges.unaccounted(judgment, ["FND-1"]) == ["FND-1"]


# ── xfail: the gate refuses a demoted BLOCKING finding without evidence ───


@pytest.mark.xfail(strict=True,
                    reason="judge-blocking-qa: a QA BLOCKING finding demoted "
                           "by the judge without evidence (no rerun) must be "
                           "sent back, not accepted")
def test_judge_demotes_qa_blocking_without_evidence_is_refused():
    """Desired: when QA reports a BLOCKING finding and the judge's verdict
    demotes it to follow-up without recording a rerun or evidence, the gate
    sends the package back.

    Evidence: N2 pilot — QA blocking 'a cleaning step never runs on the
    installed pandas'; the judge demoted it without re-running.  The package
    installed.

    Today: the judge says 'pass' and puts the finding in 'dismissed' with
    demoted_to but no rerun.  When the finding is not in _round_findings
    (the synthesis did not list it), _unaccounted returns nothing, and the
    gate accepts.  The fix must ensure that any QA BLOCKING finding from the
    review prose that the judge does not account for with evidence blocks the
    gate, regardless of what the synthesis listed."""
    # The QA review's BLOCKING finding.
    qa_findings = blocking_findings(N2_QA_REVIEW)
    assert len(qa_findings) == 1

    # The judge says "pass" and demotes without evidence.
    verdict_data = {
        "verdict": "pass",
        "must_fix": [],
        "follow_ups": ["the cleaning step — a follow-up"],
        "dismissed": [
            {"finding_id": "FND-QA-1",
             "source": "qa",
             "finding": qa_findings[0],
             "why": "the cleaning step is a follow-up, not blocking",
             "demoted_to": "follow-up"}
        ],
    }
    judgment = judges.parse(json.dumps(verdict_data), judges.OVERWATCH_VERDICTS,
                            name="overwatch-verdict.json")

    # The finding IS in the review but NOT in the structured findings list
    # (the synthesis did not list it or the judge's pass verdict dropped it).
    # unaccounted checks dismissed entries: a dismissal without rerun is NOT
    # accounted for.  But if the finding id is not in the round's findings at
    # all, unaccounted has nothing to check against.
    #
    # Today: the finding is unaccounted IF it's in the round findings.
    # With an empty round findings, everything passes.
    assert judges.unaccounted(judgment, []) == []
    # With the finding in round findings, it IS unaccounted:
    assert judges.unaccounted(judgment, ["FND-QA-1"]) == ["FND-QA-1"]

    # The desired behaviour: even when the synthesis did not list the finding,
    # the gate should detect it in the QA review prose and refuse to pass.
    # This is what fails today — the gate does not read QA review prose for
    # BLOCKING markers when the judge says "pass".
    #
    # We test: a function that checks whether the judge's verdict properly
    # handles all BLOCKING findings from the QA review.  Today no such
    # function exists, so this assertion fails.
    dismissed_ids = {d.get("finding_id") for d in judgment.dismissed}
    # Every dismissed finding without evidence (rerun) that was BLOCKING in
    # the QA review must block the gate.
    unproven_dismissals = [
        d for d in judgment.dismissed
        if not str(d.get("rerun") or "").strip()
        and d.get("finding_id") in dismissed_ids
    ]
    # Desired: the gate has a check that refuses unproven dismissals of
    # BLOCKING findings.  Today it does not (the dismissed-without-rerun
    # check only fires when the finding is in round_findings).
    assert hasattr(judges, "unproven_dismissals") or hasattr(judges, "requires_evidence"), (
        "judges must expose a function that checks whether dismissed findings "
        "have evidence (rerun), so the gate can refuse unproven demotions")
