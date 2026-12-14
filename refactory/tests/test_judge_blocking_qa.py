"""Regression: judge waves through a QA BLOCKING finding without evidence.

Evidence: N2 pilot shape — the QA review reports 'BLOCKING: a cleaning step
never runs on the installed pandas' and the judge demotes it to a follow-up
without re-running anything.  Today the package installs.

Pin (normal): blocking_findings extracts the BLOCKING marker from QA prose;
judges.unaccounted correctly requires rerun evidence for a dismissal; blocks()
classifies items faithfully by kind and severity.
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
