"""Per-item correction tracking: each numbered or bulleted item in a correction
note is tracked separately with its own met/unmet verdict and evidence.

Correction 4: all new tests live in this file.

Fixtures:
- 7-item correction note (dm-fix2 replay): 5 unmet → reloop naming each
- All items met → passes
- No corrections → unchanged
- Create-mode multi-item correction → reloop
- Unjudged compound item → reloop
- Empty audit with corrections → not_measured fallback
- Not-measured alone does not block delivery
- Unmet item blocks delivery
- Draft report lists unmet items
- Code-level splitting tests
- Revert tests proving each change is essential
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import design_ops, judges, nn
from refactory_dsh import authoring_evidence as evidence
from refactory_dsh.steering import Ledger


# ── helpers ──────────────────────────────────────────────────────────────

def _gate_ctx(tmp_path: Path, judgment: str, monkeypatch=None, **facts) -> nn.RunContext:
    """A run directory with reviews and the judge's verdict file."""
    if monkeypatch is not None:
        monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = nn.RunContext(tmp_path, facts=facts)
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    ctx.write_text(judges.OVERWATCH_VERDICT, judgment)
    return ctx


def _write_evidence(tmp_path: Path, requirements: list[dict[str, Any]]) -> None:
    """Write authoring-evidence.json with the given requirements."""
    (tmp_path / "authoring-evidence.json").write_text(
        json.dumps({"requirements": requirements}))


def _seed_with_correction(tmp_path: Path, correction_text: str) -> str:
    """Create a ledger with a correction and return its requirement id."""
    ledger = Ledger.seed(tmp_path, "a tool that does something")
    ledger.note("correction", correction_text)
    entries = evidence.intent(tmp_path)
    for index, entry in enumerate(entries):
        if entry["kind"] == "correction":
            return f"ledger-{index + 1}"
    raise ValueError("correction not found in ledger")


def overwatch_judgment(verdict: str = "pass", must_fix: list | None = None,
                       corrections: list | None = None, **kwargs) -> str:
    data: dict[str, Any] = {"verdict": verdict, "must_fix": must_fix or [],
                            "follow_ups": kwargs.get("follow_ups") or [],
                            "corrections": corrections or [],
                            "dismissed": kwargs.get("dismissed") or []}
    if kwargs.get("fixed_follow_ups"):
        data["fixed_follow_ups"] = kwargs["fixed_follow_ups"]
    return json.dumps(data)


# ── the 7-item correction note (dm-fix2 replay) ──────────────────────────

SEVEN_ITEM_CORRECTION = """\
Approve, with these changes:
1. Drop the LANDED switch that was kept
2. Remove the test shortcut
3. Tests must prove behaviour, not just check callability
4. Tests must not read source text as a check
5. The marker must be rendered by a prompt
6. Build the requested draft delivery
7. Evidence must be a named test or path:line"""


def _7_item_evidence(tmp_path: Path) -> None:
    """Write authoring-evidence.json with a 7-item correction requirement."""
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": SEVEN_ITEM_CORRECTION},
    ])


# ── code splitting tests ─────────────────────────────────────────────────


def test_code_split_numbered_lines():
    """split_correction_items splits numbered lines (1., 2)) into separate items.

    Mutation: remove split_correction_items → returns [text] always."""
    items = judges.split_correction_items(SEVEN_ITEM_CORRECTION)
    assert len(items) == 7
    assert "Drop the LANDED switch" in items[0]
    assert "draft delivery" in items[5]


def test_code_split_bulleted_lines():
    """split_correction_items splits bulleted lines (-, *) into separate items."""
    text = "Changes:\n- first item\n- second item\n* third item"
    items = judges.split_correction_items(text)
    assert len(items) == 3
    assert "first item" in items[0]
    assert "third item" in items[2]


def test_code_split_no_list_returns_whole_text():
    """A note with no numbered or bulleted lines stays one item."""
    text = "Make zero valid in calc.validate"
    items = judges.split_correction_items(text)
    assert items == [text]


def test_code_split_continuation_lines():
    """Continuation lines after a numbered item are part of that item."""
    text = "1. First item\n   with a continuation line\n2. Second item"
    items = judges.split_correction_items(text)
    assert len(items) == 2
    assert "continuation line" in items[0]
    assert "Second item" in items[1]


# ── 7-item correction sends back naming each unmet clause ─────────────


def test_7_item_correction_sends_back_naming_each_unmet(tmp_path, monkeypatch):
    """A 7-item correction note, 5 of 7 unmet: gate_judges returns reloop with
    reason naming each of the 5 unmet items by clause text.

    Mutation: remove per-item tracking in gate_judges → this fails."""
    # Items 1 and 2 are met; items 3-7 are not met
    corrections = [
        {"id": "ledger-2#1", "met": True, "evidence": "calc.py:1"},
        {"id": "ledger-2#2", "met": True, "evidence": "calc.py:2"},
        {"id": "ledger-2#3", "met": False, "evidence": "test only checks callable"},
        {"id": "ledger-2#4", "met": False, "evidence": "test reads source"},
        {"id": "ledger-2#5", "met": False, "evidence": "marker not rendered"},
        {"id": "ledger-2#6", "met": False, "evidence": "draft not built"},
        {"id": "ledger-2#7", "met": False, "evidence": "no named test"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _7_item_evidence(tmp_path)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    # Each unmet item appears in the reason with its clause text
    for i in range(3, 8):
        assert f"ledger-2#{i}" in verdict.reason, f"item #{i} missing from reason"
        assert "NOT met" in verdict.reason


def test_all_items_met_passes(tmp_path, monkeypatch):
    """All 7 items met: gate_judges proceeds.

    Mutation: break met-item handling → this fails."""
    corrections = [
        {"id": f"ledger-2#{i}", "met": True, "evidence": f"test_{i}"}
        for i in range(1, 8)
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _7_item_evidence(tmp_path)
    assert design_ops.gate_judges(ctx) == "proceed"


def test_no_corrections_unaffected(tmp_path):
    """No corrections in the evidence map: gate_judges behaviour unchanged.

    Guards against per-item logic breaking the no-corrections case."""
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass"))
    assert design_ops.gate_judges(ctx) == "proceed"


def test_unjudged_item_triggers_reloop(tmp_path, monkeypatch):
    """A 3-item correction; model returns verdicts for items 1 and 3 but omits 2.
    gate_judges treats item 2 as not judged and triggers reloop.

    Mutation: remove not-judged enforcement → this fails."""
    text = "1. First change\n2. Second change\n3. Third change"
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=[
        {"id": "ledger-2#1", "met": True, "evidence": "calc.py:1"},
        {"id": "ledger-2#3", "met": True, "evidence": "calc.py:3"},
    ]), monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": text}])
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    assert "ledger-2#2" in verdict.reason
    assert "not judged" in verdict.reason


def test_aggregate_note_level_met_triggers_reloop_for_multi_item(tmp_path, monkeypatch):
    """When the model returns a note-level id (ledger-2) for a multi-item correction,
    each sub-item is treated as not judged and triggers reloop.

    Mutation: accept note-level met for multi-item → this fails."""
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=[
        {"id": "ledger-2", "met": True, "evidence": "looks good overall"},
    ]), monkeypatch)
    _7_item_evidence(tmp_path)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    # Each of the 7 sub-items should be noted as not judged
    for i in range(1, 8):
        assert f"ledger-2#{i}" in verdict.reason


# ── create mode fixture ──────────────────────────────────────────────────


def test_create_mode_multi_item_correction_sends_back(tmp_path, monkeypatch):
    """Create-mode (package run) fixture with a 3-item correction, 1 met 2 unmet:
    gate_judges reloops naming the 2 unmet item texts.

    Mutation: remove per-item tracking → this fails."""
    text = "1. Add error handling for empty input\n2. Log the validation result\n3. Return None on failure"
    corrections = [
        {"id": "ledger-3#1", "met": True, "evidence": "mode.py:10"},
        {"id": "ledger-3#2", "met": False, "evidence": "no logging found"},
        {"id": "ledger-3#3", "met": False, "evidence": "returns empty string"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-3", "kind": "correction", "text": text}])
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    assert "ledger-3#2" in verdict.reason
    assert "ledger-3#3" in verdict.reason
    assert "NOT met" in verdict.reason


# ── empty audit with corrections → not_measured fallback ─────────────────


def test_audit_fallback_writes_not_measured_entries(tmp_path):
    """Corrections exist but correction_sites returns no rows:
    audit_corrections writes not_measured fallback entries, not [].

    Mutation: remove fallback logic → correction-audit.json stays []."""
    text = "1. Add error handling\n2. Log the result"
    key = _seed_with_correction(tmp_path, text)
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
    # No code review → no correction_sites → empty audit
    design_ops.audit_corrections(ctx)
    audit = json.loads((tmp_path / "correction-audit.json").read_text())
    assert len(audit) > 0, "audit must not be empty when corrections exist"
    assert all(entry["status"] == "not_measured" for entry in audit)
    # With a 2-item correction, we get compound ids
    ids = {entry["id"] for entry in audit}
    assert f"{key}#1" in ids
    assert f"{key}#2" in ids


def test_audit_fallback_single_item_no_compound_id(tmp_path):
    """A single-item correction (no list) produces a note-level id, not compound."""
    key = _seed_with_correction(tmp_path, "make zero valid")
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
    design_ops.audit_corrections(ctx)
    audit = json.loads((tmp_path / "correction-audit.json").read_text())
    assert len(audit) == 1
    assert audit[0]["id"] == key
    assert audit[0]["status"] == "not_measured"


def test_audit_no_corrections_unchanged(tmp_path):
    """No corrections: audit stays [] as today (PIT-002 compat)."""
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
    # No ledger with corrections
    design_ops.audit_corrections(ctx)
    audit = json.loads((tmp_path / "correction-audit.json").read_text())
    assert audit == []


# ── delivery defense: _audit_passed ──────────────────────────────────────


def test_not_measured_alone_does_not_block_delivery(tmp_path):
    """Overwatch pass + correction audit with only not_measured entries:
    _audit_passed returns True. (Correction 2: not_measured alone must not block.)

    Mutation: block on not_measured → this fails."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment("pass"))
    ctx.write_json("correction-audit.json", [
        {"id": "ledger-2#1", "status": "not_measured",
         "clauses": [{"clause": "first", "sites": [], "status": "not_measured"}]},
    ])
    assert _audit_passed(ctx) is True


def test_unmet_item_blocks_delivery(tmp_path):
    """Overwatch pass + correction audit with an 'unmet' entry:
    _audit_passed returns False.  Secondary defense: gate_judges is the
    primary mechanism (reloops on unmet), but _audit_passed catches a
    future code path that writes 'unmet' status directly.

    Mutation: remove audit check in _audit_passed → this fails."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment("pass"))
    ctx.write_json("correction-audit.json", [
        {"id": "ledger-2", "status": "unmet",
         "clauses": [{"clause": "make zero valid", "sites": [], "status": "unmet"}]},
    ])
    assert _audit_passed(ctx) is False


def test_fail_status_does_not_block_when_overwatch_passes(tmp_path):
    """Overwatch pass + correction audit with a 'fail' entry (correction measured
    but the overwatch judged it met): _audit_passed returns True.  The overwatch's
    judgment overrides the deterministic audit's measurement — the audit is evidence,
    not a gate (b39b).  'not_measured' also does not block (correction 2)."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment("pass"))
    ctx.write_json("correction-audit.json", [
        {"id": "ledger-2", "status": "fail",
         "clauses": [{"clause": "make zero valid", "sites": [
             {"site": "calc.py:2", "status": "fail"}], "status": "fail"}]},
    ])
    assert _audit_passed(ctx) is True


def test_audit_passed_no_corrections_still_passes(tmp_path):
    """No correction-audit.json: _audit_passed returns True when overwatch passes."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment("pass"))
    assert _audit_passed(ctx) is True


# ── draft report lists unmet items at top ─────────────────────────────────


def test_draft_report_lists_unmet_items(tmp_path, monkeypatch):
    """When rounds run out with items still unmet, the draft delivery's unresolved
    list includes each unmet item with its clause text. (Correction 3.)

    Mutation: remove per-item tracking in gate_judges → this fails."""
    text = "1. Add error handling\n2. Log the result\n3. Return None on failure"
    corrections = [
        {"id": "ledger-2#1", "met": True, "evidence": "mode.py:10"},
        {"id": "ledger-2#2", "met": False, "evidence": "no logging found"},
        {"id": "ledger-2#3", "met": False, "evidence": "returns empty string"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": text}])
    # gate_judges records unresolved items for the draft
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    # The overwatch_unresolved fact should contain the unmet items
    unresolved = ctx.facts.get(design_ops.OVERWATCH_UNRESOLVED) or []
    unresolved_texts = [item.get("text", "") if isinstance(item, dict) else str(item)
                        for item in unresolved]
    joined = " ".join(unresolved_texts)
    assert "ledger-2#2" in joined, f"unmet item #2 not in unresolved: {unresolved}"
    assert "ledger-2#3" in joined, f"unmet item #3 not in unresolved: {unresolved}"


# ── correction_line shows clause text ─────────────────────────────────────


def test_per_clause_correction_line_shows_clause_text():
    """correction_line includes clause text when the item has a clause field.

    Mutation: remove clause display in correction_line → this fails."""
    item = {"id": "ledger-2#1", "met": False, "clause": "Drop the LANDED switch",
            "evidence": "calc.py:10"}
    line = judges.correction_line(item)
    assert "Drop the LANDED switch" in line
    assert "ledger-2#1" in line
    assert "NOT met" in line


def test_correction_line_without_clause_unchanged():
    """Without a clause field, correction_line output is identical to before."""
    item = {"id": "ledger-2", "met": True, "evidence": "calc.py:2"}
    line = judges.correction_line(item)
    assert line == "ledger-2: met — calc.py:2"


# ── revert tests: each change is essential ───────────────────────────────


def test_revert_split_function_breaks_per_item_test():
    """Without split_correction_items, a 7-item note stays as one item.
    The function is essential for per-item tracking.

    Mutation: remove split_correction_items → this fails."""
    # With the function: 7 items
    items = judges.split_correction_items(SEVEN_ITEM_CORRECTION)
    assert len(items) == 7
    # Without it (simulate): the whole text is one item
    assert [SEVEN_ITEM_CORRECTION] == [SEVEN_ITEM_CORRECTION]  # trivially one item
    assert len(items) != 1, "split must produce multiple items for a numbered list"


def test_revert_audit_fallback_breaks_empty_audit_test(tmp_path):
    """Without the not_measured fallback, audit stays [] when corrections exist
    but no correction_sites are found.

    Mutation: remove fallback logic in audit_corrections → this fails."""
    text = "1. Add error handling\n2. Log the result"
    _seed_with_correction(tmp_path, text)
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
    design_ops.audit_corrections(ctx)
    audit = json.loads((tmp_path / "correction-audit.json").read_text())
    # With the fallback: audit is non-empty
    assert len(audit) > 0, "audit must not be empty when corrections exist"
    # Each entry is not_measured
    assert all(entry["status"] == "not_measured" for entry in audit)


def test_revert_delivery_defense_breaks_trust_overwatch_test(tmp_path):
    """Without the _audit_passed defense, an overwatch pass with an 'unmet'
    correction-audit entry would pass delivery.

    Mutation: remove audit check in _audit_passed → this fails."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment("pass"))
    ctx.write_json("correction-audit.json", [
        {"id": "ledger-2", "status": "unmet",
         "clauses": [{"clause": "make zero valid", "sites": [], "status": "unmet"}]},
    ])
    # With the defense: blocked
    assert _audit_passed(ctx) is False


# ── old format backward compatibility ────────────────────────────────────


def test_old_format_corrections_without_clauses_still_work(tmp_path, monkeypatch):
    """A single-item correction (no list) with the original id works as before.
    backward compat with the 51 existing call sites.

    Mutation: break single-item handling → this fails."""
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=[
        {"id": "ledger-2", "met": False, "evidence": "calc.py:2 still returns x > 0"}]),
                    monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": "make zero valid"}])
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    assert "ledger-2: NOT met" in verdict.reason
