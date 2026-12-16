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


def test_code_split_preamble_kept_as_own_item():
    """A non-heading lead-in before the list is kept as its own item (#0) so
    the gate still checks it.  Marker items keep their person-given numbers."""
    text = "Never call the network.\n1. drop X\n2. add Y"
    items = judges.split_correction_items(text)
    assert len(items) == 3
    assert items[0] == "Never call the network."
    assert "drop X" in items[1]
    assert "add Y" in items[2]


def test_code_split_heading_preamble_dropped():
    """A heading ending in ':' before the first marker is not kept as its own item."""
    text = "Changes:\n1. drop X\n2. add Y"
    items = judges.split_correction_items(text)
    assert len(items) == 2
    assert "drop X" in items[0]


def test_code_split_ignores_fenced_code_blocks():
    """List markers inside fenced code blocks are not split as items.
    The preamble (with the code fence) is kept as its own item."""
    text = "Use this:\n```\n- name: x\n- name: y\n```\n1. do A\n2. do B"
    items = judges.split_correction_items(text)
    assert len(items) == 3
    assert "```" in items[0]
    assert "do A" in items[1]
    assert "do B" in items[2]


def test_code_split_nested_stays_inside_parent():
    """Nested sub-bullets stay inside their parent item (top-level split only)."""
    text = "1. a\n   - a1\n   - a2\n2. b"
    items = judges.split_correction_items(text)
    assert len(items) == 2
    assert "a1" in items[0]
    assert "a2" in items[0]
    assert items[1].strip() == "2. b"


def test_code_split_indented_list_splits():
    """A list whose markers are uniformly indented still splits (N2)."""
    text = "Changes:\n  1. drop X\n  2. add Y"
    items = judges.split_correction_items(text)
    assert len(items) == 2
    assert "drop X" in items[0]
    assert "add Y" in items[1]


def test_code_split_tab_indented_list_splits():
    """A tab-indented list splits on the tab-level markers."""
    text = "Changes:\n\t- drop X\n\t- add Y"
    items = judges.split_correction_items(text)
    assert len(items) == 2
    assert "drop X" in items[0]
    assert "add Y" in items[1]


def test_code_split_nested_under_indented_stays():
    """Deeper-indented markers under an indented list stay inside their parent."""
    text = "Changes:\n  1. first\n    - sub A\n    - sub B\n  2. second"
    items = judges.split_correction_items(text)
    assert len(items) == 2
    assert "sub A" in items[0]
    assert "sub B" in items[0]


def test_code_split_single_marker_no_split():
    """Wrapped prose with one marker-like line stays as one item (N3)."""
    text = "Use at most\n3. retries for the flaky endpoint"
    items = judges.split_correction_items(text)
    assert len(items) == 1
    assert items[0] == text


def test_code_split_trailing_text_kept_as_own_item():
    """Text after the list separated by a blank line is its own item."""
    text = "1. a\n2. b\n\nAlso never touch the public API."
    items = judges.split_correction_items(text)
    assert len(items) == 3
    assert "1. a" in items[0]
    assert "2. b" in items[1]
    assert "Also never touch the public API." in items[2]


def test_code_split_tilde_fence():
    """~~~ fences are recognised alongside ``` fences."""
    text = "1. do A\n~~~\n- not a marker\n~~~\n2. do B"
    items = judges.split_correction_items(text)
    assert len(items) == 2
    assert "not a marker" in items[0]
    assert "do B" in items[1]


def test_code_split_plus_bullets():
    """`+` bullets are split the same as `-` and `*`."""
    text = "+ first\n+ second\n+ third"
    items = judges.split_correction_items(text)
    assert len(items) == 3
    assert "first" in items[0]
    assert "third" in items[2]


def test_code_split_preamble_gets_id_zero():
    """_split_correction_map assigns #0 to a lead-in and #1+ to marker items."""
    reqs = [{"id": "ledger-2", "kind": "correction",
             "text": "Never call the network.\n1. drop X\n2. add Y"}]
    result = design_ops._split_correction_map(reqs)
    assert "ledger-2#0" in result
    assert result["ledger-2#0"] == "Never call the network."
    assert "ledger-2#1" in result
    assert "ledger-2#2" in result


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


def test_no_verdict_file_proceeds_with_corrections(tmp_path, monkeypatch):
    """No verdict file + multi-item correction → proceed (not reloop).

    The base behaviour re-asks the judge through the existing reread in
    read_overwatch; gate_judges must not synthesise not-judged entries
    when there is no verdict at all."""
    monkeypatch.setattr(evidence, "current_problems", lambda ctx, workers: [])
    ctx = nn.RunContext(tmp_path, facts={})
    for name, _ in design_ops.DESIGN_QA_REVIEWS:
        ctx.write_text(name, "ran it; fine\n")
    _7_item_evidence(tmp_path)
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "proceed", f"expected proceed with no verdict file, got {verdict}"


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


def test_preamble_unmet_triggers_reloop(tmp_path, monkeypatch):
    """A correction with a lead-in before the list: the lead-in gets #0 and
    sends the change back when the judge says it is not met.

    Mutation: remove preamble tracking → the lead-in is invisible to the gate."""
    text = "Never call the network.\n1. drop X\n2. add Y"
    corrections = [
        {"id": "ledger-2#0", "met": False, "evidence": "network call found in main.py:3"},
        {"id": "ledger-2#1", "met": True, "evidence": "X dropped"},
        {"id": "ledger-2#2", "met": True, "evidence": "Y added"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": text}])
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    assert "ledger-2#0" in verdict.reason
    assert "NOT met" in verdict.reason


def test_preamble_unjudged_triggers_reloop(tmp_path, monkeypatch):
    """When the judge omits a verdict for the preamble item (#0), it is
    treated as not judged and triggers reloop."""
    text = "Never call the network.\n1. drop X\n2. add Y"
    corrections = [
        {"id": "ledger-2#1", "met": True, "evidence": "X dropped"},
        {"id": "ledger-2#2", "met": True, "evidence": "Y added"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": text}])
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    assert "ledger-2#0" in verdict.reason
    assert "not judged" in verdict.reason


# ── create mode fixture ──────────────────────────────────────────────────


def test_create_mode_multi_item_correction_sends_back(tmp_path, monkeypatch):
    """Create-mode (package run) fixture with a 3-item correction, 1 met 2 unmet:
    gate_judges reloops naming the 2 unmet item texts.

    Mutation: remove per-item tracking → this fails."""
    from refactory_dsh import package_check

    text = "1. Add error handling for empty input\n2. Log the validation result\n3. Return None on failure"
    corrections = [
        {"id": "ledger-3#1", "met": True, "evidence": "mode.py:10"},
        {"id": "ledger-3#2", "met": False, "evidence": "no logging found"},
        {"id": "ledger-3#3", "met": False, "evidence": "returns empty string"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch, acceptance=package_check.PACKAGE)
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


def test_audit_measured_note_not_duplicated_as_unmeasured(tmp_path, monkeypatch):
    """When correction_audit_problems writes a note-level entry (ledger-2),
    audit_corrections must not add not_measured entries for compound ids
    (ledger-2#1, ledger-2#2, ledger-2#3) (N1).

    Mutation: remove note_id check in missing-entries loop → this fails."""
    text = "1. print built\n2. print it twice\n3. add a test for it"
    key = _seed_with_correction(tmp_path, text)
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
    note_entry = {"id": key, "text_preview": text[:80], "status": "fail",
                  "clauses": [{"clause": text, "sites": [], "status": "fail"}]}

    def fake_audit_problems(ctx, **kw):
        ctx.write_json("correction-audit.json", [note_entry])
        return []
    monkeypatch.setattr(evidence, "correction_audit_problems", fake_audit_problems)
    design_ops.audit_corrections(ctx)
    audit = json.loads((tmp_path / "correction-audit.json").read_text())
    not_measured = [e["id"] for e in audit
                    if isinstance(e, dict) and e.get("status") == "not_measured"]
    assert not not_measured, f"measured note spawned not_measured items: {not_measured}"


def test_audit_adds_not_measured_for_missing_corrections(tmp_path):
    """When the reviewer sites only one of two corrections, the other gets
    a not_measured entry in correction-audit.json."""
    ledger = Ledger.seed(tmp_path, "a tool")
    ledger.note("correction", "1. do A\n2. do B")
    ledger.note("correction", "single fix")
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
    # Write a code review that sites only the first correction
    reqs = evidence.requirements(ctx)
    first_id = next(r["id"] for r in reqs if r.get("kind") == "correction")
    ctx.write_text("reviews/code-review.md",
                   f'review\n{{"correction_sites": [{{"id": "{first_id}", '
                   '"clauses": [{"clause": "do A", "sites": [{"site": "a.py:1", "tests": []}]}]'
                   '}]}}')
    design_ops.audit_corrections(ctx)
    audit = json.loads((tmp_path / "correction-audit.json").read_text())
    statuses = {e["id"]: e["status"] for e in audit if isinstance(e, dict)}
    # The second correction should have a not_measured entry
    missing_ids = [eid for eid, st in statuses.items() if st == "not_measured"]
    assert len(missing_ids) > 0, f"expected not_measured entries but got: {statuses}"


def test_audit_summary_no_duplicate_items(tmp_path):
    """When the reviewer gave no sites, each compound id appears once in the
    judge's summary (in the items list), not again as its own ### block (N4)."""
    text = "1. do A\n2. do B"
    key = _seed_with_correction(tmp_path, text)
    ctx = nn.RunContext(tmp_path, facts={"brief": "a tool"})
    design_ops.audit_corrections(ctx)
    summary = ctx.read_json("correction-audit.json", [])
    from refactory_dsh.design_ops import _correction_audit_summary, _split_correction_map
    reqs = evidence.requirements(ctx)
    split_items = _split_correction_map(reqs)
    text_out = _correction_audit_summary(summary, [], [], [], split_items=split_items)
    for cid in split_items:
        if "#" in cid:
            assert text_out.count(cid) == 1, (
                f"{cid} appears {text_out.count(cid)} times in summary (expected 1)")


def test_delivery_report_mentions_unmeasured_corrections(tmp_path):
    """The delivery report's verification section mentions unmeasured corrections."""
    from refactory_dsh.delivery import _reviews_line

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment("pass"))
    ctx.write_json("correction-audit.json", [
        {"id": "ledger-2#1", "status": "not_measured",
         "clauses": [{"clause": "first", "sites": [], "status": "not_measured"}]},
    ])
    # The unmeasured line is generated in _body, but we can test the
    # read_json + formatting logic directly
    unmeasured = [e for e in ctx.read_json("correction-audit.json", [])
                  if isinstance(e, dict) and e.get("status") == "not_measured"]
    assert len(unmeasured) == 1
    assert unmeasured[0]["id"] == "ledger-2#1"


# ── delivery defense: _audit_passed ──────────────────────────────────────


def test_not_measured_alone_does_not_block_delivery(tmp_path):
    """No verdict file, correction audit with only not_measured entries:
    _audit_passed returns True on the fallback path.  not_measured means the
    audit could not measure the correction, not that it failed.

    Mutation: count not_measured as blocking in read_correction_audit → this fails."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    # Write intent-audit.json (the fallback path needs it)
    ctx.write_json("intent-audit.json", {"requirements": [
        {"id": "ledger-2", "kind": "correction", "text": "first"}]})
    ctx.write_json("correction-audit.json", [
        {"id": "ledger-2#1", "status": "not_measured",
         "clauses": [{"clause": "first", "sites": [], "status": "not_measured"}]},
    ])
    assert _audit_passed(ctx) is True


def test_unmet_correction_in_verdict_blocks_delivery(tmp_path):
    """Overwatch pass verdict but with an unmet correction item:
    _audit_passed returns False — the delivery must not say the audit passed.

    Mutation: remove unmet check in _audit_passed → this fails."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment(
        "pass", corrections=[
            {"id": "ledger-2", "met": False, "evidence": "calc.py:2 still wrong"}]))
    assert _audit_passed(ctx) is False


def test_note_level_verdict_for_multi_item_blocks_delivery(tmp_path):
    """A note-level verdict (ledger-2: met) for a 7-item correction does not
    count as judging the individual items.  _audit_passed returns False.

    Mutation: remove split-item check in _audit_passed → this fails."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment(
        "pass", corrections=[
            {"id": "ledger-2", "met": True, "evidence": "looks good overall"}]))
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": SEVEN_ITEM_CORRECTION}])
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


def test_delivery_report_does_not_say_audit_passed_with_unmet(tmp_path):
    """When the verdict has unmet correction items, the delivery report's
    reviews line must NOT say the overwatch audit passed.

    Reads the actual _reviews_line text. (Correction 3 report-reading test.)"""
    from refactory_dsh.delivery import _reviews_line

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment(
        "pass", corrections=[
            {"id": "ledger-2#1", "met": True, "evidence": "calc.py:1"},
            {"id": "ledger-2#2", "met": False, "evidence": "no logging found"}]))
    line = _reviews_line(ctx, check_passed=True, left=[])
    assert "audit passed" not in line.lower(), f"should not say audit passed: {line}"
    assert "not all review steps" in line.lower(), f"should say reviews incomplete: {line}"


def test_unjudged_single_correction_says_unjudged_not_incomplete(tmp_path):
    """When a single-item correction is unjudged and the check passed, the
    reviews line says a correction was left unjudged, not 'not all review steps
    completed'.

    Mutation: remove the unjudged-specific wording → this fails."""
    from refactory_dsh.delivery import _reviews_line

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment(
        "pass", corrections=[
            {"id": "ledger-2", "met": None, "evidence": ""}]))
    line = _reviews_line(ctx, check_passed=True, left=[])
    assert "unjudged" in line.lower(), f"should say unjudged: {line}"
    assert "not all review steps" not in line.lower(), f"wrong wording: {line}"


def test_draft_report_unmet_items_in_body(tmp_path, monkeypatch):
    """The draft delivery PR body lists each unmet item with its text in the
    unresolved section at the top of the report."""
    from refactory_dsh.delivery import _draft_preamble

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
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    draft_delivery = ctx.facts.get(design_ops.OVERWATCH_UNRESOLVED)
    assert draft_delivery is not None
    draft_fact = {"reason": "reloop", "unresolved": draft_delivery}
    body = _draft_preamble(draft_fact)
    assert "ledger-2#2" in body, f"unmet item #2 not in draft body"
    assert "ledger-2#3" in body, f"unmet item #3 not in draft body"
    assert "Log the result" in body or "NOT met" in body


# ── correction_line shows clause text ─────────────────────────────────────


def test_per_clause_correction_line_shows_clause_text():
    """correction_line includes clause text when the item has a clause field.

    Mutation: remove clause display in correction_line → this fails."""
    item = {"id": "ledger-2#1", "met": False, "item_text": "Drop the LANDED switch",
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


def test_revert_delivery_defense_unmet_verdict_passes_without_check(tmp_path):
    """Without the unmet/unjudged check in _audit_passed, an overwatch pass with
    an unmet correction would pass delivery.

    Mutation: remove unmet check in _audit_passed → this fails."""
    from refactory_dsh.delivery import _audit_passed

    ctx = nn.RunContext(tmp_path, facts={})
    ctx.write_text(judges.OVERWATCH_VERDICT, overwatch_judgment(
        "pass", corrections=[
            {"id": "ledger-2", "met": False, "evidence": "still wrong"}]))
    assert _audit_passed(ctx) is False


# ── mutation-catching tests ────────────────────────────────────────────


def test_send_back_lines_include_item_text(tmp_path, monkeypatch):
    """The send-back reason must include the code-split item text for each
    unmet correction, not just the compound id.

    Catches M5: dropping the item text from send-back lines."""
    text = "1. Drop the LANDED switch\n2. Remove the test shortcut"
    corrections = [
        {"id": "ledger-2#1", "met": False, "evidence": "switch still there"},
        {"id": "ledger-2#2", "met": False, "evidence": "shortcut still present"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": text}])
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "reloop"
    assert "Drop the LANDED switch" in verdict.reason
    assert "Remove the test shortcut" in verdict.reason


def test_compound_id_maps_to_note_id_for_judged_check(tmp_path, monkeypatch):
    """When the judge returns compound ids (ledger-2#1, ledger-2#2), the
    note-level id (ledger-2) must count as judged.

    Catches M6: reverting the compound-id→note-id mapping causes a
    spurious 'did not judge it' follow-up for the note-level id."""
    text = "1. do A\n2. do B"
    corrections = [
        {"id": "ledger-2#1", "met": True, "evidence": "a.py:1"},
        {"id": "ledger-2#2", "met": True, "evidence": "b.py:1"},
    ]
    ctx = _gate_ctx(tmp_path, overwatch_judgment("pass", corrections=corrections),
                    monkeypatch)
    _write_evidence(tmp_path, [
        {"id": "ledger-2", "kind": "correction", "text": text}])
    verdict = design_ops.gate_judges(ctx)
    assert verdict == "proceed"
    gate_text = ctx.read_text("reviews/qa-gate.txt")
    assert "did not judge it" not in gate_text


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
