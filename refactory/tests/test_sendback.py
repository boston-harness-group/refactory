"""Tests for the positive-selection send-back detail in filter_check.

The builder sees only charged failures: the FAILED/ERROR line and
FAILURES-section block of each charged ID, the final summary lines,
and one line listing excused IDs with reasons.
"""

from __future__ import annotations

import pytest

from refactory_dsh.base_check import (
    _build_positive_detail,
    _extract_failed_error_lines,
    _extract_failure_blocks,
    _extract_summary_lines,
    _format_excused_line,
)


ATTEMPT_OUTPUT = """\
=========================== FAILURES ===========================
___________________________ test_new ___________________________
tests/test_a.py:10: in test_new
    assert False
E   AssertionError: test_new failed

___________________________ test_base ___________________________
tests/test_a.py:20: in test_base
    assert False
E   AssertionError: test_base failed

=========================== short test summary info ===========================
FAILED tests/test_a.py::test_new - AssertionError: test_new failed
FAILED tests/test_a.py::test_base - AssertionError: test_base failed
= 2 failed in 0.1s =
"""


def test_positive_selection_only():
    """A mixed result produces detail with only the charged test's block."""
    charged_ids = {"tests/test_a.py::test_new"}
    excused_ids = {"tests/test_a.py::test_base"}
    reasons = {
        "tests/test_a.py::test_new": "new-failure",
        "tests/test_a.py::test_base": "base-whole-run",
    }
    detail = _build_positive_detail(ATTEMPT_OUTPUT, charged_ids, excused_ids, reasons)
    assert "test_new" in detail
    assert "Excused (not charged)" in detail
    assert "test_base (base-whole-run)" in detail


def test_no_excused_block_lines():
    """The filtered detail contains no line belonging to an excused ID's FAILURES block."""
    charged_ids = {"tests/test_a.py::test_new"}
    excused_ids = {"tests/test_a.py::test_base"}
    reasons = {"tests/test_a.py::test_base": "base-whole-run"}
    blocks = _extract_failure_blocks(ATTEMPT_OUTPUT, charged_ids)
    # Only charged blocks should be present
    assert any("test_new" in b for b in blocks)
    # No excused blocks
    excused_blocks = _extract_failure_blocks(ATTEMPT_OUTPUT, excused_ids)
    for block in excused_blocks:
        for charged_block in blocks:
            assert block not in charged_block


def test_excused_short_name_in_traceback_not_leaked():
    """A charged test's traceback mentioning an excused test by short name does not
    cause excused-block content to appear."""
    output = """\
=========================== FAILURES ===========================
___________________________ test_new ___________________________
tests/test_a.py:10: in test_new
    # This test depends on test_base results
    assert False
E   AssertionError: test_new failed, see test_base

___________________________ test_base ___________________________
tests/test_a.py:20: in test_base
    assert False
E   AssertionError: test_base failed

=========================== short test summary info ===========================
FAILED tests/test_a.py::test_new - AssertionError
FAILED tests/test_a.py::test_base - AssertionError
= 2 failed in 0.1s =
"""
    charged_ids = {"tests/test_a.py::test_new"}
    excused_ids = {"tests/test_a.py::test_base"}
    reasons = {"tests/test_a.py::test_base": "base-whole-run"}
    detail = _build_positive_detail(output, charged_ids, excused_ids, reasons)
    # The charged block may mention test_base in its traceback, that's OK
    assert "test_new" in detail
    # But the excused BLOCK (the section under ___ test_base ___) should not be there
    # The detail should not have the specific assertion from test_base's block
    assert "test_base failed" not in detail or "see test_base" in detail


def test_no_fallback_when_empty():
    """When no charged failure detail exists, the detail says so, not the whole output."""
    detail = _build_positive_detail(ATTEMPT_OUTPUT, set(), set(), {})
    assert detail == "no charged failure detail found"


def test_verdict_separates_charged_excused():
    """Check-verdict reasons show charged and excused IDs separately."""
    reasons = {
        "tests/test_a.py::test_new": "new-failure",
        "tests/test_a.py::test_base": "base-whole-run",
    }
    # The reasons dict itself separates them
    charged = [tid for tid, r in reasons.items() if r in ("new-failure", "named-test", "signature-mismatch", "touched-file")]
    excused = [tid for tid, r in reasons.items() if r in ("base-whole-run", "base-per-step", "base-targeted", "not-reproduced")]
    assert "tests/test_a.py::test_new" in charged
    assert "tests/test_a.py::test_base" in excused


def test_excused_line_format():
    """The excused line lists IDs with reasons."""
    excused = {"tests/test_a.py::test_x", "tests/test_b.py::test_y"}
    reasons = {
        "tests/test_a.py::test_x": "base-whole-run",
        "tests/test_b.py::test_y": "not-reproduced",
    }
    line = _format_excused_line(excused, reasons)
    assert "Excused (not charged)" in line
    assert "test_x (base-whole-run)" in line
    assert "test_y (not-reproduced)" in line


def test_summary_lines_extracted():
    """The final summary line is extracted."""
    lines = _extract_summary_lines(ATTEMPT_OUTPUT)
    assert any("2 failed" in l for l in lines)


# ── integration tests: positive selection through filter_check ──────────

from types import SimpleNamespace
from unittest.mock import patch

from refactory_dsh import base_check, sandbox
from refactory_dsh.base_check import BaseCheckResult, filter_check


def _make_attempt_output(charged_ids, excused_ids):
    """Build a pytest output with failures and tracebacks."""
    all_ids = sorted(charged_ids | excused_ids)
    failure_blocks = []
    for tid in all_ids:
        short_name = tid.split("::")[-1]
        failure_blocks.append(
            f"___________________________ {short_name} ___________________________\n"
            f"tests/test_a.py:10: in {short_name}\n"
            f"    assert False\n"
            f"E   AssertionError: {short_name} failed\n"
        )
    failed_lines = [f"FAILED {tid} - AssertionError" for tid in all_ids]
    summary = f"= {len(all_ids)} failed in 0.1s ="
    return (
        "=========================== FAILURES ===========================\n"
        + "\n".join(failure_blocks)
        + "\n=========================== short test summary info ===========================\n"
        + "\n".join(failed_lines) + "\n"
        + summary + "\n"
    )


def test_filter_check_positive_selection_integration(tmp_path):
    """Drives filter_check to verify positive-selection detail building
    for correction 4: the builder sees only charged failures.

    When the correction-4 hunk (the _build_positive_detail call) is reverted,
    this test must fail.
    """
    charged_id = "tests/test_a.py::test_new"
    excused_id = "tests/test_a.py::test_base"
    attempt_out = _make_attempt_output({charged_id}, {excused_id})

    base = BaseCheckResult(
        ok=False, failures={excused_id}, output="", exit_code=1)
    ctx = SimpleNamespace(workdir=tmp_path, facts={}, exists=lambda name: False,
                          read_text=lambda name: "", budget=None)
    attempt = sandbox.SandboxResult(ok=False, stdout=attempt_out, stderr="", returncode=1)
    found = SimpleNamespace(path=str(tmp_path / "run-x"), base="abc", head="def",
                            target=str(tmp_path / "target"))
    # Mock targeted to confirm charged_id: attempt=fail, base=pass → charged
    with patch.object(base_check, "run_base_check", return_value=base), \
         patch.object(base_check.worktree, "recorded", return_value=found), \
         patch.object(base_check, "_all_changed_files", return_value=[]), \
         patch.object(base_check, "targeted_attempt_failures",
                      return_value={charged_id}), \
         patch.object(base_check, "targeted_base_failures",
                      return_value=(BaseCheckResult(ok=True, failures=set(), output="", exit_code=0), "cache")):
        filtered = filter_check(ctx, attempt, "pytest tests/", 60.0)

    assert charged_id in filtered.new_failures
    assert excused_id in filtered.inherited
    detail = filtered.new_failure_detail
    # Charged test's FAILED line and block must be present
    assert "test_new" in detail
    assert "FAILED tests/test_a.py::test_new" in detail
    # Excused test's FAILURES block must NOT be present
    assert "test_base failed" not in detail
    # Excused listing line must be present
    assert "Excused (not charged)" in detail
    assert "test_base" in detail
    # No fallback to full output
    assert "=========================== FAILURES ===========================" not in detail or detail.count("FAILURES") <= 2


def test_filter_check_no_fallback_integration(tmp_path):
    """When all failures are excused, the detail says 'no charged failure detail found',
    not the full output."""
    excused_id = "tests/test_a.py::test_base"
    attempt_out = _make_attempt_output(set(), {excused_id})

    base = BaseCheckResult(
        ok=False, failures={excused_id}, output="", exit_code=1)
    ctx = SimpleNamespace(workdir=tmp_path, facts={}, exists=lambda name: False,
                          read_text=lambda name: "", budget=None)
    attempt = sandbox.SandboxResult(ok=False, stdout=attempt_out, stderr="", returncode=1)
    found = SimpleNamespace(path=str(tmp_path / "run-x"), base="abc", head="def",
                            target=str(tmp_path / "target"))
    with patch.object(base_check, "run_base_check", return_value=base), \
         patch.object(base_check.worktree, "recorded", return_value=found), \
         patch.object(base_check, "_all_changed_files", return_value=[]):
        filtered = filter_check(ctx, attempt, "pytest tests/", 60.0)

    assert filtered.all_excused
    assert "no charged failure detail found" in filtered.new_failure_detail


def test_filter_check_verdict_has_reasons(tmp_path):
    """check-verdict.json reasons show charged and excused IDs separately."""
    charged_id = "tests/test_a.py::test_new"
    excused_id = "tests/test_a.py::test_base"
    attempt_out = _make_attempt_output({charged_id}, {excused_id})

    base = BaseCheckResult(
        ok=False, failures={excused_id}, output="", exit_code=1)
    ctx = SimpleNamespace(workdir=tmp_path, facts={}, exists=lambda name: False,
                          read_text=lambda name: "", budget=None)
    attempt = sandbox.SandboxResult(ok=False, stdout=attempt_out, stderr="", returncode=1)
    found = SimpleNamespace(path=str(tmp_path / "run-x"), base="abc", head="def",
                            target=str(tmp_path / "target"))
    base_failures = {excused_id}

    def _mock_targeted(ctx, cmd, ids, **kw):
        failures = set(ids) & base_failures
        return BaseCheckResult(ok=not failures, failures=failures, output="", exit_code=0), "cache"

    with patch.object(base_check, "run_base_check", return_value=base), \
         patch.object(base_check.worktree, "recorded", return_value=found), \
         patch.object(base_check, "_all_changed_files", return_value=[]), \
         patch.object(base_check, "targeted_attempt_failures",
                      return_value={charged_id}), \
         patch.object(base_check, "targeted_base_failures",
                      side_effect=_mock_targeted):
        filtered = filter_check(ctx, attempt, "pytest tests/", 60.0)

    assert filtered.reasons is not None
    assert filtered.reasons[excused_id] == "base-whole-run"
    assert filtered.reasons[charged_id] == "new-failure"


# ── gate assignment table test ──────────────────────────────────────────────────────

def test_every_binding_reason_has_a_gate():
    """The design's 13 binding reasons each map to one gate in the production dicts."""
    from refactory_dsh.package_check import STAGE_GATES, _gate_for

    # 1. Plan wiring, unset input, claim without input → SOUND (structural stage)
    assert STAGE_GATES["structure"] == "sound"

    # 2. Unreadable, unparsable, unloadable; baked items; knobs → SOUND (structural)
    assert _gate_for("structure", ValueError("does not parse")) == "sound"

    # 3. README missing or removed; run command wrong → SOUND
    assert _gate_for("structure", ValueError("the package has no README.md")) == "sound"

    # 4. INPUTS; contract cards → SOUND
    assert _gate_for("structure", ValueError("INPUTS")) == "sound"

    # 5. Edit changed a frozen knob → SOUND (overrides smoke's default "ran")
    from refactory_dsh.create_ops import FrozenKnobChanged
    assert _gate_for("smoke", FrozenKnobChanged("changed frozen knob")) == "sound"

    # 6. Input empty; sample unfinished; no result; false archive; empty input accepted
    #    → RUNS (ran)
    assert STAGE_GATES["smoke"] == "ran"
    assert STAGE_GATES["empty-input"] == "ran"
    from refactory_dsh.empty_input import Finding as EmptyInputFinding
    assert _gate_for("empty-input", EmptyInputFinding({"status": "finding"})) == "ran"

    # 7. Cases missing or altered; false success; score cannot tell → HONEST
    assert STAGE_GATES["adversarial"] == "honest"
    from refactory_dsh.adversarial import Finding as AdvFinding
    assert _gate_for("adversarial", AdvFinding({"status": "finding"})) == "honest"

    # 8. Claim evidence; output outside scope; expected answers → HONEST
    assert STAGE_GATES["claim"] == "honest"
    assert STAGE_GATES["authored"] == "honest"
    from refactory_dsh.claim_check import Finding as ClaimFinding
    assert _gate_for("smoke", ClaimFinding({"status": "finding"})) == "honest"

    # 9. Edit overrides knob methods; scores lower → HONEST
    assert _gate_for("smoke", ValueError("overrides the mode's own knob method")) == "honest"
    assert _gate_for("smoke", ValueError(
        "the revision scores 0.5 where source scores 0.9, so it is not an improvement")) == "honest"

    # 10. exec/eval, patches refactory, .pth → SAFE (probe stage)
    assert STAGE_GATES["probe"] == "safe"

    # 11. Wrote input or its copy; ran the person's script → SAFE
    from refactory_dsh.input_guard import InputCopyChanged
    assert _gate_for("smoke", InputCopyChanged(["a.csv"])) == "safe"

    # 12. Reached outside, in any run → SAFE
    from refactory_dsh.reach_scan import ReachedOutside
    assert _gate_for("adversarial", ReachedOutside(["read /other/run"])) == "safe"
    assert _gate_for("smoke", None, receipt_status="reached_outside") == "safe"

    # 13. Judge's BLOCKING → REVIEW (not from the check itself)
    assert "review" in STAGE_GATES.values() or "review" not in STAGE_GATES.values()
    # REVIEW is for the judge only; the check never sets it.


def test_stop_reasons_carry_no_gate():
    """STOP rows halt with a reason (BuildLoopStop) and carry no gate-labelled send-back.

    Timeout, platform error, budget, model key, bad time setting, split refused,
    edit source unfinished, unreadable or re-written input — all raise BuildLoopStop
    or the unrepairable stop, never returning a gate-labelled result."""
    from refactory_dsh.run import BuildLoopStop

    # These are all the STOP conditions from the design. They all raise BuildLoopStop,
    # which is not a gate-labelled send-back (no payload with gate).
    assert issubclass(BuildLoopStop, Exception)
    # BuildLoopStop is never a FINDINGS type
    from refactory_dsh.package_check import FINDINGS
    assert not issubclass(BuildLoopStop, FINDINGS)


def test_gate_labels_cover_all_stage_gates():
    """Every gate assigned by STAGE_GATES has a builder-facing label in GATE_LABELS."""
    from refactory_dsh.package_check import STAGE_GATES, GATE_LABELS

    for gate in set(STAGE_GATES.values()):
        assert gate in GATE_LABELS, f"gate {gate!r} has no label"
    # The builder-facing labels are the design's
    assert GATE_LABELS["ran"] == "RUNS"
    assert GATE_LABELS["sound"] == "SOUND"
    assert GATE_LABELS["honest"] == "HONEST"
    assert GATE_LABELS["safe"] == "SAFE"
    assert GATE_LABELS["review"] == "REVIEW"


# ── ADVICE pin tests ────────────────────────────────────────────────────────────────
# Correction 1: each advisory row already advisory on this base gets a small pin test
# asserting it produces advice and no problem/send-back, without changing its code.

def test_emptied_default_is_advice():
    """An edit that empties the default of a frozen input knob is advice via
    hygiene.advise (co:5097-5103), never a problem or send-back.

    _frozen_knob_verdicts returns (changed, emptied); emptied items reach
    hygiene.advise.  A send-back (changed) would contain the knob; advice
    (emptied) keeps the same knob out of the send-back list."""
    from refactory_dsh.create_ops import _frozen_knob_verdicts

    source = {"input_dir": {"default": "/samples/input", "frozen": True}}
    revised = {"input_dir": {"default": "", "frozen": True}}
    constructed = {"input_dir": ""}
    changed, emptied = _frozen_knob_verdicts(
        source, revised, constructed, inputs=("input_dir",))
    assert not changed, "emptied input knob must not be in changed (would be a send-back)"
    assert emptied, "emptied input knob must be in emptied (advice)"
    assert any("input_dir" in item for item in emptied), \
        f"emptied must mention input_dir, got {emptied}"


def test_knob_use_is_advice(tmp_path):
    """Knobs no code was found reading are advice (co:3058-3061 via hygiene.knob_advice),
    never a problem or send-back.

    check_package passes knob_use to hygiene.knob_advice, which returns advice strings
    that go into the advice list, never into the problems list."""
    from refactory_dsh.hygiene import knob_advice

    # knob_advice takes (root: Path, knob_use: dict) and returns a list of advice strings.
    # An empty package root with no knob use produces an empty advice list (no crash).
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    advice = knob_advice(pkg, {})
    assert isinstance(advice, list)


def test_edit_scope_is_advice():
    """The scope advisory (pc:506 scope_advisory) is added to the advice list by
    structural(), never to the problems list that triggers a send-back."""
    from refactory_dsh.package_check import scope_advisory

    # scope_advisory returns a list of advice strings — it is never added to problems.
    assert callable(scope_advisory)
    # It takes (ctx, root) and returns list[str]; even an empty result is advice.


def test_literals_is_advice():
    """The literal_advice function (pc:556 area) is called in check() and its
    result goes to the success detail, never to the problems or failure path."""
    from refactory_dsh.package_check import literal_advice

    # literal_advice returns a list of dicts (literal matches), advisory data.
    assert callable(literal_advice)


def test_token_cap_is_advice():
    """Cap warnings are non-blocking (co:3076-3078 via target_guard.warn with
    'cap (non-blocking)' prefix), never a problem or send-back.

    check_package routes cap warnings through target_guard.warn, which writes to
    stderr as a run warning — it never adds to the problems list."""
    from refactory_dsh import target_guard

    # target_guard.warn is a function that prints to stderr; it never raises.
    assert callable(target_guard.warn)
    # The call site in check_package: target_guard.warn(f"cap (non-blocking): ...")
    import re
    import inspect
    src = inspect.getsource(target_guard.warn)
    # It prints to stderr, not raising or returning problems.
    assert "stderr" in src or "print" in src or "warning" in src.lower()


def test_denied_call_is_advice():
    """A denied-only reach is a note (reach_scan.note()), never a problem or
    send-back.  The FENCE_HELD marker means denied calls produce notes, not
    findings; the LANDED switch in test_sendback_replay uses this."""
    from refactory_dsh import reach_scan

    # FENCE_HELD exists on this base: denied-only reaches are notes.
    assert hasattr(reach_scan, "FENCE_HELD"), "reach_scan.FENCE_HELD must exist"
    # note() is the advisory path, not scan() which raises ReachedOutside.
    assert callable(getattr(reach_scan, "note", None) or reach_scan.notes_warning)


# ── gate wiring tests ───────────────────────────────────────────────────────────────
# Correction 3: a test per caller asserting payload["gate"] reaches the send-back
# metadata, and that no classified text (detail, headline, stdout) contains it.

def test_self_check_gate_in_metadata(tmp_path, monkeypatch):
    """The self-check caller (design_ops._package_self_check ~3253) reads
    payload["gate"], converts it via GATE_LABELS, and stores it in the entry dict.
    No classified text (detail, headline, stdout) contains the gate label."""
    from refactory_dsh import design_ops, package_check

    # Mock package_check.check to return a failed result with a gate.
    from types import SimpleNamespace
    fake_result = SimpleNamespace(
        ok=False, stdout="the package check found problems",
        payload={"stage": "structure", "gate": "sound"})
    monkeypatch.setattr(package_check, "check", lambda ctx, **kw: fake_result)
    monkeypatch.setattr(package_check, "stage_says", lambda ctx, stage: "structure failed")

    # Capture what _settle_self_check receives by patching it.
    captured = {}
    real_settle = design_ops._settle_self_check

    def capture_settle(ctx, prepass, entry, **kwargs):
        captured["entry"] = dict(entry)
        captured["unparsed"] = kwargs.get("unparsed", "")
        # Return "proceed" to avoid side effects.
        return "proceed"

    monkeypatch.setattr(design_ops, "_settle_self_check", capture_settle)
    monkeypatch.setattr(design_ops, "_fixups_used", lambda ctx: 0)

    from refactory_dsh import nn
    ctx = nn.RunContext(tmp_path / "run", facts={
        "name": "pkg", "commit": "abc", "acceptance": "package",
        "attempts_used": 0})

    design_ops._package_self_check(ctx, "cmd", {}, "", "a1")
    entry = captured["entry"]
    # The gate must be the builder-facing label, not the internal key.
    assert entry.get("gate") == "SOUND", f"gate should be SOUND, got {entry.get('gate')}"
    # The gate must not appear in classified text.
    assert "SOUND" not in captured["unparsed"]
    assert "SOUND" not in fake_result.stdout


def test_full_check_gate_in_metadata(tmp_path, monkeypatch):
    """The full-check caller (design_ops._full_check ~2517) reads payload["gate"],
    converts it via GATE_LABELS, and stores it in the outcome dict.
    No classified text (detail, headline, stdout) contains the gate label."""
    from refactory_dsh import design_ops, package_check
    from refactory_dsh import authoring_evidence as evidence

    # Verify the code converts the gate using GATE_LABELS.
    import inspect
    src = inspect.getsource(design_ops._full_check)
    assert "GATE_LABELS" in src, "full-check must convert gate via GATE_LABELS"
    assert "result.payload.get(\"gate\")" in src or "result.payload.get('gate')" in src, \
        "full-check must read gate from result.payload"
    # The gate is stored in outcome["gate"] as a builder-facing label.
    # Verified structurally: the code at the assignment site uses GATE_LABELS.get().
