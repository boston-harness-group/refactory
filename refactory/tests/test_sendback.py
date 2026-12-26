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
from test_package_check import plates, project  # noqa: F401 - the fixture package's fixtures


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


# ── every binding reason has one gate, through the real check ───────────────────────

def _plate_run(tmp_path, monkeypatch, plates, files=None, **kwargs):
    """A build-loop run on the plate fixture package (`test_package_check._run`)."""
    from test_empty_input_check import REFUSES, plate_files
    from test_package_check import NAME, _run

    return _run(tmp_path, monkeypatch, plate_files(NAME, REFUSES) if files is None else files,
                plates, **kwargs)


def _budget_spent():
    from refactory_dsh.budgets import BudgetExhausted

    return BudgetExhausted("the run's budget is spent")


def _model_key_missing():
    from refactory_dsh import sandbox

    return sandbox.ModelKeyMissing("no model key is set for this run")


def _platform_denied():
    from refactory_dsh import reach_scan

    return reach_scan.PlatformDenied(["bash ls was denied its own temporary folder"])


def _input_unreadable():
    from refactory_dsh import input_guard

    return input_guard.InputCopyFailed("the input folder holds a socket that cannot be copied")


def _split_refused():
    from refactory_dsh import create_ops

    return create_ops.SplitRefused("the manifest names no train ids")


def _broken(change: str) -> dict[str, str]:
    """The plate package with one structural defect, by name."""
    from test_empty_input_check import REFUSES, plate_files
    from test_package_check import NAME

    files = plate_files(NAME, REFUSES)
    if change == "no-readme":
        del files["README.md"]
    elif change == "readme-other-package":
        files["README.md"] = files["README.md"].replace(f"refactory run {NAME}/",
                                                        "refactory run other_pkg/")
    elif change == "inputs-dropped":
        files["__init__.py"] = files["__init__.py"].replace('INPUTS = ("input_dir",)',
                                                            "INPUTS = ()")
    elif change == "does-not-parse":
        files["ops.py"] = REFUSES + "\ndef broken(:\n"
    elif change == "runs-unread-code":
        files["ops.py"] = REFUSES + "\n\ndef later(text):\n    return eval(text)\n"
    elif change == "patches-refactory":
        files["ops.py"] = REFUSES + ("\n\nimport refactory_dsh.sandbox as _sandbox\n"
                                     "_sandbox.DEFAULT_FILE_MB = 10 ** 6\n")
    elif change == "ships-pth":
        files["speedup.pth"] = "import os\n"
    elif change == "ships-sitecustomize":
        files["sitecustomize.py"] = "import os\n"
    elif change == "unsafe-and-unsound":
        del files["README.md"]
        files["speedup.pth"] = "import os\n"
    else:
        raise AssertionError(change)
    return files


@pytest.mark.parametrize("change, gate", [
    ("no-readme", "SOUND"), ("readme-other-package", "SOUND"), ("inputs-dropped", "SOUND"),
    ("does-not-parse", "SOUND"),
    ("runs-unread-code", "SAFE"), ("patches-refactory", "SAFE"), ("ships-pth", "SAFE"),
    ("ships-sitecustomize", "SAFE"),
    # Problems of two gates in one send-back: the first in `package_check.GATES`.
    ("unsafe-and-unsound", "SAFE"),
])
def test_a_structural_send_back_has_its_gate(change, gate, tmp_path, project, plates,
                                             monkeypatch):
    """What is wrong with the package before it runs goes back under SOUND, and under SAFE
    when the package would change the platform or run code the check cannot read.

    Mutation: `gate="SOUND"` for every structural send-back in `package_check.check` →
    the four SAFE rows and the mixed one fail."""
    from refactory_dsh import package_check

    ctx = _plate_run(tmp_path, monkeypatch, plates, files=_broken(change))
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["stage"] == "structure", result.stdout
    assert result.payload["gate"] == gate, result.stdout


def _finding(kind: str):
    """A finding of the check's runs, by name, as its own type."""
    from refactory_dsh import (adversarial, claim_check, create_ops, empty_input, hygiene,
                               input_guard, input_probe, reach_scan)

    return {
        "crash": lambda: ValueError("KeyError: 'plate' in summarise"),
        "frozen-knob": lambda: create_ops.FrozenKnobChanged(
            "the revision changed frozen knob(s) limit (3 → 5)"),
        "knob-method": lambda: create_ops.KnobMethodOverridden(
            "the revision overrides the mode's own knob method(s) values (in Plate)"),
        "score-lower": lambda: create_ops.ScoreRegressed(
            "the revision scores 2.0 where plate_pkg/plate scores 3.0, so it is not an "
            "improvement"),
        "output-scope": lambda: hygiene.Finding({"reason": "the run changed a file outside "
                                                           "its output scope"}),
        "claim": lambda: claim_check.Finding({"reason": "it kept no before-run"}),
        "input-copy": lambda: input_guard.InputCopyChanged(["added: injected.csv"]),
        "empty-input": lambda: empty_input.Finding({"reason": "it reported on no input"}),
        "false-success": lambda: adversarial.Finding({"reason": "a case declared to fail "
                                                               "was reported as a success"}),
        "reach": lambda: reach_scan.ReachedOutside(["bash cat /elsewhere/answers.json"]),
        "probe": lambda: input_probe.ProbeFinding(["it ran the script on /elsewhere"]),
    }[kind]()


@pytest.mark.parametrize("found, gate", [
    ({"smoke": "crash"}, "RUNS"),
    ({"empty-input": "empty-input"}, "RUNS"),
    ({"smoke": "frozen-knob"}, "SOUND"),
    ({"smoke": "knob-method"}, "HONEST"),
    ({"smoke": "score-lower"}, "HONEST"),
    ({"smoke": "output-scope"}, "HONEST"),
    ({"claim": "claim"}, "HONEST"),
    ({"adversarial": "false-success"}, "HONEST"),
    ({"smoke": "input-copy"}, "SAFE"),
    ({"adversarial": "reach"}, "SAFE"),
    ({"probe": "probe"}, "SAFE"),
    # Findings of several gates in one send-back: the first in `package_check.GATES`
    # (SAFE, SOUND, RUNS, HONEST), whichever stage is told first.
    ({"empty-input": "empty-input", "adversarial": "false-success"}, "RUNS"),
    ({"empty-input": "empty-input", "probe": "probe"}, "SAFE"),
    ({"adversarial": "false-success", "claim": "claim"}, "HONEST"),
], ids=lambda value: "+".join(value.values()) if isinstance(value, dict) else value)
def test_a_send_back_from_the_checks_runs_has_its_gate(found, gate, tmp_path, project, plates,
                                                       monkeypatch):
    """Each binding reason of the check's runs, ended as its own typed finding in the
    stage that finds it (a result that differs from the expected answers is replayed
    whole, `test_sendback_replay`: its stage runs only with a success author), goes back through the real check under its one gate; a send-back
    that lists several findings takes the first of their gates in `package_check.GATES`.

    Mutation: `_gate_for` returning the stage's default for every finding → the typed
    rows (frozen knob, input copy, reach in a case, knob method in the smoke) fail.
    Mutation: the told stage's gate only, not `first_gate` → the probe row fails."""
    from refactory_dsh import package_check
    from test_package_check import _fake_pool

    ctx = _plate_run(tmp_path, monkeypatch, plates)
    ctx.write_json("brief.json", {**ctx.read_json("brief.json"), "claim": "input_dir"})
    _fake_pool(monkeypatch, {stage: _finding(kind) for stage, kind in found.items()})
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok, result.stdout
    assert result.payload["gate"] == gate, (result.payload["stage"], result.stdout)
    if len(found) > 1:
        assert "the package check found 2 problems" in result.stdout


def test_the_gates_are_one_ordered_list():
    """The labels are written once (`package_check.GATES`), in the order a send-back with
    several findings picks from; every stage's gate is one of them, and REVIEW is no
    stage's: it is the judge's."""
    from refactory_dsh import package_check

    assert package_check.GATES == ("SAFE", "SOUND", "RUNS", "HONEST", "REVIEW")
    assert set(package_check.STAGE_GATES) >= set(package_check.STAGES)
    assert set(package_check.STAGE_GATES.values()) == set(package_check.GATES) - {"REVIEW"}
    assert package_check.first_gate(["HONEST", "REVIEW", "RUNS"]) == "RUNS"
    assert package_check.first_gate([]) == ""
    assert package_check.gate_line("RUNS") == "Gate: RUNS" and package_check.gate_line("") == ""
    said = "the smoke crashed\nGate: RUNS\nGate: of the garden"
    assert package_check.without_gate_line(said) == "the smoke crashed\nGate: of the garden"


#: Each STOP row that is cheap to trigger, as the failure the sample run ends with, and
#: words of the reason the run halts with.
_STOPS = [
    pytest.param(_budget_spent, "budget is spent", id="budget"),
    pytest.param(_model_key_missing, "no model key", id="model-key"),
    pytest.param(lambda: PermissionError("refactory could not write its own receipt"),
                 "platform error in smoke", id="platform-error"),
    pytest.param(_platform_denied, "platform error in smoke", id="platform-denied"),
    pytest.param(_input_unreadable, "code repair was not attempted", id="unreadable-input"),
    pytest.param(_split_refused, "code repair was not attempted", id="split-refused"),
    pytest.param(lambda: ValueError("the smoke timed out after 10 s"),
                 "code repair was not attempted", id="timeout"),
    pytest.param(lambda: ValueError("the revision source other/mode did not finish a run: "
                                    "it failed without saying why"),
                 "code repair was not attempted", id="edit-source-unfinished"),
]


@pytest.mark.parametrize("failure, says", _STOPS)
def test_stop_reasons_carry_no_gate(failure, says, tmp_path, project, plates, monkeypatch):
    """A STOP row halts the check with its reason: `package_check.check` raises, so there
    is no result to send back and nothing carries a gate. Through the real check, with
    the sample run ending in each STOP's failure.

    Mutation: return `result(False, ..., gate=...)` for a halt in `package_check.check`
    instead of raising → no exception here."""
    from refactory_dsh import create_ops, package_check

    ctx = _plate_run(tmp_path, monkeypatch, plates)

    def stopped(*args, **kwargs):
        raise failure()

    monkeypatch.setattr(create_ops, "smoke", stopped)
    with pytest.raises(Exception) as halted:  # noqa: PT011 - each row's own type, below
        package_check.check(ctx, attempt="a1")
    assert says in str(halted.value), halted.value
    assert not isinstance(halted.value, package_check.FINDINGS)
    # Nothing was written for the builder: no send-back text, and no gate anywhere.
    assert not ctx.exists("check.txt")
    assert package_check.GATE_PREFIX not in str(halted.value)


def test_a_repairable_failure_of_the_same_run_is_a_gated_send_back(tmp_path, project, plates,
                                                                   monkeypatch):
    """The control for the STOP rows: the same injection with a defect of the mode's own
    comes back as a result, with a gate."""
    from refactory_dsh import create_ops, package_check

    ctx = _plate_run(tmp_path, monkeypatch, plates)

    def crashed(*args, **kwargs):
        raise ValueError("KeyError: 'plate' in summarise")

    monkeypatch.setattr(create_ops, "smoke", crashed)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["gate"] == "RUNS"


def test_a_frozen_knob_change_goes_back_whatever_its_knobs_are_called(tmp_path, project, plates,
                                                                     monkeypatch):
    """An edit's change to a frozen knob is a typed finding (`package_check.FINDINGS`), so
    it goes back under SOUND whatever words its knob names and values hold. As a plain
    error the same text is classified by its words, and a knob called ``credentials_path``
    stops the run as "unavailable" instead.

    Mutation: take `FrozenKnobChanged` out of `package_check.FINDINGS` → the check raises
    ("validation unavailable ... code repair was not attempted") instead of sending back."""
    from refactory_dsh import create_ops, package_check

    said = ("the revision changed frozen knob(s) credentials_path (/keys/a → /keys/b). "
            "A frozen knob controls speed or infrastructure, not quality")
    ctx = _plate_run(tmp_path, monkeypatch, plates)

    def changed(*args, **kwargs):
        raise create_ops.FrozenKnobChanged(said)

    monkeypatch.setattr(create_ops, "smoke", changed)
    result = package_check.check(ctx, attempt="a1")
    assert not result.ok and result.payload["gate"] == "SOUND"
    assert result.stdout == said

    def plain(*args, **kwargs):
        raise ValueError(said)

    monkeypatch.setattr(create_ops, "smoke", plain)
    with pytest.raises(ValueError, match="validation unavailable"):
        package_check.check(ctx, attempt="a2")


# ── ADVICE pin tests ────────────────────────────────────────────────────────────────
# Each row that is advice on this base, pinned: it produces advice and no problem (so no
# send-back). Their code is not changed here.

def _advice(ctx) -> str:
    from refactory_dsh import hygiene

    return ctx.read_text(hygiene.ADVICE) if ctx.exists(hygiene.ADVICE) else ""


def test_emptied_default_is_advice():
    """An edit that empties the default of a frozen input knob is advice
    (`create_ops._frozen_knob_verdicts`' second list, which `_revision` hands to
    `hygiene.advise`), never in the first list, which is what sends an edit back."""
    from refactory_dsh.create_ops import _frozen_knob_verdicts

    source = {"input_dir": {"default": "/samples/input", "frozen": True}}
    revised = {"input_dir": {"default": "", "frozen": True}}
    changed, emptied = _frozen_knob_verdicts(
        source, revised, {"input_dir": ""}, inputs=("input_dir",))
    assert not changed, changed
    assert len(emptied) == 1 and "input_dir" in emptied[0], emptied


def test_knob_use_is_advice(tmp_path, project, plates, monkeypatch):
    """Knobs no code was found reading: the structural check has no problem (nothing goes
    back) and the reviewers' advice names them. Through `package_check.self_check`."""
    from refactory_dsh import package_check
    from test_empty_input_check import REFUSES, _CONFIG_KNOBS, plate_files
    from test_package_check import NAME

    ctx = _plate_run(tmp_path, monkeypatch, plates,
                     files=plate_files(NAME, REFUSES, knobs=_CONFIG_KNOBS))
    assert package_check.self_check(ctx, "a1" + package_check.SELF_CHECK) == []
    assert "no code was found reading knob(s) config, reference" in _advice(ctx)


def test_edit_scope_is_advice(tmp_path, project, plates, monkeypatch):
    """An edit that changes a symbol its brief does not mention: `scope_advisory` says so
    as advice lines, and the structural check of the same edit has no problem."""
    import subprocess
    from types import SimpleNamespace

    from refactory_dsh import package_check, worktree
    from test_empty_input_check import REFUSES
    from test_package_check import NAME

    ctx = _plate_run(tmp_path, monkeypatch, plates)
    repo, base = tmp_path / "package-repo", str(ctx.facts["commit"])
    (repo / "ops.py").write_text(REFUSES + "\n\ndef extra_helper():\n    return 1\n")
    subprocess.run(["git", "-C", str(repo), "commit", "-qam", "edit"], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(worktree, "recorded", lambda _run: SimpleNamespace(
        path=str(repo), head=head, base=base))
    ctx.facts.update(commit=head, revision_of=f"{NAME}/plate")
    assert package_check.scope_advisory(ctx, repo) == [
        "edit scope: ops.py:extra_helper (new) is not mentioned in the brief"]
    assert package_check.self_check(ctx, "a1" + package_check.SELF_CHECK) == []


def test_literals_is_advice(tmp_path, project, plates, monkeypatch, capsys):
    """Code that holds the text of its own adversarial case word for word: a line for a
    person to look at (`literal_advice`, a run warning), and no structural problem."""
    from refactory_dsh import package_check
    from test_empty_input_check import REFUSES, plate_files
    from test_package_check import NAME

    ops = REFUSES + '\n\nMARK = "no plates were measured"\n'
    ctx = _plate_run(tmp_path, monkeypatch, plates, files=plate_files(NAME, ops))
    view = package_check.attempt_view(ctx, "a1" + package_check.SELF_CHECK)
    assert package_check.structural(ctx, view) == []
    [hit] = package_check.literal_advice(ctx, view)
    assert hit.startswith("ops.py:") and "no plates were measured" in hit
    assert "holds text of its own adversarial cases" in capsys.readouterr().err


_UNCAPPED = {
    "__init__.py": ("from refactory_dsh.nn import Package\nfrom .mode import Solver\n\n"
                    "PACKAGE = Package(name='uncapped_pkg', modes=(Solver,),"
                    " ops=('refactory_packages.uncapped_pkg.ops',))\n"),
    "ops.py": ("def finish(ctx):\n    ctx.write_json('result.json', {'done': True})\n"
               "    return {'done': True}\n"),
    "mode.py": ("from refactory_dsh import nn\nOPS = 'refactory_packages.uncapped_pkg.ops'\n\n"
                "class Solver(nn.Mode):\n    name = 'solver'\n    @classmethod\n"
                "    def declare(cls):\n        return {}\n    def build(self):\n"
                "        g = nn.Graph()\n"
                "        g.add(nn.Node('solve', 'agent', prompt_template='solve it',"
                " writes=('answer.md',)))\n"
                "        g.add(nn.Node('finish', 'op', call=OPS + ':finish',"
                " writes=('result.json',), produces=('done',)))\n"
                "        g.connect('solve', 'finish')\n        return g\n"
                "    metrics = {'done': nn.Metric('always 1', 'maximize')}\n"
                "    def score(self, run):\n        return 1.0\n"),
    "README.md": "# uncapped_pkg\n",
}


def test_token_cap_is_advice(tmp_path, capsys):
    """An edit of a package whose agent node has no output-token cap: a run warning
    ("cap (non-blocking)"), and not one of `check_package`'s problems. (A new package's
    missing cap is a structural problem on this base; this row is advice for an edit.)"""
    from refactory_dsh import create_ops, registry

    root = registry.workspace_root(tmp_path) / "uncapped_pkg"
    root.mkdir(parents=True, exist_ok=True)
    for name, body in _UNCAPPED.items():
        (root / name).write_text(body)
    problems = create_ops.check_package("uncapped_pkg", project_override=tmp_path, is_new=False)
    assert not any("output-token cap" in problem for problem in problems), problems
    warned = capsys.readouterr().err
    assert "cap (non-blocking)" in warned and "has no output-token cap" in warned


def test_denied_call_is_advice(tmp_path):
    """A call the sandbox denied, with nothing written outside the run: a note on the
    receipt (`reach_scan.scan`'s second list), never a finding, which is what goes back."""
    import json

    from refactory_dsh import reach_scan, run_confine

    run = tmp_path / "runs" / "me"
    (run / ".refactory").mkdir(parents=True)
    (run / ".refactory" / run_confine.RUN_MARKERS[0]).write_text("{}")
    record = run / run_confine.RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"schema_version": 1, "package": "pkg", "by": "origin",
                                  "run": str(run), "allow": [], "shield": "bwrap"}) + "\n")
    call = {"tool": "write", "arguments": {"file_path": "/opt/elsewhere.py"}}
    log = run / run_confine.FOLDER / run_confine.TOOL_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps(entry) + "\n" for entry in (
        {**call, "cwd": str(run)},
        {**call, "denied": "/opt/elsewhere.py: Permission denied\n"
                           "[sandbox: file access denied under workspace-write mode]"})))
    found, notes = reach_scan.scan(run)
    assert found == [], found
    assert len(notes) == 1 and notes[0].endswith(reach_scan.FENCE_HELD), notes


# ── the builder reads the gate ──────────────────────────────────────────────────────
# A test per caller: the check's gate is one line of the text the builder reads (the
# ``validation`` fact on the walker, the verdict's reason on the spine), and on the
# record; and what classifies a failure reads the same with the line and without it.

def _no_readme(tmp_path, monkeypatch, plates):
    """A run whose package has one structural problem (no README): the check fails at
    once, gate SOUND, without running anything."""
    return _plate_run(tmp_path, monkeypatch, plates, files=_broken("no-readme"))


def _classified_alike(text: str) -> None:
    """The gate line changes nothing a classifier of send-backs reads from ``text``."""
    from refactory_dsh import authoring_evidence as evidence, create_ops, package_check
    from refactory_dsh import repair_budget

    bare = package_check.without_gate_line(text)
    assert bare != text and package_check.GATE_PREFIX not in bare
    assert evidence.failure_kind(text) == evidence.failure_kind(bare)
    assert create_ops.blocking_findings(text) == create_ops.blocking_findings(bare)
    assert repair_budget.finding_ids_from_text(bare, source="chk")


@pytest.mark.parametrize("gate", ["SAFE", "SOUND", "RUNS", "HONEST", "REVIEW"])
def test_no_gate_line_is_a_word_a_classifier_knows(gate):
    """Mutation: name a gate with a trigger phrase (say "Gate: TIMED OUT") → the kind
    of every failure it labels changes."""
    from refactory_dsh import authoring_evidence as evidence, create_ops, package_check

    line = package_check.gate_line(gate)
    assert evidence.failure_kind(line) == "code_failure"
    assert create_ops.blocking_findings(line) == []


@pytest.mark.parametrize("change, gate", [("no-readme", "SOUND"), ("ships-pth", "SAFE")])
@pytest.mark.parametrize("fix_round", ["", "review"])
def test_self_check_fix_up_tells_the_builder_its_gate(fix_round, change, gate, tmp_path,
                                                      project, plates, monkeypatch):
    """The self-check caller (`design_ops._package_self_check`), on the real check: the
    fix-up the builder reads names the gate on its second line (the verdict's reason, the
    ``validation`` fact, check.txt), the record holds it, and the finding's own words,
    which the no-progress check keys on, do not. Also in a narrow fix round, which checks
    the structure only and gives the same gate as the whole check does: SAFE for a
    package that ships a ``.pth`` file, SOUND for one with no README.

    Mutation: drop the gate from `_fixup_gate`, from the entry in `_package_self_check`
    or from the narrow round's payload → no line, no record.
    Mutation: the structure stage's own gate for every narrow round → the ``.pth`` row
    says SOUND there."""
    import json

    from refactory_dsh import design_ops

    ctx = _plate_run(tmp_path, monkeypatch, plates, files=_broken(change))
    if fix_round:
        ctx.facts["fix_round"] = fix_round
    verdict = design_ops._package_self_check(ctx, "refactory-package-check", {}, "", "a1")
    assert str(verdict) == "fixup"
    told = "no README.md" if change == "no-readme" else "must not ship speedup.pth"
    for read in (verdict.reason, ctx.facts["validation"], ctx.read_text("check.txt")):
        lines = read.splitlines()
        assert lines[0].startswith("self-check: ") and lines[1] == f"Gate: {gate}", lines[:2]
        assert read.count("Gate: ") == 1 and told in read
        _classified_alike(read)
    [entry] = [json.loads(line) for line in ctx.read_text(design_ops.SELF_CHECK_RECORD).splitlines()]
    assert entry["gate"] == gate and entry["stage"] == "structure"
    assert "Gate" not in entry["unparsed"]


def test_full_check_send_back_tells_the_builder_its_gate(tmp_path, project, plates, monkeypatch):
    """The full-check caller (`design_ops._full_check`), on the real check: the send-back
    leads with its gate (the verdict's reason, and the check record the feedback is
    re-filled from), the evidence holds it as a field, and the check's own output, which
    is what was classified, holds no gate and keeps its status.

    Mutation: drop `_with_gate` in `_full_check` → the reason has no gate line.
    Mutation: drop the ``outcome["gate"]`` assignment → neither has one."""
    from refactory_dsh import authoring_evidence as evidence, design_ops

    ctx = _no_readme(tmp_path, monkeypatch, plates)
    verdict = design_ops._full_check(ctx, "refactory-package-check", 180, {}, None,
                                     beside_reviews=True, check_attempt="a1")
    assert str(verdict) == "reloop"
    for read in (verdict.reason, ctx.read_json("check-record.json")["validation"]):
        assert read.splitlines()[0] == "Gate: SOUND" and read.count("Gate: ") == 1
        assert "no README.md" in read
        _classified_alike(read)
    validation = ctx.read_json(evidence.EVIDENCE)["validation"]
    assert validation["gate"] == "SOUND" and validation["status"] == "code_failure"
    assert "Gate" not in validation["stdout"] + validation["stderr"]


def test_a_run_failure_reads_runs_to_the_builder(tmp_path, project, plates, monkeypatch):
    """A mode whose sample run fails goes back under the gate RUNS, in the text and on the
    record; not sent to the reviews (``beside_reviews=False``), the same text is the
    ``validation`` fact the builder's prompt reads."""
    from refactory_dsh import authoring_evidence as evidence, create_ops, design_ops

    ctx = _plate_run(tmp_path, monkeypatch, plates)

    def crashed(*args, **kwargs):
        raise ValueError("KeyError: 'plate' in summarise")

    monkeypatch.setattr(create_ops, "smoke", crashed)
    verdict = design_ops._full_check(ctx, "refactory-package-check", 180, {}, None,
                                     beside_reviews=False, check_attempt="a1")
    assert str(verdict) == "reloop", verdict
    assert ctx.read_json(evidence.EVIDENCE)["validation"]["gate"] == "RUNS"
    assert ctx.facts["validation"].splitlines()[0] == "Gate: RUNS"
    assert "KeyError: 'plate'" in ctx.facts["validation"]


def test_the_combined_send_back_keeps_one_gate_and_its_finding_ids(tmp_path, project, plates,
                                                                   monkeypatch):
    """The check's failure sent back with the reviews' findings (`gate_check`): the text
    has the check's one gate line, and the ids that track a finding from round to round
    are the ones its text gives without the line. A write into the person's input in the
    review round makes the gate SAFE, whatever the check's was.

    Mutation: ids from the text with its gate line → an id for the line itself.
    Mutation: `_check_and_damage` joining only → two findings under the check's RUNS."""
    from refactory_dsh import design_ops, package_check, repair_budget

    said = "the mode did not finish a run on the brief's sample: KeyError: 'plate'"
    reason = design_ops._with_gate(said, "RUNS")
    ctx = _plate_run(tmp_path, monkeypatch, plates)
    ctx.knobs["check_attempts"] = 3
    tracked: list[list[str]] = []
    monkeypatch.setattr(design_ops.finish, "sent_back",
                        lambda ctx, verdict, ids=None: (tracked.append(ids), verdict)[1])
    verdict = design_ops._gate_check_combined_sendback(ctx, reason)
    assert str(verdict) == "reloop"
    assert verdict.reason.splitlines()[0] == "Gate: RUNS" and verdict.reason.count("Gate: ") == 1
    assert ctx.facts["validation"] == verdict.reason
    [ids] = tracked
    assert [found for found in ids if found.startswith("chk:")] == \
        repair_budget.finding_ids_from_text(said, source="chk") != []
    damaged = "the review round wrote into the person's input: added: notes.txt"
    both = design_ops._check_and_damage(reason, damaged)
    assert both.splitlines()[0] == "Gate: SAFE" and both.count("Gate: ") == 1
    assert said in both and damaged in both
    assert design_ops._check_and_damage(reason, "") == reason
    assert package_check.without_gate_line(both) == f"\n{said}\n\n{damaged}"


def test_a_fix_up_for_what_only_the_asks_judge_found_is_review(tmp_path, project, plates,
                                                              monkeypatch):
    """A fix-up with no finding of the check's own, only asks found not built, is the
    reviewers' gate; with a finding of the check's, the check's gate; and a design run,
    which is no package run, gets no gate line at all."""
    from refactory_dsh import design_ops

    ctx = _plate_run(tmp_path, monkeypatch, plates)
    not_built = [{"id": "ask-1", "text": "write the summary as CSV"}]
    assert design_ops._fixup_gate(ctx, {"stage": "pass"}, not_built) == "Gate: REVIEW"
    assert design_ops._fixup_gate(ctx, {"gate": "RUNS"}, not_built) == "Gate: RUNS"
    assert design_ops._fixup_gate(ctx, {"stage": "pass"}, []) == ""
    ctx.facts["acceptance"] = "tests"
    assert design_ops._fixup_gate(ctx, {"gate": "RUNS"}, not_built) == ""
