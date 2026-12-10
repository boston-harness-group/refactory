"""An edit's and a create's ending in plain words: rounded scores, "not measured" for a
score that was not taken, and no advisory line a new user cannot act on."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from refactory_dsh import ending, empty_input, interactive, live
from refactory_dsh.hygiene import _unfrozen_speed_knob_advice


def _edit_run(tmp_path: Path, *, before, after, passed: int, total: int, regressed=None,
              note: str = "") -> Path:
    """A finished edit's run folder as the spine leaves it (`ending.ending` reads it)."""
    run = tmp_path / "run"
    (run / ".refactory").mkdir(parents=True)
    smoke_dir = tmp_path / "smoke"
    smoke_dir.mkdir()
    (smoke_dir / "item_records.json").write_text(json.dumps(
        [{"id": f"i{n}", "passed": n < passed, "score": 1.0 if n < passed else 0.0}
         for n in range(total)]))
    (run / "smoke.json").write_text(json.dumps({"workdir": str(smoke_dir), "scored": True}))
    (run / ".refactory" / "spine-status.json").write_text(json.dumps({"status": "done"}))
    (run / ".refactory" / "run-config.json").write_text(json.dumps({"mode": "default_pack/edit"}))
    (run / "facts.json").write_text(json.dumps({
        "name": "game24_pack", "revision_of": "game24_pack/solve", "install_result": "installed",
        "before_score": before, "after_score": after, "regressed": regressed,
        "revision_note": note, "smoke_score": after, "smoke_ok": True}))
    return run


def test_an_edit_says_its_comparison_in_plain_words(tmp_path):
    """bench rc5: "score before None, after 0.6666666666666666 (…one sample of a model
    call is not a score to refuse a revision on)" and "checks scored 0.6666666666666666"."""
    run = _edit_run(tmp_path, before=None, after=2 / 3, passed=2, total=3,
                    note="one sample of a model call is not a score to refuse a revision on")
    text = ending.ending(run)
    assert "  Compared: before: not measured · after: 0.67 (2 of 3)" in text
    assert "checks scored 0.67" in text
    assert "0.666" not in text and "None" not in text
    assert "one sample of a model call" not in text, "the note explains only a regression"


def test_a_regression_says_so_with_its_reason(tmp_path):
    run = _edit_run(tmp_path, before=1.0, after=1 / 3, passed=1, total=3, regressed=True,
                    note="allowed by --allow-regression")
    assert ("  Compared: before: 1 · after: 0.33 (1 of 3) · regressed (allowed by "
            "--allow-regression)") in ending.ending(run)


def test_the_run_summary_rounds_its_score(tmp_path):
    run = _edit_run(tmp_path, before=None, after=2 / 3, passed=2, total=3)
    summary = interactive.run_summary(run)
    assert "checks scored 0.67" in summary and "0.666" not in summary


def test_an_empty_input_check_that_does_not_apply_is_not_printed():
    receipt = {"mode": "game24_pack/solve", "status": "not_applicable",
               "reason": "the mode declares no input the check can empty: no declared input "
                         "(--input or required knob) is a knob of the mode, and no data node "
                         "reads a source_path"}
    assert empty_input.warning(receipt) == ""
    # One the person can act on is still said.
    assert "inconclusive" in empty_input.warning({**receipt, "status": "inconclusive"})


def test_an_unfrozen_retry_setting_is_a_tip_naming_the_line(tmp_path):
    source = ("from refactory_dsh.nn import Knob\n"
              "class M:\n"
              "    def declare(self):\n"
              "        return {'attempts': Knob(3, description='retry attempts per item')}\n")
    path = tmp_path / "mode.py"
    path.write_text(source)
    [tip] = _unfrozen_speed_knob_advice({path: ast.parse(source)})
    assert tip == ("Tip: the 'attempts' setting can be tuned by optimize; to keep it fixed, "
                   "mark it frozen=True in mode.py:4")
    # As the run's end lists it: a tip, not a warning, with no "package check (advice)".
    run = tmp_path / "run"
    (run / ".refactory").mkdir(parents=True)
    live.emit(run, "run_warning", node_id="check", state="warning",
              summary=f"refactory: run warning: package check (advice): {tip}")
    assert interactive.run_warnings(run) == (
        "  Tip: the 'attempts' setting can be tuned by optimize; to keep it fixed, "
        "mark it frozen=True in mode.py:4")
