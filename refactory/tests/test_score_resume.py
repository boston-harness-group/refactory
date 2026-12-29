"""A run is not resumed across a change of what its Task scores: its launch snapshot holds
a digest of the Task's code (`profiles.resolve`), and the refusal names the Task."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from refactory_dsh import profiles
from refactory_dsh import task as task_module
from refactory_dsh.loop import Loop, LoopError
from refactory_dsh.objective import Metric, Objective

import test_objective_loop as harness
from test_skillopt import MODE_ID, _patch_mode


class Rescored(harness.LevelTask):
    """The same Task under the same name, from another file, optimizing another metric."""

    metrics = {**harness.LevelTask.metrics, "share": Metric("the share right", "maximize")}
    objective = Objective(primary="share")


def _resume(tmp_path: Path) -> Loop:
    with _patch_mode(harness.LevelMode):
        loop = Loop(MODE_ID, harness._config(tmp_path, resume=True), project=Path("."))
        loop.init()
    return loop


def test_a_resume_under_a_task_scored_differently_is_refused_and_names_the_task(
        tmp_path, monkeypatch):
    harness._script(monkeypatch, {0: (0.0, 0.0), 1: (1.0, 0.0)}, {0: (0.0, 0.0), 1: (1.0, 0.0)})
    harness._run(tmp_path, monkeypatch, [[(0, 1)], [(1, 1)]])
    _resume(tmp_path)  # the same Task: resumed
    monkeypatch.setitem(task_module.TASKS, harness.TASK_REF, Rescored)
    with pytest.raises(LoopError) as refused:
        _resume(tmp_path)
    assert str(refused.value) == (
        "evaluation context changed (what differs from the run's record: the code behind "
        f"{harness.TASK_REF}; scores from before and after would not measure the same "
        "thing); start a new run instead of reusing cached scores")


def test_what_changed_names_parts_and_entries_and_no_value():
    was = {"evaluation_context": {"mode": "m", "dependencies": {"a:T": "1", "b:op": "2"},
                                  "inputs": {"task:a:T": "x"}, "settings": "s1"}}
    now = {"evaluation_context": {"mode": "m", "dependencies": {"a:T": "9", "b:op": "2"},
                                  "inputs": {"task:a:T": "y"}, "settings": "s2"}}
    assert profiles.what_changed(was, now) == (
        "the code behind a:T; inputs (task:a:T); settings")
    assert profiles.what_changed(was, was) == "" and profiles.what_changed({}, {}) == ""


def test_the_spreadsheetbench_2_runs_record_their_tasks_code(sb2_env, tmp_path):
    """So a run started under another score of the Task (its file changed) is refused."""
    from refactory_packages.spreadsheetbench_v2 import tasks

    digest = hashlib.sha256(Path(tasks.__file__).read_bytes()).hexdigest()
    for mode, name in (("agent", "SpreadsheetBenchV2Task"), ("steps", "SpreadsheetBenchV2StepsTask"),
                       ("swe", "SpreadsheetBenchV2SweTask")):
        context = profiles.resolve(tmp_path, f"spreadsheetbench_v2/{mode}",
                                   validate_settings=False)["evaluation_context"]
        assert context["dependencies"][f"{tasks.__name__}:{name}"] == digest


from test_spreadsheetbench_v2 import fake_lo, sb2_data, sb2_env, sb_python  # noqa: E402,F401
