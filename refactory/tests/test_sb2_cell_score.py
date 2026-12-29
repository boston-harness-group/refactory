"""SpreadsheetBench 2 is optimized on its cell score: the val gate on both runtimes.

One val item with three answer cells to change (A2, B1, B2) and one to leave alone (A1).
The start's implement step gets one of the three right. Two edits change what that step
is told (a stand-in model acts on the text): one gets a second cell right, the other
gets it right and spoils A1. Neither passes the file, so V2's accuracy cannot tell them
from the start; the gate, which reads the item's score, takes the first and not the
second, on the walker and on the spine.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.model import DshModelClient
from refactory_dsh.optim import Candidate
from refactory_dsh.outerloop import ValidationGate
from refactory_packages.spreadsheetbench_v2 import prepare, steps_mode, tasks
from sb2_support import make_workbook
from test_judge_tools import _attempt
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_agent import AGENT_ROUTE, needs_spine
from test_spreadsheetbench_v2 import RELEASE, VAL, fake_lo, make_release, sb2_env  # noqa: F401
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture
import test_spreadsheetbench_v2_steps as steps_tests

ACTORS = [*steps_mode.STEPS, "more", "spoil"]
GOLD = {"A1": 1, "A2": 7, "B1": 7, "B2": 7}


@pytest.fixture()
def sb2_data(tmp_path, monkeypatch, fake_lo):  # noqa: F811 - the val item's golden, wider
    source, manifest = make_release(tmp_path / "release")
    gold = make_workbook(source / "Template" / RELEASE[2][4], [{"title": "Sheet1", "cells": GOLD}])
    record = json.loads(manifest.read_text())
    record["tasks"][2]["golden"]["sha256"] = prepare.sha256(gold)
    manifest.write_text(json.dumps(record))
    monkeypatch.setenv(prepare.MANIFEST_ENV, str(manifest))
    out = tmp_path / "prepared"
    prepare.prepare(source, out)
    prepare.check_grades(out)
    monkeypatch.setenv(tasks.DATA_ENV, str(out))
    return out


def _writes(**cells: int) -> str:
    lines = "\n".join(f"wb.active['{name}'] = {value}" for name, value in cells.items())
    return ("cat > /tmp/script.py << 'EOF'\nimport openpyxl\n"
            f"wb = openpyxl.load_workbook('input.xlsx')\n{lines}\nwb.save('output.xlsx')\nEOF\n"
            "python3 /tmp/script.py && echo WROTE")


COMMANDS = {**steps_tests._commands(implement=None, verify=None),
            "implement": [_writes(B1=7)],
            "more": [_writes(B1=7, B2=7)],
            "spoil": [_writes(B1=7, B2=7, A1=5)]}


def _candidates() -> dict[str, Candidate]:
    """The start, and the two edits of what implement is told."""
    from test_judge_tools import seed_candidate

    mode = steps_mode.Steps()
    told = mode.state_dict()["knobs"][steps_mode.task_knob("implement")]["value"]
    assert "This is step 3 of 4" in told
    found = {"start": seed_candidate(mode)}
    for number, name in ((5, "more"), (6, "spoil")):
        found[name] = _attempt([{"op": "set_knob", "name": steps_mode.task_knob("implement"),
                                 "value": told.replace("step 3 of 4", f"step {number} of 4")}],
                               mode=mode)
        assert isinstance(found[name], Candidate), found[name]
    return found


class _Val:
    """The run a gate asks for val scores: each candidate's one val item, run for real."""

    def __init__(self, roll: Any) -> None:
        self.roll, self.records = roll, {}

    def evaluate(self, candidate: Candidate, *, part: str, seed: Any = None) -> None:
        assert part == "val"
        self.records[candidate.id] = self.roll(candidate)

    def val_scores(self, candidate: Candidate) -> list[dict[str, Any]]:
        return [{"score": self.records[candidate.id]["score"]}]


@pytest.mark.parametrize("runtime", ["walker", pytest.param("spine", marks=needs_spine)])
def test_the_gate_takes_cells_put_right_and_not_cells_spoiled_for_them(
        tmp_path, sb2_env, office, monkeypatch, runtime):
    from refactory_dsh.nn.edits import configure

    def actor(prompt: str) -> str:
        return ACTORS[int(re.findall(r"This is step (\d) of 4", prompt)[0]) - 1]

    monkeypatch.setattr(steps_tests, "_step_of", actor)
    rolls = iter(range(9))

    def roll(candidate: Candidate) -> dict[str, Any]:
        state = configure(candidate.state, "data_parallelism", 1)
        monkeypatch.setattr(steps_tests, "_state", lambda **_knobs: state)
        work = tmp_path / f"roll{next(rolls)}"
        work.mkdir()
        if runtime == "walker":
            (record,) = steps_tests._walk(work, steps_tests.StepsStub(COMMANDS)).item_records
            return record
        root = work / "dsh"
        root.mkdir()
        script, cli = root / "steps_dsh.py", root / "dsh"
        script.write_text(steps_tests.STEPS_DSH.format(log=str(root / "calls.jsonl"),
                                                       steps=ACTORS, commands=COMMANDS))
        cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
        cli.chmod(0o755)
        return steps_tests._drain(work, DshModelClient(**AGENT_ROUTE, dsh_cli=str(cli),
                                                       attempts=1, timeout_s=120))

    found = _candidates()
    run = _Val(roll)
    gate = ValidationGate()
    assert gate.start(run, found["start"]) == pytest.approx(1 / 3)
    spoiled = gate.judge(run, found["spoil"])
    assert not spoiled.accepted and spoiled.score == pytest.approx(1 / 3)
    more = gate.judge(run, found["more"])
    assert more.accepted and more.best and more.score == pytest.approx(2 / 3)
    assert gate.best_id == found["more"].id
    # No file passed under any of the three: V2's own number is 0 for each.
    for name, cells in (("start", 1 / 3), ("spoil", 1 / 3), ("more", 2 / 3)):
        record = run.records[found[name].id]
        assert (record["id"], record["passed"]) == (VAL, False), record
        assert record["metrics"] == {"cells": pytest.approx(cells), "accuracy": 0.0}
    assert run.records[found["spoil"].id]["components"] == {
        "modification": pytest.approx(0.6667), "regression": 0.0}
    assert run.records[found["more"].id]["components"] == {
        "modification": pytest.approx(0.6667), "regression": 1.0}
