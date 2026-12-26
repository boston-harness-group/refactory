"""SpreadsheetBench V2's steps pipeline after one change a structure step's ``reshape``
option allows -- a split, a merge whose step has tools, a rewire -- taken through the
checks a proposal passes (`Optimizer.attempt`, `structure_check.check_structure`) and
then run whole on one item with a scripted model, on the walker and on the spine, up to
the item's grade."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

import test_spreadsheetbench_v2_steps as sb
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.optim import Candidate
from refactory_dsh.optim.structure_check import check_structure
from refactory_dsh.workspace import SEALED_SESSION
from refactory_packages.spreadsheetbench_v2 import steps_mode, steps_port
from test_judge_tools import _attempt
from test_spreadsheetbench_v2_steps import (  # noqa: F401 - fixtures
    AGENT_ROUTE, STEPS, VAL, fake_lo, needs_linux, needs_spine, office, sb2_data, sb2_env,
    sb_python)

A, B, M, R = "PLAN-PART-A", "PLAN-PART-B", "BOTH-STEPS", "PLAN-AGAIN"
MARKS = [A, B, M, R]
EDITS = {
    "split": {"op": "split", "step": "plan", "context": False, "into": [
        {"kind": "agent", "id": "plan_a", "tools": ["Bash"], "text": f"{A}: read the notes."},
        {"kind": "agent", "id": "plan_b", "tools": ["Bash"], "text": f"{B}: write plan.md."}]},
    "merge": {"op": "merge", "steps": ["inspect", "plan"], "id": "both", "tools": ["Bash"],
              "context": False, "text": f"{M}: note the sheets, then write plan.md."},
    "rewire": {"op": "rewire", "step": "plan", "text": f"{R}: plan from the notes."},
}
_BASE = sb._commands(implement=8, verify=7)  # noqa: SLF001
COMMANDS = {**_BASE,
            A: ["cat inspect_notes.md"], B: ["echo 'set B1' > plan.md && echo PLANNED"],
            # The merged step writes both steps' files: the first's reply file among them.
            M: [*_BASE["inspect"], *_BASE["plan"], "echo 'noted' > inspect_reply.txt"],
            R: _BASE["plan"]}
ORDER = {"split": ["inspect", A, B, "implement", "verify"],
         "merge": [M, "implement", "verify"],
         "rewire": ["inspect", R, "implement", "verify"]}
#: The files of the pass each new or rewired step wrote, with what the test's commands put there.
WROTE = {"split": {"plan.md": "set B1\n", "plan_reply.txt": f"{B} done."},
         "merge": {"plan.md": "set B1\n", "plan_reply.txt": f"{M} done.",
                   "inspect_reply.txt": "noted\n"},
         "rewire": {"plan.md": "set B1\n", "plan_reply.txt": f"{R} done."}}


def _step_of(prompt: str) -> str:
    # The step's own text comes first; a later step's prompt may carry its reply.
    found = sorted((prompt.index(mark), mark) for mark in MARKS if mark in prompt)
    if found:
        return found[0][1]
    (n,) = re.findall(r"This is step (\d) of 4", prompt)
    return STEPS[int(n) - 1]


@pytest.fixture
def reshaped(request, monkeypatch):
    """The steps mode's state after the edit, as a proposal of it is taken: applied and
    checked by the optimizer, then by the structure step's check with ``reshape``."""
    edit = EDITS[request.param]
    seed = steps_mode.Steps()
    out = _attempt([edit], mode=seed)
    assert isinstance(out, Candidate), out
    assert check_structure(out.own_edits(), seed.state_dict(), out.state,
                           protected=seed.edit_protected(), reshape=True) == []
    state = sb._state  # noqa: SLF001
    monkeypatch.setattr(sb, "_state", lambda **knobs: nn_edits.apply(edit, state(**knobs)))
    monkeypatch.setattr(sb, "_step_of", _step_of)
    assert sb._state()["graph"]["nodes"] == {  # noqa: SLF001
        **sb._state()["graph"]["nodes"], **out.state["graph"]["nodes"]}  # noqa: SLF001
    return request.param


def _checked(shape: str, calls: list[dict[str, Any]], record: dict[str, Any], work: Path) -> None:
    assert (record["id"], record["passed"]) == (VAL, True), record
    assert [c["step"] for c in calls] == ORDER[shape]
    by = {c["step"]: c for c in calls}
    for step in ("implement", "verify"):
        assert by[step]["prompt"].strip() == steps_port.render(step, "Put 7 in B1.").strip()
        # The steps after the change read what its step wrote in the replaced steps' place.
        assert {"plan.md", "inspect_notes.md"} <= set(by[step]["files"])
    assert not [c["step"] for c in calls if SEALED_SESSION in c["prompt"]]
    assert "B1 IS 8" in by["verify"]["seen"][0], by["verify"]["seen"]
    (final_path,) = work.rglob("final.json")
    pass_dir, final = final_path.parent, json.loads(final_path.read_text())
    for name, text in WROTE[shape].items():
        assert (pass_dir / name).read_text().strip() == text.strip(), name
    assert "Sheet1" in (pass_dir / "inspect_notes.md").read_text()
    # Graded as before; a replaced step ran no session, so its turns are unknown.
    assert final["fail_reason"] == "" and "steps_without_reply" not in final
    replaced = {"split": ["plan"], "merge": ["inspect", "plan"], "rewire": []}[shape]
    assert all(final["step_turns"][step] is None for step in replaced)
    assert record["prediction"].startswith("## Eval Result: PASS")


@needs_linux
@pytest.mark.parametrize("reshaped", sorted(EDITS), indirect=True)
def test_a_reshaped_pipeline_runs_and_scores_on_the_walker(tmp_path, sb2_env, office, reshaped):
    model = sb.StepsStub(COMMANDS)
    (record,) = sb._walk(tmp_path, model).item_records  # noqa: SLF001
    calls = [{**c, "files": sorted(c["files"])} for c in model.calls]
    _checked(reshaped, calls, record, tmp_path / "walk")


@needs_linux
@needs_spine
@pytest.mark.parametrize("reshaped", sorted(EDITS), indirect=True)
def test_a_reshaped_pipeline_runs_and_scores_on_the_spine(tmp_path, sb2_env, office, reshaped):
    from refactory_dsh.model import DshModelClient

    root = tmp_path / "dsh"
    root.mkdir()
    log, script = root / "calls.jsonl", root / "steps_dsh.py"
    text = sb.STEPS_DSH.format(log=str(log), steps=list(STEPS), commands=COMMANDS)
    choose = (f"step = min((m for m in {MARKS!r} if m in prompt), key=prompt.index, "
              f"default=None) or {list(STEPS)!r}"
              '[int(re.findall(r"This is step (\\d) of 4", prompt)[0]) - 1]')
    text, changed = re.subn(r"^step = .*$", lambda _m: choose, text, flags=re.M)
    assert changed == 1
    script.write_text(text)
    cli = root / "dsh"
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    client = DshModelClient(**AGENT_ROUTE, dsh_cli=str(cli), attempts=1, timeout_s=120)
    record = sb._drain(tmp_path, client)  # noqa: SLF001
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    _checked(reshaped, calls, record, tmp_path / "spine")
