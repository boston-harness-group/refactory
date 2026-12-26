"""SpreadsheetBench V2's steps pipeline with one of its steps split, run whole on one item
with a scripted model, on the walker and on the spine: the steps left get their own
prompts, the new steps hand on the files the replaced step wrote, the item is graded, and
nothing is asked for, or counted against, the replaced step's session log."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

import test_spreadsheetbench_v2_steps as sb
from refactory_dsh.nn import edits as nn_edits
from refactory_dsh.workspace import SEALED_SESSION
from refactory_packages.spreadsheetbench_v2 import steps_port
from test_spreadsheetbench_v2_steps import (  # noqa: F401 - fixtures
    AGENT_ROUTE, STEPS, VAL, fake_lo, needs_linux, needs_spine, office, sb2_data, sb2_env,
    sb_python)

A, B = "PLAN-PART-A", "PLAN-PART-B"
#: ``plan`` replaced by two code steps (the platform's default code: the last writes
#: plan's files from what it is given), and by two agents with Claude Code's Bash.
SPLITS = {
    "code-last": {"op": "split", "step": "plan",
                  "into": [{"kind": "code", "id": "plan_a"}, {"kind": "code", "id": "plan_b"}]},
    "agent-last": {"op": "split", "step": "plan", "context": False, "into": [
        {"kind": "agent", "id": "plan_a", "tools": ["Bash"], "text": f"{A}: read the notes."},
        {"kind": "agent", "id": "plan_b", "tools": ["Bash"], "text": f"{B}: write plan.md."}]},
}
COMMANDS = {**sb._commands(implement=8, verify=7),  # noqa: SLF001
            A: ["cat inspect_notes.md"], B: ["echo 'set B1' > plan.md && echo PLANNED"]}
ORDER = {"code-last": ["inspect", "implement", "verify"],
         "agent-last": ["inspect", A, B, "implement", "verify"]}


def _step_of(prompt: str) -> str:
    # The step's own text comes first; plan_b's prompt also carries plan_a's reply.
    found = sorted((prompt.index(mark), mark) for mark in (A, B) if mark in prompt)
    if found:
        return found[0][1]
    (n,) = re.findall(r"This is step (\d) of 4", prompt)
    return STEPS[int(n) - 1]


@pytest.fixture
def split(request, monkeypatch):
    """The steps mode's state with ``plan`` split, wherever the harness builds it."""
    state = sb._state  # noqa: SLF001
    edit = SPLITS[request.param]
    monkeypatch.setattr(sb, "_state", lambda **knobs: nn_edits.apply(edit, state(**knobs)))
    monkeypatch.setattr(sb, "_step_of", _step_of)
    nodes = sb._state()["graph"]["nodes"]  # noqa: SLF001
    assert "plan" not in nodes and nodes["plan_b"]["writes"] == ["plan_reply.txt", "plan.md"]
    return request.param


def _checked(shape: str, calls: list[dict[str, Any]], record: dict[str, Any], work: Path) -> None:
    assert (record["id"], record["passed"]) == (VAL, True), record
    assert [c["step"] for c in calls] == ORDER[shape]
    by = {c["step"]: c for c in calls}
    for step in ("inspect", "implement", "verify"):
        assert by[step]["prompt"].strip() == steps_port.render(step, "Put 7 in B1.").strip()
    assert not [c["step"] for c in calls if SEALED_SESSION in c["prompt"]]
    # The steps after the split read what its last step wrote in plan's place.
    assert "plan.md" in by["implement"]["files"] and "plan.md" in by["verify"]["files"]
    assert "B1 IS 8" in by["verify"]["seen"][0], by["verify"]["seen"]
    (final_path,) = work.rglob("final.json")
    pass_dir, final = final_path.parent, json.loads(final_path.read_text())
    plan = (pass_dir / "plan.md").read_text()
    reply = (pass_dir / "plan_reply.txt").read_text()
    if shape == "agent-last":
        assert plan == "set B1\n" and reply.strip() == f"{B} done."
        assert f"{A} done." in by[B]["prompt"]
    else:
        assert "Sheets: ['Sheet1']" in plan and reply == plan
    assert not (pass_dir / "plan" / SEALED_SESSION).exists()
    # Scored as before, and plan is not counted as a step that left no reply. Its turns
    # are unknown (no session of it ran), which is all `session_facts_missing` says.
    assert final["fail_reason"] == "" and "steps_without_reply" not in final
    assert final["step_turns"]["plan"] is None
    assert record["prediction"].startswith("## Eval Result: PASS")


@needs_linux
@pytest.mark.parametrize("split", sorted(SPLITS), indirect=True)
def test_a_split_pipeline_runs_and_scores_on_the_walker(tmp_path, sb2_env, office, split):
    model = sb.StepsStub(COMMANDS)
    (record,) = sb._walk(tmp_path, model).item_records  # noqa: SLF001
    calls = [{**c, "files": sorted(c["files"])} for c in model.calls]
    _checked(split, calls, record, tmp_path / "walk")


@needs_linux
@needs_spine
@pytest.mark.parametrize("split", sorted(SPLITS), indirect=True)
def test_a_split_pipeline_runs_and_scores_on_the_spine(tmp_path, sb2_env, office, split):
    from refactory_dsh.model import DshModelClient

    root = tmp_path / "dsh"
    root.mkdir()
    log, script = root / "calls.jsonl", root / "steps_dsh.py"
    text = sb.STEPS_DSH.format(log=str(log), steps=list(STEPS), commands=COMMANDS)
    choose = (f"step = min((m for m in {[A, B]!r} if m in prompt), key=prompt.index, "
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
    _checked(split, calls, record, tmp_path / "spine")
