"""An output sent with 'to' to a step that takes nothing in is refused, never wired.

A loop's or a route's verdict step reads its judge's reply and nothing else, a fork or a
join reads nothing: a file put into its reads reaches no model and no code. The refusal
names the judge; with the judge in 'to' the file is in its workspace and its prompt says
so, on both runtimes.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any

import pytest

from refactory_dsh.optim import Candidate
from refactory_packages.spreadsheetbench_v2 import steps_mode
from test_judge_tools import _attempt
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_agent import AGENT_ROUTE, needs_spine
from test_spreadsheetbench_v2 import VAL, fake_lo, sb2_data, sb2_env  # noqa: F401 - fixtures
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture
import test_spreadsheetbench_v2_steps as steps_tests

TABLE = {"op": "insert", "before": "inspect", "id": "table", "kind": "agent", "tools": ["bash"],
         "sees": ["task"], "text": "This is step 5 of 4. List the lines to fill."}
FILE = {**TABLE, "writes": ["line_table.md"]}
LOOP = {"op": "loop", "step": "plan", "back_to": "inspect", "id": "plan_gate"}
JUDGED = {**LOOP, "judge": "agent", "tools": ["bash"], "sees": ["task", "plan"],
          "text": "This is step 6 of 4. Check the plan."}
ROUTE = {"op": "route", "after": "plan", "judge": "agent", "text": "Choose.", "tools": ["bash"],
         "id": "pick", "to": {"proceed": "implement",
                              "more": {"id": "way", "kind": "agent", "text": "Look again."}}}
COPIES = {"op": "parallelize", "steps": ["plan"], "copies": 1}
NAMED = "only reads the verdict of its judge, so the output would reach nothing; name the judge " \
        "in 'to': "
#: Each step that takes nothing in: the edit that makes it, its id, what the refusal says.
NO_READER = {
    "a loop's": (JUDGED, "plan_gate", NAMED + "plan_gate_judge"),
    "a loop's without tools": ({**LOOP, "judge": "agent", "text": "Check."}, "plan_gate",
                               NAMED + "plan_gate_judge"),
    "a callable's": ({**LOOP, "judge": "refactory_packages.spreadsheetbench.ops:has_case"},
                     "plan_gate", "is a gate step with no prompt and no code of its own"),
    "a route's": (ROUTE, "pick", NAMED + "pick_judge"),
    "a fork": (COPIES, "plan_fork", "is a fork step with no prompt"),
    "a join": (COPIES, "plan_join", "is a join step with no prompt"),
}


def _made(*edits: dict[str, Any]) -> Any:
    return _attempt(list(edits), mode=steps_mode.Steps())


@pytest.mark.parametrize("insert", [FILE, TABLE], ids=["file", "reply"])
@pytest.mark.parametrize("name", sorted(NO_READER))
def test_an_output_sent_to_a_step_that_takes_nothing_in_is_refused(name, insert):
    made, to, why = NO_READER[name]
    out = _made(made, {**insert, "to": to})
    assert not isinstance(out, Candidate), out.state["graph"]["nodes"][to]
    assert len(out) == 1 and out[0].startswith(f"E-wiring: 'to' {to!r} {why}"), out


def _code_loop(text: str) -> dict[str, Any]:
    return {**LOOP, "judge": "code", "text": text}


def test_a_code_judge_gets_the_file_its_code_names_and_only_that():
    reads = ("def main(inp):\n    text = inp['files'].get('line_table.md') or ''\n"
             "    return {'verdict': 'proceed', 'reason': text}\n")
    out = _made(_code_loop(reads), {**FILE, "to": "plan_gate"})
    assert isinstance(out, Candidate), out
    assert "line_table.md" in out.state["graph"]["nodes"]["plan_gate"]["reads"]
    blind = "def main(inp):\n    return {'verdict': 'proceed', 'reason': 'x'}\n"
    out = _made(_code_loop(blind), {**FILE, "to": "plan_gate"})
    assert not isinstance(out, Candidate) and out[0].startswith("E-unread: "), out


# ── the judge the refusal names, on both runtimes ─────────────────────────

#: The judge's scripted reply is its actor's name and " done.": a verdict to go on.
ACTORS = [*steps_mode.STEPS, "table", "proceed"]
COMMANDS = {**steps_tests._commands(implement=7, verify=None),
            "table": ["echo B1 > line_table.md"], "proceed": ["cat line_table.md plan.md"]}


def _to_the_named_judge(**_knobs: Any) -> dict[str, Any]:
    from refactory_dsh.nn.edits import configure

    (refused,) = _made(JUDGED, {**FILE, "to": "plan_gate"})
    judge = re.search(r"name the judge in 'to': (\w+)", refused).group(1)
    out = _made(JUDGED, {**FILE, "to": judge})
    assert isinstance(out, Candidate), out
    assert not {"line_table.md"} & set(out.state["graph"]["nodes"]["plan_gate"]["reads"])
    return configure(out.state, "data_parallelism", 1)


def _judge_had_it(calls: list[dict[str, Any]]) -> None:
    (judge,) = [call for call in calls if call["step"] == "proceed"]
    assert "Read the file `line_table.md`, written by the step `table`." in judge["prompt"]
    assert judge["seen"] == ["B1\nset B1\n"], judge["seen"]


@steps_tests.needs_linux
def test_the_judge_named_has_the_file_on_the_walker(tmp_path, sb2_env, office, monkeypatch):
    monkeypatch.setattr(steps_tests, "_state", _to_the_named_judge)
    monkeypatch.setattr(steps_tests, "_step_of", lambda prompt: ACTORS[
        int(re.findall(r"This is step (\d) of 4", prompt)[0]) - 1])
    model = steps_tests.StepsStub(COMMANDS)
    (record,) = steps_tests._walk(tmp_path, model).item_records
    assert record["passed"], record
    _judge_had_it(model.calls)


@steps_tests.needs_linux
@needs_spine
def test_the_judge_named_has_the_file_on_the_spine(tmp_path, sb2_env, office, monkeypatch):
    from refactory_dsh.model import DshModelClient

    monkeypatch.setattr(steps_tests, "_state", _to_the_named_judge)
    root = tmp_path / "dsh"
    root.mkdir()
    log, script, cli = root / "calls.jsonl", root / "steps_dsh.py", root / "dsh"
    script.write_text(steps_tests.STEPS_DSH.format(log=str(log), steps=ACTORS,
                                                   commands=COMMANDS))
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    client = DshModelClient(**AGENT_ROUTE, dsh_cli=str(cli), attempts=1, timeout_s=120)
    record = steps_tests._drain(tmp_path, client)
    assert (record["id"], record["passed"]) == (VAL, True), record
    _judge_had_it([json.loads(line) for line in log.read_text().splitlines()])
