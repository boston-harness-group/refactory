"""An output sent with 'to' to a step that takes nothing in is refused, never wired.

A loop's or a route's verdict step reads its judge's reply and nothing else, a fork or a
join reads nothing: a file put into its reads reaches no model and no code. A gate's own
callable is refused only when its source shows it cannot read the file. The refusal
names the judge; with the judge in 'to' the file is in its workspace and its prompt says
so, on both runtimes.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import sys
from typing import Any

import pytest

from refactory_dsh.nn.core_ops.code_reads import callable_may_read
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


# ── a gate's own callable ─────────────────────────────────────────────────

#: Gates of a package, the first two reading what they declare.
GATES = """
import glob
import json
import os
from pathlib import Path

OTHER = 'other.md'

def reads_all(ctx):
    seen = {name: ctx.read_text(name) for name in ctx.declared_reads if name.endswith('.md')}
    if 'B1\\n' not in seen.values():
        raise RuntimeError(f'the gate was not given the file: {seen}')
    return 'proceed'

def names_it(ctx):
    return 'proceed' if ctx.exists('line_table.md') else 'revise'

def hands_on(ctx):
    return reads_all(ctx)

def computed(ctx):
    return 'proceed' if ctx.exists(ctx.facts['name']) else 'revise'

def in_the_folder(ctx):
    return 'proceed' if list(ctx.workdir.glob('*.md')) else 'revise'

def by_folder(ctx):
    seen = {name: Path(name).read_text() for name in glob.glob('*.md')}
    if 'B1\\n' not in seen.values():
        raise RuntimeError(f'the gate was not given the file: {seen}')
    return 'proceed'

def by_listing(ctx):
    return 'proceed' if 'line' in str(os.listdir()) else 'revise'

def by_name(ctx):
    with open(ctx.facts['name']) as handle:
        return 'proceed' if handle.read() else 'revise'

def helper():
    return by_folder(None)

def by_helper(ctx):
    return helper()

def fact_only(ctx):
    return 'proceed' if ctx.facts.get('has_case') else 'revise'

def another(ctx):
    return 'proceed' if ctx.exists('plan.md') and ctx.read_text(OTHER) else 'revise'

def another_opened(ctx):
    with open(OTHER) as handle:
        return 'proceed' if handle.read() else 'revise'

def nothing(ctx):
    return 'proceed'
"""
#: What the check says of each: the code names the file; it cannot tell; it cannot read it.
SEEN = ["names_it"]
UNSEEN = ["reads_all", "hands_on", "computed", "in_the_folder", "by_folder", "by_listing",
          "by_name", "by_helper"]
CANNOT = ["fact_only", "another", "another_opened", "nothing"]
UNSEEN_NOTE = ("gate plan_gate has the file(s) `line_table.md`, `table.txt`, but its code was not "
               "seen to open them")


@pytest.fixture
def gates(tmp_path, monkeypatch):
    home = tmp_path / "gates"
    home.mkdir()
    (home / "own_gates.py").write_text(GATES)
    monkeypatch.syspath_prepend(str(home))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(home), *filter(None, [os.environ.get("PYTHONPATH")])]))
    yield importlib.import_module("own_gates")
    sys.modules.pop("own_gates", None)


def _gate_loop(name: str) -> dict[str, Any]:
    return {**LOOP, "judge": f"own_gates:{name}"}


@pytest.mark.parametrize("name", [*SEEN, *UNSEEN, *CANNOT])
def test_a_callable_gate_is_refused_only_when_it_cannot_read_the_file(name, gates):
    out = _made(_gate_loop(name), {**FILE, "to": "plan_gate"})
    if name not in CANNOT:
        assert isinstance(out, Candidate), out
        assert "line_table.md" in out.state["graph"]["nodes"]["plan_gate"]["reads"]
        said = [note for note in out.notes if UNSEEN_NOTE in note]
        assert len(said) == (name in UNSEEN), out.notes
    else:
        assert not isinstance(out, Candidate) and "so it would reach nothing" in out[0], out


def test_a_callable_whose_source_cannot_be_read_may_read_the_file():
    assert callable_may_read(len, ["line_table.md"]) is None
    assert callable_may_read(eval("lambda ctx: 'proceed'"), ["line_table.md"]) is None


def test_the_note_is_not_said_of_a_gate_a_later_edit_takes_out(gates):
    out = _made(_gate_loop("reads_all"), {**FILE, "to": "plan_gate"},
                {"op": "rewire", "step": "implement", "sees": ["task", "plan", "line_table.md"],
                 "text": "Fill the lines."},
                {"op": "remove", "step": "plan_gate", "keep": "proceed"})
    assert isinstance(out, Candidate) and "plan_gate" not in out.state["graph"]["nodes"], out
    assert not any("seen to open" in note for note in out.notes), out.notes


def test_a_reply_sent_to_a_callable_gate_is_refused_for_the_prompt_it_lacks(gates):
    (refused,) = _made(_gate_loop("reads_all"), {**TABLE, "to": "plan_gate"})
    assert "step 'plan_gate' has no prompt knob of its own to put {{table}} in" in refused


def _to_the_gate(name: str) -> Any:
    from refactory_dsh.nn.edits import configure

    def state(**_knobs: Any) -> dict[str, Any]:
        out = _made(_gate_loop(name), {**FILE, "to": "plan_gate"})
        assert isinstance(out, Candidate), out
        return configure(out.state, "data_parallelism", 1)
    return state


@steps_tests.needs_linux
@pytest.mark.parametrize("name", ["reads_all", "by_folder"])
def test_the_callable_gate_reads_the_file_on_the_walker(tmp_path, sb2_env, office, monkeypatch,
                                                        gates, name):
    record, _calls = _walked(tmp_path, monkeypatch, _to_the_gate(name))
    assert record["passed"], record


@steps_tests.needs_linux
@needs_spine
@pytest.mark.parametrize("name", ["reads_all", "by_folder"])
def test_the_callable_gate_reads_the_file_on_the_spine(tmp_path, sb2_env, office, monkeypatch,
                                                       gates, name):
    record, _calls = _drained(tmp_path, monkeypatch, _to_the_gate(name))
    assert (record["id"], record["passed"]) == (VAL, True), record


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


def _walked(tmp_path, monkeypatch, state) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    monkeypatch.setattr(steps_tests, "_state", state)
    monkeypatch.setattr(steps_tests, "_step_of", lambda prompt: ACTORS[
        int(re.findall(r"This is step (\d) of 4", prompt)[0]) - 1])
    model = steps_tests.StepsStub(COMMANDS)
    (record,) = steps_tests._walk(tmp_path, model).item_records
    return record, model.calls


def _drained(tmp_path, monkeypatch, state) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from refactory_dsh.model import DshModelClient

    monkeypatch.setattr(steps_tests, "_state", state)
    root = tmp_path / "dsh"
    root.mkdir()
    log, script, cli = root / "calls.jsonl", root / "steps_dsh.py", root / "dsh"
    script.write_text(steps_tests.STEPS_DSH.format(log=str(log), steps=ACTORS,
                                                   commands=COMMANDS))
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    client = DshModelClient(**AGENT_ROUTE, dsh_cli=str(cli), attempts=1, timeout_s=120)
    record = steps_tests._drain(tmp_path, client)
    return record, [json.loads(line) for line in log.read_text().splitlines()]


@steps_tests.needs_linux
def test_the_judge_named_has_the_file_on_the_walker(tmp_path, sb2_env, office, monkeypatch):
    record, calls = _walked(tmp_path, monkeypatch, _to_the_named_judge)
    assert record["passed"], record
    _judge_had_it(calls)


@steps_tests.needs_linux
@needs_spine
def test_the_judge_named_has_the_file_on_the_spine(tmp_path, sb2_env, office, monkeypatch):
    record, calls = _drained(tmp_path, monkeypatch, _to_the_named_judge)
    assert (record["id"], record["passed"]) == (VAL, True), record
    _judge_had_it(calls)
