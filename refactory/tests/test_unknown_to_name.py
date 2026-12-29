"""A 'to' that names nothing in the pipeline is refused, for a file as for a reply.

A new step's file was handed to the next model step instead, and nothing said so. The
refusal names the closest names there are and the steps after the new one; with the name
it gives, the file reaches that step, on both runtimes.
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

WRONG = "implment"
STEP = {"kind": "agent", "id": "table", "tools": ["bash"], "sees": ["task"],
        "text": "This is step 5 of 4. List the lines to fill."}
FILE = {**STEP, "writes": ["line_table.md"]}
MAP = {"op": "map", "after": "inspect", "over": "inspect_notes.md", "id": "each", "max": 2,
       "text": "Look at it."}
#: Each operator that takes 'to' for a new step's output, sending it to ``to``.
FORMS = {
    "insert after": lambda to: [{"op": "insert", "after": "inspect", **FILE, "to": to}],
    "insert before": lambda to: [{"op": "insert", "before": "inspect", **FILE, "to": to}],
    "insert, its reply": lambda to: [{"op": "insert", "after": "inspect", **STEP, "to": to}],
    "insert taking over, a file besides": lambda to: [
        {"op": "insert", "after": "inspect", **FILE, "takes_over": "inspect", "to": to}],
    "branch": lambda to: [{"op": "parallelize", "steps": ["plan"], "copies": 1},
                          {"op": "branch", "fork": "plan_fork", **FILE, "to": to}],
    "parallelize new": lambda to: [{"op": "parallelize", "after": "inspect", "new": [
        {**FILE, "to": to}, {**STEP, "id": "other"}]}],
    "map": lambda to: [{**MAP, "to": to, "combine": FILE}],
    "map's combine": lambda to: [{**MAP, "combine": {**FILE, "to": to}}],
    "route's ways": lambda to: [{"op": "route", "after": "inspect", "judge": "agent",
                                 "text": "Choose.", "id": "pick", "to": {
                                     "one": {**FILE, "to": to},
                                     "two": {**FILE, "id": "table2", "to": to}}}],
}


def _made(edits: list[dict[str, Any]]) -> Any:
    return _attempt(edits, mode=steps_mode.Steps())


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_name_that_is_not_there_is_refused_with_the_names_that_are(form):
    out = _made(FORMS[form](WRONG))
    assert not isinstance(out, Candidate), "wired to another step"
    (refused,) = out
    assert refused.startswith(
        f"E-wiring: 'to' {WRONG!r} is neither a step nor a prompt knob a step fills; closest: "
        "implement"), refused
    after = re.search(r"steps after the new one: ([^;]*);", refused).group(1).split(", ")
    assert after[-2:] == ["implement", "verify"], refused


@pytest.mark.parametrize("name", ["zzz", "max_turns"])
def test_a_name_close_to_none_or_of_another_setting_is_refused(name):
    (refused,) = _made(FORMS["insert after"](name))
    assert refused.startswith(f"E-wiring: 'to' {name!r} is neither a step") \
        and "closest" not in refused and "new one: plan, implement, verify" in refused, refused


@pytest.mark.parametrize("name", ["implement", "implement__task"])
def test_a_step_or_its_prompt_knob_still_gets_the_file(name):
    out = _made(FORMS["insert after"](name))
    assert isinstance(out, Candidate), out
    readers = [n["id"] for n in out.state["graph"]["nodes"].values()
               if "line_table.md" in (n.get("reads") or ())]
    assert readers == ["implement"]


def test_a_step_another_edit_adds_is_named_once_it_is_there():
    late = {"op": "insert", "before": "implement", **STEP, "id": "late"}
    early = FORMS["insert after"]("late")[0]
    (refused,) = _made([early, late])
    assert "a step that a later edit adds is not there yet: put that edit first" in refused
    out = _made([late, early])
    assert isinstance(out, Candidate), out
    assert "line_table.md" in out.state["graph"]["nodes"]["late"]["reads"]


@pytest.mark.parametrize("name", [5, ["plan"], {"a": "plan"}, True], ids=repr)
@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_name_that_is_no_text_is_refused_saying_so(form, name):
    (refused,) = _made(FORMS[form](name))
    assert refused.startswith("E-precondition: 'to' is a string naming one step or prompt "
                              f"knob, not {name!r}"), refused


# ── the step the refusal names, on both runtimes ──────────────────────────

ACTORS = [*steps_mode.STEPS, "table"]
RUN = steps_tests._commands(implement=7, verify=None)
COMMANDS = {**RUN, "table": ["echo B1 > line_table.md"],
            "implement": ["cat line_table.md", *RUN["implement"]]}


def _to_the_closest(**_knobs: Any) -> dict[str, Any]:
    from refactory_dsh.nn.edits import configure

    refused = _made(FORMS["insert after"](WRONG))
    assert not isinstance(refused, Candidate), "wired to another step"
    named = re.search(r"closest: (\w+)", refused[0]).group(1)
    out = _made(FORMS["insert after"](named))
    assert isinstance(out, Candidate), out
    return configure(out.state, "data_parallelism", 1)


def _implement_had_it(calls: list[dict[str, Any]]) -> None:
    sent = {call["step"]: call for call in calls}
    line = "Read the file `line_table.md`, written by the step `table`."
    assert line in sent["implement"]["prompt"] and line not in sent["plan"]["prompt"]
    assert sent["implement"]["seen"][0] == "B1\n", sent["implement"]["seen"]


@steps_tests.needs_linux
def test_the_step_named_has_the_file_on_the_walker(tmp_path, sb2_env, office, monkeypatch):
    monkeypatch.setattr(steps_tests, "_state", _to_the_closest)
    monkeypatch.setattr(steps_tests, "_step_of", lambda prompt: ACTORS[
        int(re.findall(r"This is step (\d) of 4", prompt)[0]) - 1])
    model = steps_tests.StepsStub(COMMANDS)
    (record,) = steps_tests._walk(tmp_path, model).item_records
    assert record["passed"], record
    _implement_had_it(model.calls)


@steps_tests.needs_linux
@needs_spine
def test_the_step_named_has_the_file_on_the_spine(tmp_path, sb2_env, office, monkeypatch):
    from refactory_dsh.model import DshModelClient

    monkeypatch.setattr(steps_tests, "_state", _to_the_closest)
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
    _implement_had_it([json.loads(line) for line in log.read_text().splitlines()])
