"""A step an operator adds is told an output file's path only when it writes that file.

The Task says which fact holds which file's path (`task.Task.output_paths`). Every operator
that writes inputs into a prompt leaves such a fact out for a step that writes another file,
so the step is not told to make a file that is a later step's; on both runtimes.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any

import pytest

from refactory_dsh.optim import Candidate
from refactory_dsh.task import output_paths
from refactory_packages.livemath import mode as livemath_mode
from refactory_packages.spreadsheetbench_v2 import steps_mode
from test_judge_tools import _attempt
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_agent import AGENT_ROUTE, needs_spine
from test_spreadsheetbench_v2 import VAL, fake_lo, sb2_data, sb2_env  # noqa: F401 - fixtures
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture
import test_spreadsheetbench_v2_steps as steps_tests

SECTION = "## Output path\n{{output_path}}"
TEXT = "This is step 5 of 4. List the lines to fill."
AGENT = {"kind": "agent", "text": TEXT, "sees": ["task"], "tools": ["bash"]}
TABLE = {"op": "insert", "after": "inspect", "id": "table", **AGENT,
         "sees": ["task", "inspect_notes.md"], "writes": ["line_table.md"], "to": "plan"}


def _prompts(*edits: dict[str, Any]) -> dict[str, str]:
    """Every agent's prompt and every other text knob, by step or knob."""
    out = _attempt(list(edits), mode=steps_mode.Steps())
    assert isinstance(out, Candidate), out
    knobs = {name: entry.get("value") for name, entry in out.state["knobs"].items()}
    texts = {name: value for name, value in knobs.items() if isinstance(value, str)}
    for node in out.state["graph"]["nodes"].values():
        if node["kind"] == "agent":
            bound = dict(node.get("field_bindings") or ()).get("prompt_template")
            texts[node["id"]] = knobs[bound] if bound else node["prompt_template"]
    return texts


def test_the_task_says_which_fact_is_an_output_files_path():
    assert output_paths(steps_mode.Steps().state_dict()) == {"output_path": "output.xlsx"}
    assert output_paths(livemath_mode.Solver().state_dict()) == {}


#: Each operator that adds a step, with the steps it adds that write other files, and those
#: that write output.xlsx.
CASES = {
    "insert": ([TABLE], ["table"], []),
    "insert before": ([{**{k: v for k, v in TABLE.items() if k != "after"}, "before": "plan"}],
                      ["table"], []),
    "insert taking over": ([{"op": "insert", "after": "implement", "id": "again", **AGENT,
                             "takes_over": "implement"}], [], ["again"]),
    "insert taking over another": ([{"op": "insert", "after": "plan", "id": "again", **AGENT,
                                     "takes_over": "plan"}], ["again"], []),
    "branch": ([{"op": "parallelize", "steps": ["plan"], "copies": 1},
                {"op": "branch", "fork": "plan_fork", "id": "way", **AGENT}], ["way"], []),
    "parallelize new": ([{"op": "parallelize", "after": "inspect",
                          "new": [{"id": "one", **AGENT}, {"id": "two", **AGENT}]}],
                        ["one", "two"], []),
    "loop judge": ([{"op": "loop", "step": "plan", "judge": "agent", "id": "check",
                     "text": TEXT, "sees": ["task", "plan"]}], ["check_judge"], []),
    "fallback": ([{"op": "fallback", "step": "plan", "id": "spare", **AGENT}], ["spare"], []),
    "fallback of the writer": ([{"op": "fallback", "step": "implement", "id": "spare", **AGENT}],
                               [], ["spare"]),
    "split": ([{"op": "split", "step": "implement",
                "into": [{"id": "first", **AGENT},
                         {"id": "second", **AGENT, "sees": ["task", "first"]}]}],
              ["first"], ["second"]),
    "merge": ([{"op": "merge", "steps": ["inspect", "plan"], "id": "both", "text": TEXT}],
              ["both"], []),
    "merge of the writers": ([{"op": "merge", "steps": ["implement", "verify"], "id": "both",
                               "text": TEXT}], [], ["both"]),
    "route": ([{"op": "route", "after": "inspect", "judge": "agent", "text": TEXT,
                "sees": ["task", "inspect"], "id": "pick",
                "to": {"proceed": "plan", "more": {"id": "way", **AGENT}}}],
              ["pick_judge", "way"], []),
    "route taking over": ([{"op": "route", "after": "implement", "judge": "agent", "text": TEXT,
                            "sees": ["task", "implement"], "id": "pick",
                            "to": {"proceed": "verify", "again": {
                                "id": "way", **AGENT, "takes_over": "implement"}}}],
                          ["pick_judge"], ["way"]),
    "map": ([{"op": "map", "after": "inspect", "over": "inspect_notes.md", "max": 2, "id": "each",
              "text": TEXT, "sees": ["task"],
              "combine": {"id": "all", "sees": ["task"], "kind": "agent", "text": TEXT}}],
            ["each__task", "all"], []),
    "rewire of an added step": ([TABLE, {"op": "rewire", "step": "table", "sees": ["task"],
                                         "text": TEXT}], ["table"], []),
    "rewire of the writer": ([{"op": "rewire", "step": "implement", "sees": ["task"],
                               "text": TEXT}], [], ["implement"]),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_an_added_step_gets_the_path_of_a_file_only_when_it_writes_it(name):
    edits, others, writers = CASES[name]
    prompts = _prompts(*edits)
    for step in others:
        assert "output_path" not in prompts[step], prompts[step]
        assert "{{instruction}}" in prompts[step] and "{{spreadsheet_path}}" in prompts[step]
    for step in writers:
        assert prompts[step].count(SECTION) == 1, prompts[step]


def test_a_slot_the_steps_own_text_names_is_filled_and_not_said_twice():
    text = TEXT + "\nDo not write {{output_path}}: a later step does."
    prompt = _prompts({**TABLE, "text": text})["table"]
    assert prompt.count("{{output_path}}") == 1 and SECTION not in prompt


def test_a_rewire_of_a_shipped_step_keeps_the_path_it_reads():
    """New text with the inputs it has stays knob tuning (`structure_check._check_reshape`):
    the rewire takes no input away that the edit did not."""
    assert _prompts({"op": "rewire", "step": "plan", "text": TEXT})["plan"].count(SECTION) == 1


def test_a_copy_keeps_the_text_of_the_step_it_copies():
    prompts = _prompts({"op": "parallelize", "steps": ["implement"], "copies": 2})
    assert prompts["implement_copy1"] == prompts["implement"]


# ── what the added step is sent, on both runtimes ─────────────────────────

ACTORS = [*steps_mode.STEPS, "table"]
COMMANDS = {**steps_tests._commands(implement=7, verify=None),
            "table": ["echo B1 > line_table.md"]}


def _with_table(**_knobs: Any) -> dict[str, Any]:
    from refactory_dsh.nn.edits import configure

    out = _attempt([TABLE], mode=steps_mode.Steps())
    assert isinstance(out, Candidate), out
    return configure(out.state, "data_parallelism", 1)


def _told_where_to_write(calls: list[dict[str, Any]]) -> None:
    sent = {call["step"]: call["prompt"] for call in calls}
    assert "## Spreadsheet path\ninput.xlsx" in sent["table"], sent["table"]
    assert "line_table.md" in sent["table"]
    assert "output.xlsx" not in sent["table"] and "Output path" not in sent["table"]
    assert "output.xlsx" in sent["implement"]


@steps_tests.needs_linux
def test_the_added_step_is_not_sent_the_path_on_the_walker(tmp_path, sb2_env, office, monkeypatch):
    monkeypatch.setattr(steps_tests, "_state", _with_table)
    monkeypatch.setattr(steps_tests, "_step_of", lambda prompt: ACTORS[
        int(re.findall(r"This is step (\d) of 4", prompt)[0]) - 1])
    model = steps_tests.StepsStub(COMMANDS)
    (record,) = steps_tests._walk(tmp_path, model).item_records
    assert record["passed"], record
    _told_where_to_write(model.calls)


@steps_tests.needs_linux
@needs_spine
def test_the_added_step_is_not_sent_the_path_on_the_spine(tmp_path, sb2_env, office, monkeypatch):
    from refactory_dsh.model import DshModelClient

    monkeypatch.setattr(steps_tests, "_state", _with_table)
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
    _told_where_to_write([json.loads(line) for line in log.read_text().splitlines()])
