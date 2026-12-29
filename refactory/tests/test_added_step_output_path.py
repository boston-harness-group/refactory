"""A step an operator adds is told an output file's path only when it writes that file.

The Task says which fact holds which file's path (`task.Task.output_paths`). Every operator
that writes inputs into a prompt leaves such a fact out for a step that writes another file,
so the step is not told to make a file that is a later step's; one that reads the file is
told to read it. On both runtimes.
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
from refactory_packages.spreadsheetbench_v2.tasks import SpreadsheetBenchV2StepsTask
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


#: The platform's line for a file a step is to read (`validate.FILE_LINE`).
READ = "Read the file `output.xlsx`, written by an earlier step."
REVIEW = {"op": "insert", "after": "implement", "id": "review", **AGENT,
          "sees": ["task", "output.xlsx"], "to": "verify"}
COMBINE = {**AGENT, "id": "all", "sees": ["task", "output.xlsx"]}
#: Each way to add a step that reads output.xlsx and does not write it, with that step.
READERS = {
    "insert": ([REVIEW], "review"),
    "insert before": ([{**{k: v for k, v in REVIEW.items() if k != "after"},
                        "before": "verify"}], "review"),
    "insert seeing the file alone": ([{**REVIEW, "sees": ["output.xlsx"]}], "review"),
    "branch": ([REVIEW, {"op": "parallelize", "steps": ["review"], "copies": 1},
                {"op": "branch", "fork": "review_fork", "id": "way", **AGENT,
                 "sees": ["task", "output.xlsx"]}], "way"),
    "parallelize new": ([{"op": "parallelize", "after": "implement",
                          "new": [{"id": "one", **AGENT, "sees": ["output.xlsx"]},
                                  {"id": "two", **AGENT}]}], "one"),
    "loop judge": ([{"op": "loop", "step": "implement", "judge": "agent", "id": "check",
                     "text": TEXT, "tools": ["bash"], "sees": ["task", "output.xlsx"]}],
                   "check_judge"),
    "route judge": ([{"op": "route", "after": "implement", "judge": "agent", "id": "pick",
                      "text": TEXT, "tools": ["bash"], "sees": ["task", "output.xlsx"],
                      "to": {"proceed": "verify", "more": {"id": "way", **AGENT}}}],
                    "pick_judge"),
    "map's combine": ([{"op": "map", "after": "implement", "over": "plan.md", "max": 2,
                        "id": "each", "text": TEXT, "combine": COMBINE, "to": "verify"}], "all"),
    "map's elements": ([{"op": "map", "after": "implement", "over": "plan.md", "max": 2,
                         "id": "each", "text": TEXT, "tools": ["bash"], "combine": COMBINE,
                         "to": "verify"}], "each_1"),
    "rewire": ([REVIEW, {"op": "rewire", "step": "review", "sees": ["output.xlsx", "plan.md"],
                         "text": TEXT + " Again."}], "review"),
}


@pytest.mark.parametrize("name", sorted(READERS))
def test_a_step_that_reads_the_file_is_told_to_read_it_and_not_to_write_it(name):
    edits, step = READERS[name]
    prompt = _prompts(*edits)[step]
    assert prompt.count(READ) == 1 and "output_path" not in prompt, prompt


def test_the_line_is_not_added_where_the_text_names_the_file_and_goes_with_the_file():
    named = _prompts({**REVIEW, "text": TEXT + " Open `output.xlsx`."})["review"]
    assert READ not in named and "output_path" not in named
    away = _prompts(REVIEW, {"op": "rewire", "step": "review", "sees": ["task"]})["review"]
    assert "output.xlsx" not in away and away.startswith(TEXT)


def test_a_rewire_of_a_shipped_step_keeps_the_path_it_reads():
    """New text with the inputs it has stays knob tuning (`structure_check._check_reshape`):
    the rewire takes no input away that the edit did not."""
    assert _prompts({"op": "rewire", "step": "plan", "text": TEXT})["plan"].count(SECTION) == 1


def test_a_copy_keeps_the_text_of_the_step_it_copies():
    prompts = _prompts({"op": "parallelize", "steps": ["implement"], "copies": 2})
    assert prompts["implement_copy1"] == prompts["implement"]


# ── what the added step is sent, on both runtimes ─────────────────────────

ACTORS = [*steps_mode.STEPS, "added"]
RUN = steps_tests._commands(implement=7, verify=None)
CHECK = RUN["verify"][0]
#: A step added to write line_table.md, and one added to read output.xlsx, with what each
#: runs and what it is sent of the file.
SENT = {"writes another file": ({**TABLE, "id": "added"}, ["echo B1 > line_table.md"], None),
        "reads the file": ({**REVIEW, "id": "added"}, [CHECK], READ)}


def _state_with(edit: dict[str, Any]) -> dict[str, Any]:
    from refactory_dsh.nn.edits import configure

    out = _attempt([edit], mode=steps_mode.Steps())
    assert isinstance(out, Candidate), out
    return configure(out.state, "data_parallelism", 1)


def _check_sent(calls: list[dict[str, Any]], line: str | None) -> None:
    (added,) = [call for call in calls if call["step"] == "added"]
    prompt = added["prompt"]
    assert "## Spreadsheet path\ninput.xlsx" in prompt and "Output path" not in prompt, prompt
    if line is None:
        assert "output.xlsx" not in prompt and "line_table.md" in prompt, prompt
    else:
        assert prompt.count("output.xlsx") == 1 and line in prompt, prompt
        assert "B1 IS 7" in added["seen"][0], added["seen"]


@steps_tests.needs_linux
@pytest.mark.parametrize("name", sorted(SENT))
def test_what_the_added_step_is_sent_on_the_walker(tmp_path, sb2_env, office, monkeypatch, name):
    edit, commands, line = SENT[name]
    monkeypatch.setattr(steps_tests, "_state", lambda **_knobs: _state_with(edit))
    monkeypatch.setattr(steps_tests, "_step_of", lambda prompt: ACTORS[
        int(re.findall(r"This is step (\d) of 4", prompt)[0]) - 1])
    model = steps_tests.StepsStub({**RUN, "added": commands})
    (record,) = steps_tests._walk(tmp_path, model).item_records
    assert record["passed"], record
    _check_sent(model.calls, line)


@steps_tests.needs_linux
@needs_spine
@pytest.mark.parametrize("name", sorted(SENT))
def test_what_the_added_step_is_sent_on_the_spine(tmp_path, sb2_env, office, monkeypatch, name):
    from refactory_dsh.model import DshModelClient

    edit, commands, line = SENT[name]
    monkeypatch.setattr(steps_tests, "_state", lambda **_knobs: _state_with(edit))
    root = tmp_path / "dsh"
    root.mkdir()
    log, script, cli = root / "calls.jsonl", root / "steps_dsh.py", root / "dsh"
    script.write_text(steps_tests.STEPS_DSH.format(log=str(log), steps=ACTORS,
                                                   commands={**RUN, "added": commands}))
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    client = DshModelClient(**AGENT_ROUTE, dsh_cli=str(cli), attempts=1, timeout_s=120)
    record = steps_tests._drain(tmp_path, client)
    assert (record["id"], record["passed"]) == (VAL, True), record
    _check_sent([json.loads(line_) for line_ in log.read_text().splitlines()], line)


# ── a wrong declaration ───────────────────────────────────────────────────

@pytest.mark.parametrize("declared, said", [
    ({"output_path": "out.xlsx"}, "no step writes the file 'out.xlsx'"),
    ({"outpath": "output.xlsx"}, "no step makes the fact 'outpath'"),
    (("output_path",), "output_paths is {fact: file}, two names each, not ('output_path',)"),
    ({"output_path": None}, "output_paths is {fact: file}, two names each, not "
                            "{'output_path': None}"),
])
def test_a_wrong_declaration_is_refused_by_name(monkeypatch, declared, said):
    from refactory_dsh.nn.validate import validate_state

    mode = steps_mode.Steps()
    state = mode.state_dict()
    assert validate_state(state) == []
    monkeypatch.setattr(SpreadsheetBenchV2StepsTask, "output_paths", declared)
    (issue,) = validate_state(state)
    assert (issue.code, issue.node) == ("V12", "data") and said in issue.message, issue
    out = _attempt([TABLE], mode=mode)
    assert not isinstance(out, Candidate)
    assert any(said in line for line in out) and "E-internal" not in "".join(out), out
