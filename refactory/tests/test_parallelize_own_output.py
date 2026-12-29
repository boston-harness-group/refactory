"""A copy `parallelize` makes of a step that leaves files.

The copy is sent the text of the step it copies, so it leaves its files under the names
that text says (``plan.md``) while it declares them under its own (``plan_copy1_plan.md``).
Each is recorded under the copy's own name (`Node.renames`), on both runtimes, and the
copy's prompt naming such a file names its own output: no file it cannot read (V15).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh.optim import Candidate
from refactory_packages.livemath import mode as livemath_mode
from refactory_packages.spreadsheetbench_v2 import steps_mode
from test_judge_tools import _attempt
from test_spreadsheetbench import sb_python  # noqa: F401 - fixture
from test_spreadsheetbench_agent import AGENT_ROUTE, needs_spine
from test_spreadsheetbench_v2 import VAL, fake_lo, sb2_data, sb2_env  # noqa: F401 - fixtures
from test_spreadsheetbench_v2_swe import office  # noqa: F401 - fixture
import test_spreadsheetbench_v2_steps as steps_tests
import item_files_ops
import structure_fuzz as sf
from test_crashed_livemath import ITEMS
from test_crashed_step_retry import Scripted
from test_livemath_bare_insert import _on_spine

needs_linux = steps_tests.needs_linux
#: Each step of the shipped mode that a later step reads, with the file its prompt names.
OWN_FILES = {"inspect": "inspect_notes.md", "plan": "plan.md", "implement": "output.xlsx"}


def _parallel(step: str, *more: dict[str, Any]) -> Any:
    return _attempt([*more, {"op": "parallelize", "steps": [step], "copies": 2}],
                    mode=steps_mode.Steps())


@pytest.mark.parametrize("step", sorted(OWN_FILES))
def test_a_copy_whose_text_names_its_own_file_is_accepted_and_keeps_it_under_its_name(step):
    out = _parallel(step)
    assert isinstance(out, Candidate), out
    nodes = out.state["graph"]["nodes"]
    name = OWN_FILES[step]
    assert name in nodes[step]["writes"] and "renames" not in nodes[step]
    for copy in (f"{step}_copy1", f"{step}_copy2"):
        assert f"{copy}_{name}" in nodes[copy]["writes"]
        assert nodes[copy]["renames"] == {"files": {name: f"{copy}_{name}"}}
    after = steps_mode.STEPS[steps_mode.STEPS.index(step) + 1]
    assert {f"{step}_copy1_{name}", f"{step}_copy2_{name}", name} <= set(nodes[after]["reads"])


def test_a_copys_prompt_naming_a_file_nobody_gives_it_is_still_refused():
    """V15 is as strict as it was: the copy's own output is the one name let through."""
    told = steps_mode.Steps().state_dict()["knobs"][steps_mode.task_knob("plan")]["value"]
    out = _attempt([{"op": "parallelize", "steps": ["plan"], "copies": 2},
                    {"op": "set_knob", "name": "plan_copy1__task",
                     "value": told + "\nRead `verify_report.md` and `output.xlsx` first."}],
                   mode=steps_mode.Steps())
    assert not isinstance(out, Candidate)
    (refusal,) = [line for line in out if line.startswith("V15 [plan_copy1]")]
    assert "'output.xlsx'" in refusal and "'verify_report.md'" in refusal
    assert "plan.md" not in refusal


def test_a_copy_of_a_step_that_leaves_only_its_reply_is_as_it_was():
    out = _attempt([{"op": "parallelize", "steps": ["solve_draft"], "copies": 2}],
                   mode=livemath_mode.SolverVerify())
    assert isinstance(out, Candidate), out
    assert "renames" not in out.state["graph"]["nodes"]["solve_draft_copy1"]


#: A step added after plan that takes its place: it joins the three plans into plan.md.
MERGE = {"op": "insert", "after": "plan", "kind": "agent", "id": "merge", "tools": ["bash"],
         "takes_over": "plan", "text": "This is step 5 of 4. Join what the copies left into one."}
JOIN = ("cat plan_own_plan.md plan_copy1_plan_own_plan.md plan_copy2_plan_own_plan.md "
        "> plan.md && echo JOINED")
ACTORS = [*steps_mode.STEPS, "merge"]


@pytest.mark.parametrize("step", ["inspect", "plan", "implement", "verify"])
def test_a_step_that_was_taken_over_is_copied_with_the_names_it_leaves_its_files_under(step):
    """Refused before (E-shape): the copy kept the step's own table of names."""
    out = _parallel(step, {**MERGE, "after": step, "takes_over": step})
    assert isinstance(out, Candidate), out
    nodes = out.state["graph"]["nodes"]
    left = [name for name in steps_mode.Steps().state_dict()["graph"]["nodes"][step]["writes"][1:]
            if not name.endswith(".json")]
    assert nodes[step]["renames"]["files"] == {
        f"{step}_reply.txt": f"{step}.txt", **{name: f"{step}_own_{name}" for name in left}}
    for copy in (f"{step}_copy1", f"{step}_copy2"):
        assert nodes[copy]["renames"] == {"files": {
            f"{step}_reply.txt": f"{copy}.txt",
            **{name: f"{copy}_{step}_own_{name}" for name in left}}}
        assert set(nodes[copy]["renames"]["files"].values()) < set(nodes[copy]["writes"])
        assert set(nodes[copy]["renames"]["files"].values()) < set(nodes["merge"]["reads"])


def _two_plans(*more: dict[str, Any]) -> dict[str, Any]:
    out = _parallel("plan", *more)
    assert isinstance(out, Candidate), out
    from refactory_dsh.nn.edits import configure

    return configure(out.state, "data_parallelism", 1)


def _commands(merged: bool) -> dict[str, list[str]]:
    return {**steps_tests._commands(implement=7, verify=None), **({"merge": [JOIN]} if merged else {})}


def _plans_reached_implement(files: Any, pass_dir: Path, merged: bool) -> None:
    """Each copy's plan.md is in the pass under the copy's name, and implement has what
    was made of them: all three, or (after ``merge``) the one that joins them."""
    own = "plan_own_plan.md" if merged else "plan.md"
    for name in (own, f"plan_copy1_{own}", f"plan_copy2_{own}"):
        assert (pass_dir / name).read_text() == "set B1\n", name
        assert merged or name in files, sorted(files)
    if merged:
        assert (pass_dir / "plan.md").read_text() == "set B1\n" * 3
        assert not {"plan_own_plan.md", "plan_copy1_plan_own_plan.md"} & set(files), sorted(files)
        assert "plan.md" in files


@needs_linux
@pytest.mark.parametrize("merged", [False, True])
def test_each_copys_file_reaches_the_next_step_on_the_walker(tmp_path, sb2_env, office,
                                                             monkeypatch, merged):
    monkeypatch.setattr(steps_tests, "_state",
                        lambda **_knobs: _two_plans(*([MERGE] if merged else [])))
    monkeypatch.setattr(steps_tests, "_step_of", lambda prompt: ACTORS[
        int(re.findall(r"This is step (\d) of 4", prompt)[0]) - 1])
    model = steps_tests.StepsStub(_commands(merged))
    (record,) = steps_tests._walk(tmp_path, model).item_records
    assert record["passed"], record
    assert sorted(c["step"] for c in model.calls).count("plan") == 3
    (pass_dir,) = {p.parent for p in (tmp_path / "walk").rglob("final.json")}
    (implement,) = [c for c in model.calls if c["step"] == "implement"]
    _plans_reached_implement(implement["files"], pass_dir, merged)


@needs_linux
@needs_spine
@pytest.mark.parametrize("merged", [False, True])
def test_each_copys_file_reaches_the_next_step_on_the_spine(tmp_path, sb2_env, office,
                                                            monkeypatch, merged):
    from refactory_dsh.model import DshModelClient

    monkeypatch.setattr(steps_tests, "_state",
                        lambda **_knobs: _two_plans(*([MERGE] if merged else [])))
    root = tmp_path / "dsh"
    root.mkdir()
    log, script, cli = root / "calls.jsonl", root / "steps_dsh.py", root / "dsh"
    script.write_text(steps_tests.STEPS_DSH.format(log=str(log), steps=ACTORS,
                                                   commands=_commands(merged)))
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
    cli.chmod(0o755)
    client = DshModelClient(**AGENT_ROUTE, dsh_cli=str(cli), attempts=1, timeout_s=120)
    record = steps_tests._drain(tmp_path, client)
    assert (record["id"], record["passed"]) == (VAL, True), record
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    (implement,) = [c for c in calls if c["step"] == "implement"]
    (pass_dir,) = {p.parent for p in (tmp_path / "spine").rglob("final.json")}
    _plans_reached_implement(implement["files"], pass_dir, merged)


# ── a step that leaves only its reply, taken over and then copied ─────────────

AGAIN = {"op": "insert", "after": "solve_draft", "kind": "agent", "id": "again",
         "takes_over": "solve_draft", "text": "Write the draft again, better."}
REPLIES = {"Write the draft again, better.": ["<answer>B</answer>"], "": ["DRAFT-reply"]}


@pytest.mark.parametrize("mode, step", [(livemath_mode.SolverVerify, "solve_draft"),
                                        (livemath_mode.SolverVerify, "verify"),
                                        (item_files_ops.AgentPass, "solve")])
def test_a_reply_only_step_that_was_taken_over_is_copied(mode, step):
    """Refused before (E-shape): with no file of its own the copy kept the step's table."""
    out = _attempt([{**AGAIN, "after": step, "takes_over": step},
                    {"op": "parallelize", "steps": [step], "copies": 2}], mode=mode())
    assert isinstance(out, Candidate), out
    nodes = out.state["graph"]["nodes"]
    (left,) = nodes[step]["renames"]["files"]
    for copy in (f"{step}_copy1", f"{step}_copy2"):
        assert nodes[copy]["writes"] == [f"{copy}.txt"]
        assert nodes[copy]["renames"] == {"files": {left: f"{copy}.txt"}}
        assert f"{copy}.txt" in nodes["again"]["reads"]


@pytest.mark.parametrize("runtime", ["walker", pytest.param("spine", marks=needs_spine)])
def test_each_copys_reply_reaches_the_step_that_took_over(tmp_path, runtime):
    seed = sf.Seed("solver_verify", livemath_mode.SolverVerify, livemath=True)
    applier = sf.Applier(seed)
    out = applier.attempt(applier.seed_candidate(), AGAIN, set())
    out = applier.attempt(out, {"op": "parallelize", "steps": ["solve_draft"], "copies": 2}, set())
    assert not isinstance(out, list), out
    dsh = Scripted(tmp_path / "dsh", REPLIES)
    if runtime == "walker":
        result = sf.run_walker(seed, out.state, tmp_path / "walker", model=dsh.client())
        assert result.exit_ok, result.error
        records = result.facts["item_scores"]
    else:
        records = _on_spine(out.state, dsh, tmp_path)
    assert len(records) == ITEMS
    assert all(r["error_kind"] is None and r["error_text"] is None for r in records), records
    received = dsh.prompts("Write the draft again, better.")
    assert len(received) == ITEMS
    assert all(prompt.count("DRAFT-reply") == 3 for prompt in received), received[0]
