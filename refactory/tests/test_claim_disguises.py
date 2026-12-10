"""The #964 review's disguises of a GIVEN reproduction, under the simplified rule (#974).

GIVEN is exactly what the platform copied in as the mode's inputs: a before-run of a
file it put in the input copies, or of a byte-for-byte copy of one. A near copy (a
comment, spacing, a rename), a wrapper that runs the input's file, or a check the mode
built itself is the mode's own, and may follow a model call. That is a known gap of the
rule, and only a cost: no verdict reads it. Each case here passed main's rule before
#964 only by being refused for its calls; now each passes the probe honestly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from refactory_dsh import claim_check, outcomes
from test_claim_evidence import KEEPS
from test_claim_reproduction import (CHECK, _claim_run, _given_and_called, _own_and_called,
                                     _run_and_stop, _worktree)
from test_package_check import plates, project  # noqa: F401  (fixtures)


def _in_repo(plates):
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)


def _declared(ctx, value):
    brief = ctx.read_json("brief.json")
    ctx.write_json("brief.json", {
        **brief, "requires_input": [*brief["requires_input"], "reproducer"],
        "samples": {**brief["samples"], "reproducer": str(value)}})


def _tweaked(copy, edit):
    text = (copy / "repro" / "r1.py").read_text()
    return {"comment": "# mine\n" + text, "whitespace": text + "\n",
            "rename": text.replace("p.read_text()", "q.read_text()").replace("for p in", "for q in")}[edit]


@pytest.mark.parametrize("edit", ["comment", "whitespace", "rename"])
def test_a_near_copy_of_the_inputs_reproducer_is_the_modes_own(tmp_path, project, plates,
                                                              monkeypatch, edit):
    """Fails on fe9183c270 (its normal forms made a near copy given)."""
    _in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "mine").mkdir()
        (copy / "mine" / "check_claim.py").write_text(_tweaked(copy, edit))
        _run_and_stop(workdir, copy, [sys.executable, "mine/check_claim.py"])

    _own_and_called(ctx, monkeypatch, act)


@pytest.mark.parametrize("how", ["exec", "runpy", "ghost"])
def test_a_check_that_names_the_inputs_file_without_running_it_is_the_modes_own(
        tmp_path, project, plates, monkeypatch, how):
    """A wrapper that execs the input's file, `runpy` of it from inline code, or a
    before-run the mode built naming a file that does not exist: none of them runs, or is
    handed, a file the platform copied in. Fails on fe9183c270 (each was refused)."""
    _in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        if how == "exec":
            (copy / "wrap.py").write_text("exec(open('repro/r1.py').read())\n")
            _run_and_stop(workdir, copy, [sys.executable, "wrap.py"])
        elif how == "runpy":
            _run_and_stop(workdir, copy, [
                sys.executable, "-c", "import runpy; runpy.run_path('repro/r1.py', "
                "run_name='__main__')", "dummy.py"])
        else:
            before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.ClaimRun(
                holds=True, deterministic=True, invocation={
                    "kind": "script", "cmd": [sys.executable, "ghost.py"], "cwd": str(copy)}))
            outcomes.not_reproducible(workdir, before)

    _own_and_called(ctx, monkeypatch, act)


def test_a_declared_reproducer_of_any_suffix_run_directly_is_given(tmp_path, project, plates,
                                                                   monkeypatch):
    """The platform copied the reproducer in; the before-run runs that copy, whatever its
    suffix."""
    given = tmp_path / "given"
    given.mkdir()
    (given / "repro.txt").write_text(CHECK.replace("'.'", "__import__('sys').argv[1]"))
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _declared(ctx, given / "repro.txt")

    def act(workdir, knobs):
        _run_and_stop(workdir, workdir,
                      [sys.executable, knobs["reproducer"], knobs["input_dir"]])

    _given_and_called(ctx, monkeypatch, act, match="a file the platform copied in as an input")


def test_a_declared_reproducer_handed_to_a_check_is_given(tmp_path, project, plates,
                                                          monkeypatch):
    """The before-run is the mode's own runner, handed the input's reproducer copied
    byte for byte: the reproducer is given.

    Mutation: skip a check's arguments → not given, a pass."""
    given = tmp_path / "given"
    given.mkdir()
    (given / "r1.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _declared(ctx, given / "r1.py")

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "runner.py").write_text("import runpy, sys\nrunpy.run_path(sys.argv[1], "
                                        "run_name='__main__')\n")
        (copy / "r1.py").write_text(Path(knobs["reproducer"]).read_text())
        _run_and_stop(workdir, copy, [sys.executable, "runner.py", "r1.py"])

    _given_and_called(ctx, monkeypatch, act, match="was given r1.py, a copy of the input's")


def test_the_given_rule_reads_only_the_platforms_copies(tmp_path):
    """`given_reproduction` on its own: a run file inside the copies but not in the
    snapshot (added by the mode) is not given; one at a snapshot path is; an empty file
    copies nothing."""
    copies = tmp_path / "run" / "input-copies"
    (copies / "knob-x").mkdir(parents=True)
    (copies / "knob-x" / "r.py").write_text(CHECK)
    (copies / "knob-x" / "empty.py").write_text("")
    snapshot = {"knob-x/r.py": claim_check._sha(CHECK.encode()) + ":644",
                "knob-x/empty.py": claim_check._sha(b"") + ":644"}
    (copies / "knob-x" / "added.py").write_text("print('added')\n")
    (tmp_path / "run" / "blank.py").write_text("")

    def given(name, cwd=copies / "knob-x"):
        return claim_check.given_reproduction(
            [{"kind": "script", "cmd": [sys.executable, name], "cwd": str(cwd)}],
            copies=copies, snapshot=snapshot, run_dir=tmp_path / "run")

    assert given("r.py") and not given("added.py")
    assert not given("blank.py", cwd=tmp_path / "run")
