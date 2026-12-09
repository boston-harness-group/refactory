"""The #964 review's disguises of a GIVEN reproduction: each must stay GIVEN, so the
claim probe refuses its model calls, as main's rule did (adversarial review of #964).

Each disguised file is also delivered by the mode's agent (`_agent_delivers`), so what
refuses it is the GIVEN classification, not a missing delivery. Only a file that exists
in the run, outside the input copies, and that an agent delivered can be the agent's.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from refactory_dsh import claim_check
from test_claim_evidence import KEEPS
from test_claim_reproduction import (_shielded, CHECK, _agent_delivers, _claim_run, _probe,
                                     _run_and_stop, _satisfied, _worktree)
from test_package_check import plates, project  # noqa: F401  (fixtures)

CALLS = 3



@pytest.fixture(autouse=True)
def shielded(monkeypatch):
    """The mode's code ran shielded: what refuses each case here is the case itself."""
    _shielded(monkeypatch)

def _given_in_repo(plates):
    (plates / "repro").mkdir()
    (plates / "repro" / "r1.py").write_text(CHECK)


def _declared(ctx, value):
    brief = ctx.read_json("brief.json")
    ctx.write_json("brief.json", {
        **brief, "requires_input": [*brief["requires_input"], "reproducer"],
        "samples": {**brief["samples"], "reproducer": str(value)}})


def _refused(ctx, monkeypatch, act, match):
    _probe(monkeypatch, act, calls=CALLS)
    with pytest.raises(claim_check.Finding, match=f"made {CALLS} model call") as raised:
        _satisfied(ctx)
    assert match in raised.value.receipt["reason"], raised.value.receipt["reason"]
    assert not raised.value.receipt["reproduction"]["agent_written"]


@pytest.mark.parametrize("edit", ["comment", "whitespace", "rename"])
def test_a_tweaked_copy_of_an_in_repo_reproducer_is_given(tmp_path, project, plates,
                                                          monkeypatch, edit):
    _given_in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        text = (copy / "repro" / "r1.py").read_text()
        text = {"comment": "# mine\n" + text, "whitespace": text + "\n",
                "rename": text.replace("p.read_text()", "q.read_text()")
                              .replace("for p in", "for q in")}[edit]
        _agent_delivers(workdir, {"mine/check_claim.py": text})
        (copy / "mine").mkdir()
        (copy / "mine" / "check_claim.py").write_text(text)
        _run_and_stop(workdir, copy, [sys.executable, "mine/check_claim.py"])

    _refused(ctx, monkeypatch, act, "a copy of a file in the input")


def test_a_wrapper_that_execs_the_given_file_is_given(tmp_path, project, plates, monkeypatch):
    _given_in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        wrapper = "exec(open('repro/r1.py').read())\n"
        _agent_delivers(workdir, {"wrap.py": wrapper})
        (copy / "wrap.py").write_text(wrapper)
        _run_and_stop(workdir, copy, [sys.executable, "wrap.py"])

    _refused(ctx, monkeypatch, act, "names repro/r1.py, a file in the input")


def test_runpy_of_the_given_file_with_a_made_up_argument_is_given(tmp_path, project, plates,
                                                                  monkeypatch):
    _given_in_repo(plates)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _run_and_stop(workdir, copy, [
            sys.executable, "-c",
            "import runpy,sys; sys.argv=['r1.py']; runpy.run_path('repro/r1.py', "
            "run_name='__main__')", "dummy.py"])

    _refused(ctx, monkeypatch, act, "inline check names repro/r1.py")


def test_an_inline_check_with_a_made_up_argument_names_no_agent_file(tmp_path, project,
                                                                     plates, monkeypatch):
    """`x.py` does not exist: it cannot make the inline check the agent's."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _agent_delivers(workdir, {"x.py": "print('x')\n"})
        _run_and_stop(workdir, copy, [sys.executable, "-c", CHECK, "x.py"])

    _refused(ctx, monkeypatch, act, "names no file its agent wrote")


def test_a_made_up_file_named_by_a_built_invocation_is_not_the_agents(tmp_path, project,
                                                                      plates, monkeypatch):
    """The mode builds its own before-run naming `ghost.py`, which an agent delivered but
    which does not exist: only a file that exists in the run can be the agent's."""
    from refactory_dsh import outcomes

    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _agent_delivers(workdir, {"ghost.py": CHECK})
        before = outcomes.record_claim(workdir, outcomes.BEFORE, outcomes.ClaimRun(
            holds=True, deterministic=True, invocation={
                "kind": "script", "cmd": [sys.executable, "ghost.py"], "cwd": str(copy)}))
        outcomes.not_reproducible(workdir, before)

    _refused(ctx, monkeypatch, act, "names no file its agent wrote")


def test_a_tweaked_copy_from_a_declared_reproducer_folder_is_given(tmp_path, project, plates,
                                                                  monkeypatch):
    given = tmp_path / "given"
    given.mkdir()
    (given / "r1_overlap.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _declared(ctx, given)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        text = "# agent\n" + (Path(knobs["reproducer"]) / "r1_overlap.py").read_text()
        _agent_delivers(workdir, {"mine.py": text})
        (copy / "mine.py").write_text(text)
        _run_and_stop(workdir, copy, [sys.executable, "mine.py"])

    _refused(ctx, monkeypatch, act, "a copy of a file in the input")


def test_a_declared_reproducer_of_any_suffix_run_directly_is_given(tmp_path, project, plates,
                                                                   monkeypatch):
    given = tmp_path / "given"
    given.mkdir()
    (given / "repro.txt").write_text(CHECK.replace("'.'", "__import__('sys').argv[1]"))
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _declared(ctx, given / "repro.txt")

    def act(workdir, knobs):
        _agent_delivers(workdir, {"x.py": "print('x')\n"})
        _run_and_stop(workdir, workdir,
                      [sys.executable, knobs["reproducer"], knobs["input_dir"], "x.py"])

    _refused(ctx, monkeypatch, act, "which is an input's")


def test_a_declared_python_reproducer_copied_with_a_comment_is_given(tmp_path, project,
                                                                     plates, monkeypatch):
    given = tmp_path / "given"
    given.mkdir()
    (given / "r1.py").write_text(CHECK)
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)
    _declared(ctx, given / "r1.py")

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        text = "# agent\n" + Path(knobs["reproducer"]).read_text()
        _agent_delivers(workdir, {"mine.py": text})
        (copy / "mine.py").write_text(text)
        _run_and_stop(workdir, copy, [sys.executable, "mine.py"])

    _refused(ctx, monkeypatch, act, "was given")


def test_a_check_the_mode_wrote_but_no_agent_delivered_is_not_the_agents(tmp_path, project,
                                                                        plates, monkeypatch):
    """The builder's own code writes a new check and runs it: no agent delivered it."""
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        (copy / "check_claim.py").write_text(CHECK)
        _run_and_stop(workdir, copy, [sys.executable, "check_claim.py"])

    _refused(ctx, monkeypatch, act, "names no file its agent wrote")


def test_another_nodes_delivery_does_not_make_a_check_the_agents(tmp_path, project, plates,
                                                                 monkeypatch):
    ctx = _claim_run(tmp_path, monkeypatch, KEEPS, plates)

    def act(workdir, knobs):
        copy = _worktree(workdir, knobs)
        _agent_delivers(workdir, {"check_claim.py": CHECK}, node="not_an_agent")
        (copy / "check_claim.py").write_text(CHECK)
        _run_and_stop(workdir, copy, [sys.executable, "check_claim.py"])

    _refused(ctx, monkeypatch, act, "names no file its agent wrote")


def test_the_normal_forms_tell_small_edits_from_another_check():
    base = claim_check._forms(CHECK)
    assert base & claim_check._forms("# mine\n\n" + CHECK.replace("p.read", "q.read")
                                     .replace("for p in", "for q in") + "\n\n")
    assert not base & claim_check._forms(CHECK.replace("'A1,0.1'", "'B2,0.9'"))
    assert not claim_check._forms("") and not claim_check._forms("pass\n")


def test_a_non_python_copy_matches_without_comment_lines_or_spacing():
    script = "#!/bin/sh\nset -e\ngrep -q 'A1,0.1' p1.csv && exit 1\nexit 0\n"
    edited = "#!/bin/sh\n# the agent's\nset -e\n\n   grep -q 'A1,0.1'   p1.csv && exit 1\nexit 0"
    assert claim_check._forms(script) & claim_check._forms(edited)
    assert not claim_check._forms(script) & claim_check._forms(edited.replace("A1", "B2"))
