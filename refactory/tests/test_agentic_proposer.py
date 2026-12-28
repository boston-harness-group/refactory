"""The agentic proposer (`optim.agentic`): one sandboxed agent session per proposal.

Each test drives a real loop on the combo fixture (`combo_mode`) with a scripted agent:
a model client whose session completion runs commands as DSH runs a sealed step's (under
the seal's own runner, `seal.runner_command`), so the seal, the workspace's commands (the
shell stubs in ``bin/``), the loop's checks and the loop's train evaluation are the real
ones. No model is called.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from refactory_dsh import optim, profiles, strategies
from refactory_dsh.loop import Loop, LoopConfig, LoopError
from refactory_dsh.loop.workbench import TryRefused, Workbench
from refactory_dsh.optim import AgenticOptimizer, AutoresearchOptimizer, Candidate
from refactory_dsh.optim import agentic, agentic_workspace
from refactory_dsh.optim.repair import REPAIR_CALLS_PER_EPOCH, REPAIR_CALLS_PER_PROPOSAL
from refactory_dsh.optim.agentic_workspace import (
    BUDGET, EDITS, FAILED, GRAPH_OP, OK, REFUSED, RESET, SUBMISSION, SUBMIT, TRY, USAGE, Session)

from combo_mode import TEST, TRAIN, VAL, Combo
from test_loop import _patch_mode
from test_sealed_tools import _sealable
from test_search_combo import ComboModel

MODE = "fake/combo"
FIX = {"name": "solve__system_prompt", "patch": [{"kind": "append", "content": " fix:c2"}]}
#: A new step whose output is read: it takes over ``solve``'s file, the one the task
#: scores, and ``solve`` writes ``solve.txt`` instead.
NEW_STEP = {"after": "solve", "id": "extra_check", "takes_over": "solve"}
#: A new step nothing reads: its file is no step's input and no part of the score.
UNREAD_STEP = {"target": "solve",
               "node": {"id": "extra_check", "kind": "agent", "writes": ["extra_check.txt"],
                        "prompt_template": "Check {{question}}",
                        "system_prompt_template": "You verify."}}


class Shell:
    """What a scripted agent has: its workspace, and a shell whose every command runs
    under the session's seal, as DSH runs a sealed step's command (the runner, its
    bwrap-style profile arguments, ``--``, then the command)."""

    def __init__(self, cwd: Path, seal: dict[str, Any]) -> None:
        self.cwd = Path(cwd)
        self.seal = seal

    def sealed(self, *argv: str) -> subprocess.CompletedProcess:
        runner = [*self.seal["runner"], "--ro-bind", "/", "/", "--bind", str(self.cwd),
                  str(self.cwd), "--"]
        return subprocess.run([*runner, *argv], cwd=self.cwd, text=True, capture_output=True,
                              timeout=120)

    def run(self, command: str, *args: str) -> subprocess.CompletedProcess:
        """Run one of the workspace's commands, from the workspace, sealed."""
        return self.sealed(f"bin/{command}", *args)

    def script(self, text: str) -> subprocess.CompletedProcess:
        return self.sealed("bash", "-c", text)

    def json(self, name: str) -> Any:
        return json.loads((self.cwd / name).read_text())

    def submit(self, **fields: Any) -> None:
        (self.cwd / SUBMISSION).write_text(json.dumps(
            {"edits": self.json(EDITS), "rationale": "scripted", **fields}))


Script = Callable[[Shell], str]


class AgentModel(ComboModel):
    """`ComboModel` (the pipeline's steps answer by their system prompt) whose session
    completion runs ``script`` in the session's workspace. Each session's prompt, shell
    and what the script returned or raised is kept."""

    def __init__(self, script: Script) -> None:
        super().__init__()
        self.agent = script
        self.sessions: list[dict[str, Any]] = []

    def for_node(self, node_id: str, role: str | None = None) -> "AgentModel":
        view = object.__new__(AgentModel)
        view.__dict__ = self.__dict__.copy()
        view.node = node_id
        view._root = getattr(self, "_root", self)
        return view

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        root = getattr(self, "_root", self)
        if not prompt.startswith("# Improve a pipeline"):
            return super().complete(prompt, system=system)
        shell = Shell(kwargs["cwd"], kwargs["seal"])
        shell.workdir = Path(kwargs["workdir"])  # the session's folder under the run
        seen = {"prompt": prompt, "shell": shell, "confine": kwargs.get("confine"),
                "tools": kwargs["seal"]["tools"]}
        root.sessions.append(seen)
        try:
            seen["reply"] = root.agent(shell)
        except BaseException as exc:
            seen["raised"] = exc
            raise
        return seen["reply"]


def _parts(root: Path) -> str:
    path = root / "parts.json"
    path.write_text(json.dumps({"train": TRAIN, "val": VAL, "test": TEST}))
    return str(path)


def _loop(tmp_path: Path, script: Script, *, strategy: str = "default", run: bool = True,
          options: dict[str, Any] | None = None, strategy_options: dict[str, Any] | None = None,
          model_class: type[AgentModel] = AgentModel, **overrides: Any) -> tuple[Loop, AgentModel]:
    """A loop on the combo fixture with the agentic proposer and a scripted agent."""
    if run:
        _sealable()
    model = model_class(script)
    settings: dict[str, Any] = dict(
        epochs=1, batch_size=1, optimizer="agentic", seed=3, runs_root=tmp_path / "run",
        holdout=0.0, max_evaluations=20, strategy=strategy, integrity_judge="off",
        optimizer_options=dict(options or {}))
    settings.update(overrides)
    with _patch_mode(Combo):
        loop = strategies.create(strategy, MODE, LoopConfig(**settings),
                                 strategy_options=strategy_options, project=Path("."),
                                 model=model)
        if run:
            loop.run()
    return loop, model


def _journal(loop: Loop, event: str) -> list[dict[str, Any]]:
    lines = (loop.root / "journal.jsonl").read_text().splitlines()
    return [entry for entry in map(json.loads, lines) if entry.get("event") == event]


def _session_ok(model: AgentModel) -> None:
    """Every scripted session ran to its end (an assertion inside a script fails here)."""
    for seen in model.sessions:
        if "raised" in seen:
            raise seen["raised"]


def _fix_try_submit(shell: Shell) -> str:
    """Apply a knob edit with graph-op, try it on two train items, submit it."""
    applied = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX))
    assert applied.returncode == OK, applied.stderr
    assert shell.json(EDITS) == [{"op": "set_knob", **FIX}]
    tried = shell.run(TRY, "t2", "t1")
    assert tried.returncode == OK, tried.stderr
    summary = shell.json("tries/1/summary.json")
    assert [(row["id"], row["passed"]) for row in summary["items"]] == [("t2", True), ("t1", False)]
    assert shell.json("tries/1/t2/record.json")["exchanges"][0]["response"] == "OK:t2"
    assert (shell.cwd / "tries/1/t2/files/answer.txt").read_text() == "OK:t2"
    shell.submit(prediction="t2 passes", rationale="teach the class of t2")
    return "submitted"


# ── registration and selection ─────────────────────────────────────────────


def test_agentic_is_registered_and_chosen_by_the_optimizer_setting(tmp_path):
    """``optimizer: agentic`` builds the agentic proposer with the run's model and the
    loop's workbench; the default stays ``autoresearch``."""
    assert optim.resolve("agentic") is AgenticOptimizer
    assert "agentic" in optim.names() and "agentic" in optim.available()
    assert profiles.normalize({"optimizer": "agentic"})["optimizer"] == "agentic"
    assert LoopConfig().optimizer == "autoresearch"

    loop, model = _loop(tmp_path, lambda shell: "", run=False)
    assert isinstance(loop.optimizer, AgenticOptimizer)
    assert isinstance(loop.optimizer.workbench, Workbench)
    assert loop.optimizer.uses_model and loop.optimizer.uses_tools
    assert (loop.optimizer.session_s, loop.optimizer.max_tries, loop.optimizer.try_items) == (
        agentic.SESSION_S, agentic.MAX_TRIES, agentic.TRY_ITEMS)

    default, _ = _loop(tmp_path / "default", lambda shell: "", run=False, optimizer="autoresearch")
    assert isinstance(default.optimizer, AutoresearchOptimizer)


def test_the_budgets_are_optimizer_options_and_an_unknown_one_is_refused(tmp_path):
    loop, _ = _loop(tmp_path, lambda shell: "", run=False,
                    options={"session_s": 90, "max_tries": 2, "try_items": 3})
    assert (loop.optimizer.session_s, loop.optimizer.max_tries, loop.optimizer.try_items) == (
        90.0, 2, 3)
    with pytest.raises(LoopError, match="agentic optimizer has no option max_trys"):
        _loop(tmp_path / "typo", lambda shell: "", run=False, options={"max_trys": 2})
    with pytest.raises(LoopError, match="max_tries must be a positive integer"):
        _loop(tmp_path / "zero", lambda shell: "", run=False, options={"max_tries": 0})
    with pytest.raises(LoopError, match="autoresearch optimizer has no option session_s"):
        _loop(tmp_path / "other", lambda shell: "", run=False, optimizer="autoresearch",
              options={"session_s": 5})
    with pytest.raises(profiles.ProfileError, match="has no option max_trys"):
        profiles.normalize({"optimizer": "agentic", "optimizer_options": {"max_trys": 2}})
    with pytest.raises(profiles.ProfileError, match="autoresearch optimizer has no option"):
        profiles.normalize({"optimizer_options": {"session_s": 5}})


def test_a_run_is_refused_before_it_starts_where_the_session_cannot_be_sealed(tmp_path, monkeypatch):
    """Never run with less: no seal on the machine, or a route that cannot run a sealed
    session, refuses the run at its start, with nothing evaluated."""
    from refactory_dsh import seal, workspace

    loop, model = _loop(tmp_path, lambda shell: "", run=False)
    monkeypatch.setattr(seal, "available", lambda: (False, "no user namespaces here"))
    with _patch_mode(Combo), pytest.raises(LoopError, match="agentic optimizer runs its agent "
                                           "in a sealed workspace, and the seal cannot run here: "
                                           "no user namespaces here"):
        loop.run()
    assert model.sessions == [] and loop.evaluations == 0

    monkeypatch.setattr(seal, "available", lambda: (True, ""))
    other, model = _loop(tmp_path / "route", lambda shell: "", run=False)

    def unsealable(self):
        raise ValueError("no DSH provider is chosen for it")

    monkeypatch.setattr(AgentModel, "for_sealed", unsealable, raising=False)
    with _patch_mode(Combo), pytest.raises(LoopError, match="runs its tools sealed: no DSH "
                                           "provider is chosen for it"):
        other.run()
    assert model.sessions == [] and other.evaluations == 0


class CodexRouted(AgentModel):
    """A run whose optimizer route is a backend that cannot run a call without tools; its
    sealed session is moved to the dsh backend, as `DshModelClient.for_sealed` moves one."""

    def route(self) -> dict[str, Any]:
        return {"worker_backend": "dsh" if self.__dict__.get("moved") else "codex"}

    def for_node(self, node_id: str, role: str | None = None) -> "CodexRouted":
        view = object.__new__(CodexRouted)
        view.__dict__ = self.__dict__.copy()
        view.node = node_id
        view._root = getattr(self, "_root", self)
        return view

    def for_sealed(self) -> "CodexRouted":
        view = self.for_node(self.node)
        view.moved = True
        return view


def test_the_session_takes_the_sealed_route_not_the_no_tools_rule(tmp_path):
    """``autoresearch`` on a route that cannot run a call without tools is refused; the
    agentic proposer's session works with tools, sealed, so the same route runs it, moved
    to the sealed route."""
    def submit(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        shell.submit()
        return ""

    with pytest.raises(LoopError, match="autoresearch optimizer's calls run without tools"):
        _loop(tmp_path / "one-call", submit, model_class=CodexRouted, optimizer="autoresearch")
    loop, model = _loop(tmp_path, submit, model_class=CodexRouted)
    _session_ok(model)
    assert len(model.sessions) == 1 and len(loop.population) == 2
    assert model.sessions[0]["tools"] == ["bash"]


# ── a session: edit, try, submit ───────────────────────────────────────────


def test_a_session_edits_tries_two_items_and_its_submission_becomes_a_candidate(tmp_path):
    """The scripted agent applies an edit with graph-op, tries it on two train items
    through the loop's own evaluator, and submits; the loop validates the proposal and
    evaluates the candidate as any other, and the journal names the session's folder."""
    _sealable()
    loop, model = _loop(tmp_path, _fix_try_submit, run=False)
    ran: list[Path] = []
    evaluate = loop.evaluator.evaluate
    loop.evaluator.evaluate = lambda mode, state, workdir, **kw: (
        ran.append(Path(workdir)), evaluate(mode, state, workdir, **kw))[1]
    with _patch_mode(Combo):
        loop.run()
    _session_ok(model)
    assert len(model.sessions) == 1

    # The proposal's edits applied: the candidate holds the fix and was evaluated on train.
    seed, child = loop.population
    assert child.parent == seed.id and child.evaluated
    assert "fix:c2" in child.state["knobs"]["solve__system_prompt"]["value"]
    assert "fix:c2" not in seed.state["knobs"]["solve__system_prompt"]["value"]
    assert child.own_edits() == [{"op": "set_knob", **FIX}]
    assert loop.proposals[child.id]["rationale"] == "teach the class of t2"
    assert loop.proposals[child.id]["prediction"] == "t2 passes"

    # The try ran through the loop's evaluator, in the candidate's own occasion folder,
    # on the two items named, and counted as rollouts, not as an evaluation.
    (tried,) = _journal(loop, "try")
    assert tried["items"] == ["t2", "t1"] and tried["id"] == child.id
    assert tried["workdir"] == f"runs/{child.id}/occasions/try_1"
    assert loop.root / tried["workdir"] in ran
    assert tried["rollouts"] == 2 and tried["exit_ok"]
    assert loop.evaluations == 2  # the seed and the child

    # The session's record: journaled, and its folder under the run keeps what it made.
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and session["ended"] == "done"
    assert session["parent"] == seed.id and session["tries"] == 1
    assert session["submitted"] == [{"op": "set_knob", **FIX}]
    assert session["tried"] == {"try": 1, "score": 0.5, "items": ["t2", "t1"]}
    assert session["budget_hit"] == []
    folder = loop.root / session["session"]
    assert folder.is_relative_to(loop.root)
    kept = json.loads((folder / SUBMISSION).read_text())
    assert kept["edits"] == session["submitted"]
    assert json.loads((folder / EDITS).read_text()) == session["submitted"]
    assert json.loads((folder / "tries/1/summary.json").read_text())["score"] == 0.5
    assert json.loads((folder / "tries/1/t2.json").read_text())["passed"] is True
    assert (folder / "prompt.md").read_text() == model.sessions[0]["prompt"]
    assert (folder / "reply.md").read_text() == "submitted"
    assert json.loads((folder / "session.json").read_text())["outcome"] == "proposal"
    # The workspace itself is gone once the session is kept.
    assert not model.sessions[0]["shell"].cwd.exists()


def test_the_session_is_sealed_in_its_workspace_and_told_generically(tmp_path):
    """The agent's shell is sealed: its HOME and working directory are the workspace, it
    writes nowhere else and reads nothing of the run (the journal, the candidates' run
    folders, the session's own folder). The instructions carry the budgets and the
    default task and name no item, step or task of the fixture."""
    run = tmp_path / "run"
    seen: dict[str, Any] = {}

    def look(shell: Shell) -> str:
        seen["cwd"] = str(shell.cwd)
        seen["where"] = shell.script("echo $HOME; pwd").stdout.split()
        seen["journal"] = shell.script(f"cat {run}/journal.jsonl")
        seen["runs"] = shell.script(f"ls {run}/runs")
        seen["run"] = shell.script(f"ls -A {run}").stdout.split()
        seen["outside"] = shell.script(f"echo x > {run}/written-by-the-agent; echo x > /tmp/w")
        seen["inside"] = shell.script("echo x > note.txt && cat note.txt")
        seen["readme"] = (shell.cwd / "README.md").read_text()
        return ""

    loop, model = _loop(tmp_path, look, options={"session_s": 600, "max_tries": 5, "try_items": 2})
    _session_ok(model)
    prompt = model.sessions[0]["prompt"]
    assert model.sessions[0]["tools"] == ["bash"] and model.sessions[0]["confine"] is True
    assert Path(seen["cwd"]).is_relative_to(run)
    assert seen["where"] == [seen["cwd"], seen["cwd"]]
    assert (run / "journal.jsonl").exists() and (run / "runs").is_dir()
    assert seen["journal"].returncode != 0 and seen["journal"].stdout == ""
    assert seen["runs"].returncode != 0 and seen["runs"].stdout == ""
    # Of the run folder its shell sees only the path down to its own workspace.
    assert seen["run"] == ["proposer"] and len(list(run.iterdir())) > 3
    assert not (run / "written-by-the-agent").exists()
    assert seen["inside"].stdout == "x\n"
    (session,) = _journal(loop, "agentic_session")
    assert session["sandbox"] == "sealed: its files only, no network"
    assert agentic.DEFAULT_TASK in prompt
    assert "has 10 minutes of working time" in prompt
    assert "You have 5 tries, each on at most 2 items" in prompt
    # Generic: no item id, step id, knob or task of the fixture is in the instructions.
    for word in (*TRAIN, "solve", "prep", "finish", "search_combo_task", "fix:"):
        assert not re.search(rf"\b{re.escape(word)}\b", prompt), word
    assert "`set_knob`" in seen["readme"] and f"bin/{GRAPH_OP} {MODE}" in seen["readme"]


def test_graph_op_refuses_as_the_loop_does_and_reset_returns_to_the_parent(tmp_path):
    """An edit the run's checks refuse is refused by the command with the loop's reason
    and changes nothing; a dry run changes nothing; reset drops the applied edits."""
    def explore(shell: Shell) -> str:
        frozen = shell.run(GRAPH_OP, MODE, "set_knob", "--args",
                           json.dumps({"name": "no_such_knob", "value": "x"}))
        assert frozen.returncode == REFUSED and "nothing was changed" in frozen.stderr
        assert "no_such_knob" in frozen.stderr and shell.json(EDITS) == []
        other = shell.run(GRAPH_OP, "other/mode", "set_knob", "--args", json.dumps(FIX))
        assert other.returncode == USAGE and f"holds {MODE}" in other.stderr
        dry = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX), "--dry-run")
        assert dry.returncode == OK and "dry run" in dry.stdout and shell.json(EDITS) == []
        before = (shell.cwd / "pipeline/mode.py").read_text()
        applied = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
        assert applied.returncode == OK, applied.stderr
        assert "extra_check" in applied.stdout  # the change to the pipeline's outline
        assert "extra_check" in (shell.cwd / "pipeline/mode.py").read_text()
        assert "extra_check" in shell.json("pipeline/state.json")["graph"]["nodes"]
        again = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
        assert again.returncode == REFUSED and shell.json(EDITS) == [{"op": "insert", **NEW_STEP}]
        assert shell.run(RESET).returncode == OK
        assert shell.json(EDITS) == [] and (shell.cwd / "pipeline/mode.py").read_text() == before
        helped = shell.run(GRAPH_OP, "-h")
        assert helped.returncode == OK and "insert_after" in helped.stdout
        # Two commands at once each get their own answer (a sealed shell's process ids
        # repeat, so a call is not named by its process).
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(4) as pool:
            calls = [pool.submit(shell.run, *argv) for argv in (
                (RESET,), (GRAPH_OP, "-h"), (RESET,), (GRAPH_OP, "other/mode", "set_knob"))]
            done = [call.result() for call in calls]
        assert [d.returncode for d in done] == [OK, OK, OK, USAGE], [d.stderr for d in done]
        assert "the parent's again" in done[0].stdout and "insert_after" in done[1].stdout
        assert "the parent's again" in done[2].stdout and f"holds {MODE}" in done[3].stderr
        return ""

    loop, model = _loop(tmp_path, explore)
    _session_ok(model)
    assert _journal(loop, "try") == []
    assert len(loop.population) == 1


# ── budgets and failures: recorded with their reason ───────────────────────


def _no_proposal(loop: Loop, how: str = "NothingSubmitted") -> dict[str, Any]:
    """The one session of ``loop`` proposed nothing: by its own end (``NothingSubmitted``),
    or cut off by a fault (``SessionFailed``); the records tell the two apart."""
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "none" and "submitted" not in session
    assert len(loop.population) == 1
    assert loop.optimizer.proposal_failures == [f"{how}: {session['reason']}"]
    return session


def test_the_try_budget_ends_trying_and_a_session_that_submits_nothing_proposes_nothing(tmp_path):
    def greedy(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        many = shell.run(TRY, "t1", "t2", "t3")
        assert many.returncode == USAGE and "at most 2 items per try" in many.stderr
        assert shell.run(TRY, "t1").returncode == OK
        assert shell.run(TRY, "t2").returncode == OK
        spent = shell.run(TRY, "t3")
        assert spent.returncode == BUDGET and "2 tries are spent" in spent.stderr
        assert not (shell.cwd / "tries/3").exists()
        return "gave up"

    loop, model = _loop(tmp_path, _turns(greedy, lambda shell: "I withdraw"),
                        options={"max_tries": 2, "try_items": 2})
    _session_ok(model)
    session = _no_proposal(loop)
    assert session["ended"] == "done" and session["tries"] == 2
    assert session["budget_hit"] == ["max_tries"]
    # Its edit was applied and nothing submitted, so it was given a last turn.
    assert session["reason"] == (f"the session ended and it wrote no {SUBMISSION} "
                                 "(its 2 tries were spent); given a last turn to submit or "
                                 "withdraw, it submitted nothing")
    assert [entry["items"] for entry in _journal(loop, "try")] == [["t1"], ["t2"]]
    assert loop.rollouts == len(TRAIN + VAL + TEST) + 2  # the seed's train run, and two tries


class _WorkingTime:
    """A turn's working time, ended when the test says so and not by how fast the machine
    answers a command: `end` makes the turn's time over (until the next turn begins) and
    returns once the session has stopped taking commands."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.over, self.session = threading.Event(), None
        left, begin = Session.left, Session.begin

        def is_left(session: Session) -> float:
            self.session = session
            return -1.0 if self.over.is_set() else left(session)

        def begins(session: Session, think_s: float) -> None:
            self.over.clear()
            begin(session, think_s)

        monkeypatch.setattr(Session, "left", is_left)
        monkeypatch.setattr(Session, "begin", begins)

    def end(self) -> None:
        self.over.set()
        until = time.monotonic() + 120
        while self.session is None or not self.session.closed:
            assert time.monotonic() < until, "the session's time did not end"
            time.sleep(0.02)


def test_the_wall_clock_ends_a_session_that_does_not_submit(tmp_path, monkeypatch):
    monkeypatch.setattr(agentic, "GRACE_S", 20.0)
    clock = _WorkingTime(monkeypatch)
    late: dict[str, Any] = {}

    def slow(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        clock.end()
        late["command"] = shell.run(TRY, "t2")  # after its time: answered, not run
        return "too late"

    loop, model = _loop(tmp_path, _turns(slow, lambda shell: "I withdraw"), options={"session_s": 600})
    _session_ok(model)
    session = _no_proposal(loop)
    assert session["ended"] == "wall" and session["budget_hit"] == ["session_s"]
    assert session["reason"] == (f"its wall clock ended and it wrote no {SUBMISSION}; given a "
                                 "last turn to submit or withdraw, it submitted nothing")
    assert session["last_turn"]["ended"] == "done"
    assert session["edits_applied"] == [{"op": "set_knob", **FIX}]
    assert late["command"].returncode == BUDGET and "seconds are over" in late["command"].stderr
    assert _journal(loop, "try") == []


def test_the_wall_clock_takes_the_submission_as_it_stands(tmp_path, monkeypatch):
    monkeypatch.setattr(agentic, "GRACE_S", 20.0)
    clock = _WorkingTime(monkeypatch)

    def submits_then_lingers(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        shell.submit()
        clock.end()
        return "still exploring"

    loop, model = _loop(tmp_path, submits_then_lingers, options={"session_s": 600})
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and session["ended"] == "wall"
    assert session["budget_hit"] == ["session_s"] and session["tried"] is None
    assert session["reason"] == "its wall clock ended; the submission as it stood was taken"
    assert len(loop.population) == 2


@pytest.mark.parametrize("written, reason", [
    ("{not json", f"its {SUBMISSION} is not JSON"),
    (json.dumps({"rationale": "no edits"}), f"its {SUBMISSION} holds no change"),
    (json.dumps({"edits": ["set the knob"]}), "is not an edit object naming its op"),
])
def test_an_unreadable_submission_proposes_nothing_and_says_why(tmp_path, written, reason):
    def writes(shell: Shell) -> str:
        (shell.cwd / SUBMISSION).write_text(written)
        return ""

    loop, model = _loop(tmp_path, writes)
    _session_ok(model)
    assert reason in _no_proposal(loop)["reason"]


def test_a_failed_session_proposes_nothing_and_says_why(tmp_path):
    """A session whose completion fails yields no proposal, even with a submission."""
    def crashes(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        shell.submit()
        raise RuntimeError("the worker died")

    loop, model = _loop(tmp_path, crashes)
    session = _no_proposal(loop, "SessionFailed")
    assert session["ended"] == "failed"
    assert session["reason"] == "the session failed: RuntimeError: the worker died"


# ── what the workspace holds: train items only ─────────────────────────────


def test_the_workspace_holds_train_items_only_and_a_try_takes_no_other(tmp_path):
    """A run with val and test items, in its second epoch (the first epoch's child was
    scored on val by then): the session's workspace names no val or test item anywhere,
    holds no val or test score, copies none of the harness's own files from an item's
    folder, and a try on a val or test item is refused without running."""
    held_out = re.compile(r"\b(?:" + "|".join(VAL + TEST) + r")\b")
    looked: list[dict[str, Any]] = []

    def audit(shell: Shell) -> str:
        files = sorted(path for path in shell.cwd.rglob("*") if path.is_file())
        names = [str(path.relative_to(shell.cwd)) for path in files]
        leaks = [name for name, path in zip(names, files)
                 if held_out.search(name) or held_out.search(path.read_text(errors="replace"))]
        refused = [shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(
            {"name": "solve__system_prompt",
             "patch": [{"kind": "append", "content": f" fix:c{len(looked) + 2}"}]}))]
        refused += [shell.run(TRY, item) for item in ("v1", "x1", "t1")]
        looked.append({
            "names": names, "leaks": leaks, "facts": shell.json("facts.json"),
            "items": [entry["id"] for entry in shell.json("items.json")],
            "codes": [done.returncode for done in refused],
            "said": [done.stderr for done in refused[1:3]]})
        shell.submit()
        return ""

    loop, model = _loop(tmp_path, audit, epochs=2, val_gate=True, selection="single",
                        parts_manifest=_parts(tmp_path))
    _session_ok(model)
    assert len(looked) == 2, "one session per epoch"
    assert _journal(loop, "part_result"), "the run scored val before the second session"
    for seen in looked:
        assert seen["leaks"] == []
        assert seen["items"] == TRAIN
        assert seen["codes"] == [OK, USAGE, USAGE, OK]
        assert seen["said"] == [f"{TRY}: not a training item of this run: {item}; nothing ran\n"
                                for item in ("v1", "x1")]
        folders = [name for name in seen["names"] if name.startswith("parent/")]
        assert sorted({name.split("/")[1] for name in folders}) == TRAIN
        assert not [name for name in seen["names"] if any(
            part in (".refactory", ".item_record.json", ".done", "subset.json", "manifest.json")
            for part in Path(name).parts)]
        assert "parent/t1/files/answer.txt" in seen["names"]
        assert "parent/t1/files/current_item.json" in seen["names"]
    # Empty at the start of the run; then the run's own candidates, with train scores only.
    assert looked[0]["facts"] == {"candidates": [], "refusals": []}
    (first,) = looked[1]["facts"]["candidates"]
    assert first["id"] == loop.population[1].id and first["train_score"] == loop.population[1].score
    assert set(first) == {"id", "parent", "edits", "train_score", "evaluated", "rationale"}
    # Only train items were ever tried.
    assert {item for entry in _journal(loop, "try") for item in entry["items"]} == {"t1"}


def test_the_workbench_returns_only_train_records_and_folders(tmp_path):
    """`Workbench.results` filters by the train part itself: a record or a pass folder of
    another part in the candidate's run folder is never returned."""
    run = tmp_path / "runs" / "cand"
    for item in ("t1", "v1"):
        marker = run / "passes" / "data" / f"{item}_0" / ".refactory" / "pass.json"
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps({"node": "data", "item": item}))
    loop = SimpleNamespace(
        root=tmp_path, _train_ids=lambda: ["t1", "t2"],
        _train_item_records={"cand": [{"id": "t1", "score": 1.0}, {"id": "v1", "score": 0.0}]})
    records, folders = Workbench(loop).results(SimpleNamespace(id="cand"))
    assert [record["id"] for record in records] == ["t1"]
    assert folders == {"t1": run / "passes" / "data" / "t1_0"}
    with pytest.raises(TryRefused, match="not a training item of this run: v1"):
        Workbench(loop).try_items(SimpleNamespace(id="cand"), SimpleNamespace(id="seed"), ["t1", "v1"])


def test_an_items_harness_files_and_links_are_never_copied(tmp_path):
    """Of an item's pass folder the workspace gets the files its steps read and wrote:
    not the harness's own, not a link, and a file over the size limit only by name."""
    from refactory_dsh.optim import agentic_workspace as ws

    source = tmp_path / "pass"
    (source / ".refactory").mkdir(parents=True)
    (source / ".refactory" / "gold_feedback.json").write_text("{}")
    (source / ".item_record.json").write_text("{}")
    (source / "answer.txt").write_text("OK")
    (source / "sub").mkdir()
    (source / "sub" / "notes.txt").write_text("n")
    (source / "big.bin").write_bytes(b"0" * (ws.MAX_FILE_BYTES + 1))
    secret = tmp_path / "grader-only.txt"
    secret.write_text("gold")
    (source / "linked.txt").symlink_to(secret)
    (source / "linked-dir").symlink_to(tmp_path)
    (tmp_path / "out").mkdir()
    ws._write_item(ws._Beneath(tmp_path / "out"), "t1", {"id": "t1"}, source)
    copied = sorted(str(path.relative_to(tmp_path / "out" / "t1"))
                    for path in (tmp_path / "out").rglob("*") if path.is_file())
    assert copied == ["files/answer.txt", "files/sub/notes.txt", "omitted.json", "record.json"]
    assert json.loads((tmp_path / "out" / "t1" / "omitted.json").read_text()) == [
        {"file": "big.bin", "bytes": ws.MAX_FILE_BYTES + 1}]


def test_a_link_the_agent_plants_is_never_followed_by_the_run(tmp_path):
    """The agent owns its workspace and the run is not sealed: where the agent replaces a
    folder or file the run writes (``pipeline/``, ``tries/``, ``edits.json``, a command's
    answer) with a link to a folder outside, the run writes nothing through it, and a
    request or a submission that is a link is not read."""
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "mode.py").write_text("ORIGINAL")
    (victim / "edits-target.json").write_text("ORIGINAL")
    (victim / "submission.json").write_text(json.dumps({"edits": [{"op": "set_knob", **FIX}]}))
    (victim / "command").write_text(RESET)

    def plants(shell: Shell) -> str:
        planted = shell.script(
            f"rm -rf pipeline tries edits.json && ln -s {victim} pipeline && ln -s {victim} tries"
            f" && ln -s {victim}/edits-target.json edits.json"
            f" && ln -s {victim} .commands/request-planted"
            f" && ln -s {victim}/submission.json submission.json")
        assert planted.returncode == 0, planted.stderr
        applied = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX))
        assert applied.returncode == OK, applied.stderr
        assert shell.run(TRY, "t2").returncode == OK
        for name in ("pipeline", "tries", EDITS):
            assert not (shell.cwd / name).is_symlink(), name
        assert shell.json(EDITS) == [{"op": "set_knob", **FIX}]
        assert shell.json("tries/1/summary.json")["items"][0]["passed"] is True
        assert not (shell.cwd / ".commands/request-planted").exists()
        return ""

    loop, model = _loop(tmp_path, _turns(plants, lambda shell: "I withdraw"))
    _session_ok(model)
    assert sorted(path.name for path in victim.iterdir()) == [
        "command", "edits-target.json", "mode.py", "submission.json"]
    assert (victim / "mode.py").read_text() == "ORIGINAL"
    assert (victim / "edits-target.json").read_text() == "ORIGINAL"
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "none" and "cannot be read" in session["reason"]
    assert len(loop.population) == 1


def test_a_submission_that_is_a_link_is_not_followed(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"edits": [{"op": "set_knob", **FIX}]}))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / SUBMISSION).symlink_to(outside)
    session = Session(workspace, bench=None, parent=Candidate.from_state({"graph": {}, "knobs": {}}),
                      mode_id=MODE)
    with pytest.raises(Exception, match=f"its {SUBMISSION} cannot be read"):
        session.submission()


# ── under the structure step ───────────────────────────────────────────────


def test_structure_step_keeps_one_addition_from_an_agentic_session(tmp_path):
    """The structure step with ``optimizer: agentic``: one session, told the step's own
    purpose, adds one step with graph-op, tries it on two items and submits; the step
    keeps it as its one addition, through the same checks as any proposal."""
    def add_a_step(shell: Shell) -> str:
        knob_only = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX))
        assert knob_only.returncode == REFUSED and "E-structure" in knob_only.stderr
        applied = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
        assert applied.returncode == OK, applied.stderr
        tried = shell.run(TRY, "t1", "t2")
        assert tried.returncode == OK, tried.stderr
        # The new pipeline ran: ``solve`` wrote under its new name, the new step the answer.
        assert (shell.cwd / "tries/1/t1/files/solve.txt").exists()
        assert (shell.cwd / "tries/1/t1/files/answer.txt").exists()
        shell.submit(addresses="scripted", flow_change="a check after solve",
                     prediction="no item breaks")
        return "one addition"

    loop, model = _loop(tmp_path, add_a_step, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 1, "removals": 0})
    _session_ok(model)
    assert len(model.sessions) == 1
    assert "Propose exactly one structural change that adds to the pipeline" in (
        model.sessions[0]["prompt"])
    state = loop.strategy_state_dict()
    assert (state["additions_kept"], state["removals_kept"]) == (1, 0), state
    (kept,) = state["kept"]
    assert kept["kind"] == "agent"
    child = next(c for c in loop.population if c.id == kept["candidate"])
    assert "extra_check" in child.state["graph"]["nodes"]
    assert loop._proposal_notes[child.id]["flow_change"] == "a check after solve"
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and session["tried"]["items"] == ["t1", "t2"]
    assert [entry["id"] for entry in _journal(loop, "try")] == [child.id]
    assert {entry["id"] for entry in _journal(loop, "smoke")} == {child.id}


# ── review fixes: one session per round, in-session checks, baseline, budgets ──

UNKNOWN = {"edits": [{"op": "no_such_operator", "step": "solve"}], "rationale": "scripted"}


def test_a_refused_submission_is_fixed_inside_the_session(tmp_path):
    """The agent has its submission checked by the run's own checks, is told why it is
    refused, fixes it and checks again, all in one session; the record says how often it
    checked and that the submitted edits are the applied ones."""
    def fixes(shell: Shell) -> str:
        nothing = shell.run(SUBMIT)
        assert nothing.returncode == REFUSED and f"it wrote no {SUBMISSION}" in nothing.stderr
        (shell.cwd / SUBMISSION).write_text(json.dumps(UNKNOWN))
        refused = shell.run(SUBMIT)
        assert refused.returncode == REFUSED and "no_such_operator" in refused.stderr
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        shell.submit()
        passed = shell.run(SUBMIT)
        assert passed.returncode == OK and "passes the run's checks" in passed.stdout
        assert "no try of this session ran exactly these edits" in passed.stdout
        return ""

    loop, model = _loop(tmp_path, fixes)
    _session_ok(model)
    assert len(model.sessions) == 1 and len(loop.population) == 2
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and session["submission_checks"] == 3
    assert session["submitted_is_applied"] is True and "refused" not in session
    assert "bin/refactory-submit" in model.sessions[0]["prompt"]


def test_a_submission_the_last_check_refuses_goes_to_the_loop_and_back_to_the_proposer(tmp_path):
    """A submission the session's own last check refuses is handed to the loop as it is:
    the loop refuses it and records it as any proposal, and, the refusal being one a
    repair may fix, sends it back to the proposer: a reopened session. It answers the
    same refused change, which is no repair, so it is not sent back again."""
    def leaves_it(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        (shell.cwd / SUBMISSION).write_text(json.dumps(UNKNOWN))
        return ""

    loop, model = _loop(tmp_path, leaves_it, attempts=3)
    _session_ok(model)
    assert len(model.sessions) == 2 and len(loop.population) == 1
    first, again = _journal(loop, "agentic_session")
    assert first["outcome"] == "proposal" and first["submitted_is_applied"] is False
    assert first["refused"] and "no_such_operator" in first["refused"][0]
    assert first["reason"] == ("the session ended and the session's last check refused its "
                               "submission; it goes to the loop as it is")
    assert again["reopened"]["edits"] == UNKNOWN["edits"] and again["reopened"]["applied"] is False
    assert again["reopened"]["reasons"][0].startswith("E-op")
    assert loop.optimizer.proposal_failures == []
    (rejection,) = loop.rejections
    assert rejection.edit == UNKNOWN["edits"][0] and rejection.reasons[0].startswith("E-op")


def test_a_submission_refused_at_the_sessions_end_is_in_the_next_sessions_facts(tmp_path):
    """The refusal is one of the run's rejections (journaled and counted with the round's),
    so the next session's ``facts.json`` lists the refused edit with why."""
    facts: list[dict[str, Any]] = []

    def leaves_it(shell: Shell) -> str:
        facts.append(shell.json("facts.json"))
        (shell.cwd / SUBMISSION).write_text(json.dumps(UNKNOWN))
        return ""

    loop, model = _loop(tmp_path, leaves_it, epochs=2)
    _session_ok(model)
    assert facts[0] == {"candidates": [], "refusals": []}
    (listed,) = facts[1]["refusals"]  # the next session is the one reopened on it
    assert listed["edit"] == UNKNOWN["edits"][0]
    assert listed["reasons"][0].startswith("E-op") and "no_such_operator" in listed["reasons"][0]
    assert [r.edit for r in loop.rejections] == [UNKNOWN["edits"][0]] * 2
    assert len(_journal(loop, "rejection")) == 2


FIX3 = {"name": "solve__system_prompt", "patch": [{"kind": "append", "content": " fix:c3"}]}


def _submits(fix: dict[str, Any]) -> Script:
    """A scripted agent that submits one knob edit, written straight to the file."""
    def run(shell: Shell) -> str:
        (shell.cwd / SUBMISSION).write_text(json.dumps(
            {"edits": [{"op": "set_knob", **fix}], "rationale": "scripted"}))
        return "submitted"
    return run


def _smoke_refuses(monkeypatch, loop: Loop, reason: str, when: str = "fix:c2") -> None:
    """The loop's smoke check, a check only the loop makes and only after a session,
    refuses every candidate whose solve prompt holds ``when``."""
    monkeypatch.setattr(type(loop), "_smoke_check", lambda self, parent, candidate, **_: (
        [reason] if when in candidate.state["knobs"]["solve__system_prompt"]["value"]
        else candidate))


def test_a_change_refused_after_its_session_goes_back_to_the_proposer(tmp_path, monkeypatch):
    """The loop refuses the session's change after the session ended, for a reason a
    repair may fix: the proposer gets a reopened session, shorter than the first, in a
    fresh workspace with its own edits applied and the exact reasons; the change it
    submits there is checked as any proposal and becomes the candidate."""
    seen: dict[str, Any] = {}

    def fixes(shell: Shell) -> str:
        seen["edits"], seen["refused"] = shell.json(EDITS), shell.json("refused.json")
        seen["view"] = (shell.cwd / "pipeline/state.json").read_text()
        assert shell.run(RESET).returncode == OK
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX3)).returncode == OK
        shell.submit()
        return "fixed"

    _sealable()
    loop, model = _loop(tmp_path, _turns(_submits(FIX), fixes), run=False, attempts=3,
                        options={"session_s": 600, "max_tries": 6})
    _smoke_refuses(monkeypatch, loop, "E-smoke: scripted refusal")
    with _patch_mode(Combo):
        loop.run()
    _session_ok(model)
    assert len(model.sessions) == 2 and len(loop.population) == 2
    assert seen["edits"] == [{"op": "set_knob", **FIX}] and "fix:c2" in seen["view"]
    assert seen["refused"]["edits"] == seen["edits"] and seen["refused"]["rationale"] == "scripted"
    assert seen["refused"]["reasons"] == ["E-smoke: scripted refusal"]
    asked = model.sessions[1]["prompt"]
    assert "## Where this session starts" in asked and "- E-smoke: scripted refusal\n" in asked
    assert f"Its edits are applied here (`{EDITS}`)" in asked
    assert "has 5 minutes of working time" in asked and "You have 3 tries" in asked
    assert "## Where this session starts" not in model.sessions[0]["prompt"]
    first, again = _journal(loop, "agentic_session")
    assert "reopened" not in first and first["budgets"]["session_s"] == 600
    assert again["reopened"] == {"edits": seen["edits"], "applied": True,
                                 "reasons": ["E-smoke: scripted refusal"]}
    assert again["budgets"]["session_s"] == 300 and again["budgets"]["max_tries"] == 3
    assert again["outcome"] == "proposal" and again["session"] != first["session"]
    (rejection,) = loop.rejections
    assert rejection.reasons == ["E-smoke: scripted refusal"]
    assert rejection.repaired == loop.population[1].id
    assert "fix:c3" in loop.population[1].state["knobs"]["solve__system_prompt"]["value"]
    assert _journal(loop, "repair_calls")[-1]["calls"] == 1


def test_a_reopened_session_is_bounded_per_proposal_and_per_epoch(tmp_path, monkeypatch):
    """A proposer whose every answer is another change the loop refuses is reopened
    twice for one proposal, and three times in an epoch over all its proposals: the
    existing repair limits."""
    answers: list[int] = []

    def another(shell: Shell) -> str:
        answers.append(1)
        return _submits({**FIX, "patch": [{"kind": "append",
                                           "content": f" fix:c2 again {len(answers)}"}]})(shell)

    _sealable()
    loop, model = _loop(tmp_path, another, run=False, attempts=3)
    _smoke_refuses(monkeypatch, loop, "E-smoke: scripted refusal")
    with _patch_mode(Combo):
        loop.run()
    _session_ok(model)
    assert len(model.sessions) == 1 + REPAIR_CALLS_PER_PROPOSAL and len(loop.population) == 1
    assert [bool(s.get("reopened")) for s in _journal(loop, "agentic_session")] == [False, True, True]
    assert loop.optimizer.repairs_used(loop.epoch) == REPAIR_CALLS_PER_PROPOSAL
    # The epoch's bound: with its calls spent, a refused change is not sent back.
    loop.optimizer.__dict__["_repair_calls"][loop.epoch] = REPAIR_CALLS_PER_EPOCH
    before = len(model.sessions)
    refused = optim.Proposal(edits=({"op": "set_knob", **FIX},), parent=loop.population[0].id)
    assert loop.optimizer.repair_refused(
        loop._repair_context(), refused, ["E-smoke: scripted refusal"], loop.population[0],
        lambda fixed: ["E-smoke: scripted refusal"]) is None
    assert len(model.sessions) == before


def test_a_refusal_no_repair_may_fix_does_not_reopen_the_session(tmp_path, monkeypatch):
    """Only a refusal about mechanics goes back (`repair.repairable`): one about the
    idea is recorded, and the round has no second session."""
    _sealable()
    loop, model = _loop(tmp_path, _submits(FIX), run=False, attempts=3)
    assert loop.optimizer.asks_again is False and loop.optimizer.k == 1
    _smoke_refuses(monkeypatch, loop, "E-integrity: scripted refusal")
    with _patch_mode(Combo):
        loop.run()
    _session_ok(model)
    assert len(model.sessions) == 1 and len(loop.population) == 1
    assert [r.reasons for r in loop.rejections] == [["E-integrity: scripted refusal"]]


def test_setting_a_knob_again_replaces_the_sessions_earlier_edit_of_it(tmp_path):
    def twice(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        again = {"name": FIX["name"], "patch": [{"kind": "append", "content": " fix:c3"}]}
        second = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(again))
        assert second.returncode == OK, second.stderr
        assert "replaces edit 1, your earlier set_knob of solve__system_prompt" in second.stdout
        assert shell.json(EDITS) == [{"op": "set_knob", **again}]
        value = shell.json("pipeline/state.json")["knobs"][FIX["name"]]["value"]
        assert "fix:c3" in value and "fix:c2" not in value
        shell.submit()
        return ""

    loop, model = _loop(tmp_path, twice)
    _session_ok(model)
    child = loop.population[1]
    assert len(child.own_edits()) == 1
    assert "fix:c3" in child.state["knobs"][FIX["name"]]["value"]


def test_a_try_with_no_edit_runs_the_parent_and_every_try_has_the_sessions_seed(tmp_path):
    """The baseline: a try before any edit runs the parent, counts as a try, and runs
    with the same seed as the tries of the change, so the two compare like with like."""
    def compares(shell: Shell) -> str:
        base = shell.run(TRY, "t2")
        assert base.returncode == OK and "ran the parent (no edit applied)" in base.stdout
        assert shell.json("tries/1/summary.json")["edits"] == []
        assert shell.json("tries/1/summary.json")["items"][0]["passed"] is False
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        assert shell.run(TRY, "t2").returncode == OK
        assert shell.json("tries/2/summary.json")["items"][0]["passed"] is True
        assert shell.run(TRY, "t2").returncode == BUDGET  # the baseline counted
        shell.submit()
        return ""

    loop, model = _loop(tmp_path, compares, options={"max_tries": 2}, val_gate=True,
                        selection="single", parts_manifest=_parts(tmp_path))
    _session_ok(model)
    seed, child = loop.population[:2]
    base, changed = _journal(loop, "try")
    assert (base["id"], changed["id"]) == (seed.id, child.id)
    assert base["seed"] == changed["seed"] and base["seed"] is not None
    (session,) = _journal(loop, "agentic_session")
    assert session["tries"] == 2 and session["tried"]["try"] == 2


def test_a_request_the_run_cannot_handle_is_recorded_and_the_rest_are_served(tmp_path, monkeypatch):
    """The reviewer's probe: a request folder the run can neither read nor remove. It is
    recorded once as a failure of the session, the commands after it are answered, also
    after the session's time is over, and the session ends in its proposal."""
    monkeypatch.setattr(agentic, "GRACE_S", 20.0)
    clock = _WorkingTime(monkeypatch)

    def blocks(shell: Shell) -> str:
        made = shell.script("mkdir -p .commands/request-abc/sub && chmod 000 .commands/request-abc")
        assert made.returncode == 0, made.stderr
        time.sleep(0.5)
        try:
            applied = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX))
            assert applied.returncode == OK, applied.stderr
            shell.submit()
            clock.end()  # past the session's time
            late = shell.run(RESET)
            assert late.returncode == BUDGET and "seconds are over" in late.stderr
        finally:
            shell.script("chmod 700 .commands/request-abc")
        return ""

    loop, model = _loop(tmp_path, blocks, options={"session_s": 600})
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and session["ended"] == "wall"
    (failure,) = session["command_failures"]
    assert failure.startswith("the request request-abc could not be handled: PermissionError")
    assert len(loop.population) == 2


class _NoBench:
    """A bench whose try must not be reached."""

    def try_items(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the try started")


def _bare_session(tmp_path: Path, **fields: Any) -> Session:
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True)
    return Session(workspace, bench=_NoBench(), mode_id=MODE,
                   parent=Candidate.from_state({"graph": {}, "knobs": {}}), **fields)


def test_a_try_that_would_overrun_the_session_does_not_start(tmp_path):
    session = _bare_session(tmp_path, ends_at=time.monotonic() + 2.0, durations={"t1": 30.0})
    code, out, err = session._try(["t1"])
    assert code == BUDGET and session.tries == [] and session.budget_hits == ["wall"]
    assert "not started: the session ends in" in err and "needs at least 30" in err
    # With time for it, it starts (and here reaches the bench).
    session.ends_at = time.monotonic() + 60.0
    with pytest.raises(AssertionError, match="the try started"):
        session._try(["t1"])


def test_a_command_gives_up_waiting_when_the_run_does_not_answer(tmp_path):
    """The stub's wait has an end: with nobody answering it exits, saying so."""
    from refactory_dsh.optim import agentic_workspace as ws

    session = _bare_session(tmp_path, wait_s=1)
    (session.path / ws.BOX).mkdir()
    session.files.write(f"bin/{RESET}", ws._STUB.format(
        name=RESET, box=ws.BOX, failed=FAILED, wait=1, ticks=5), mode=0o755)
    started = time.monotonic()
    done = subprocess.run([f"bin/{RESET}"], cwd=session.path, text=True, capture_output=True,
                          timeout=30)
    assert done.returncode == FAILED and time.monotonic() - started < 10
    assert done.stderr == f"{RESET}: the run did not answer within 1 seconds\n"


def test_the_sessions_tokens_count_toward_the_runs_budget_and_end_it(tmp_path, monkeypatch):
    """A scripted usage report: the session's worker receipt says it used more tokens
    than the run's ``max_tokens``. The session is stopped while it is still working, its
    commands are answered that the budget is spent, and the run ends on the token budget."""
    monkeypatch.setattr(agentic, "ACCOUNT_S", 0.1)
    monkeypatch.setattr(agentic, "GRACE_S", 20.0)
    seen: dict[str, Any] = {}

    def spends(shell: Shell) -> str:
        receipts = shell.workdir / ".refactory" / "workers"
        receipts.mkdir(parents=True, exist_ok=True)
        (receipts / "session.json").write_text(json.dumps({
            "worker_id": "agentic-session-1", "node_id": "proposer",
            "usage": {"status": "measured", "tokens": 5000}}))
        until = time.monotonic() + 15
        while time.monotonic() < until:
            seen["last"] = shell.run(RESET)
            if seen["last"].returncode != OK:
                break
            time.sleep(0.2)
        seen["took"] = 15 - (until - time.monotonic())
        shell.submit()
        return ""

    loop, model = _loop(tmp_path, spends, max_tokens=1000)
    _session_ok(model)
    assert seen["took"] < 10
    assert seen["last"].returncode == BUDGET and "the run's budget is spent" in seen["last"].stderr
    (session,) = _journal(loop, "agentic_session")
    assert session["ended"] == "budget" and session["budget_hit"] == ["run budget"]
    assert session["outcome"] == "none" and "token budget exhausted" in session["reason"]
    assert "token budget exhausted" in loop.bound and len(loop.population) == 1
    assert loop.budget.snapshot()["known_tokens"] >= 5000
    assert (session["tokens"], session["token_status"]) == (5000, "measured")
    assert session["tokens_counted"] == "during the session"


#: A real worker receipt of a session on the ``claude_code`` backend (a lab run), with its
#: keys and its usage as written, and its paths and ids replaced. The backend reports an
#: estimate, once, when the session ends; there is no top-level ``tokens``.
REAL_RECEIPT = {
    "schema_version": 1,
    "worker_id": "worker-8a1e4122171240a690841fca86ccd57d",
    "run_id": "/runs/example/proposer/sessions/1",
    "node_id": "optimizer",
    "role": "optimizer",
    "cwd": "/runs/example/proposer/sessions/1",
    "started": "2026-12-24T10:05:40.030646+00:00",
    "state": "completed",
    "requested_route": {"worker_backend": "claude_code", "provider": "", "model": "model-x",
                        "effort": "medium", "permission_mode": "skip",
                        "claude_executable": "/opt/cc/node_modules/.bin/claude"},
    "actual_route": {"worker_backend": "claude_code", "provider": None, "model": "model-x",
                     "effort": "medium", "setting_sources": [],
                     "claude_executable": "/opt/cc/node_modules/.bin/claude",
                     "source": "native-sdk-init"},
    "capabilities": {"model_selection": True, "provider_selection": False,
                     "reasoning_effort": True, "usage": False, "cancel": True, "resume": False,
                     "inflight_steering": False, "images": False, "user_questions": False,
                     "system_prompt": True, "steering": "next-node-boundary",
                     "permissions": ["skip", "default", "dontAsk", "acceptEdits", "auto", "plan",
                                     "bypassPermissions"], "progress": "lifecycle"},
    "usage": {"status": "estimated", "tokens": 1377276, "scope": "sdk-query-pipeline",
              "includes_nested_workers": True,
              "excludes": "permission classifier, token-count probes and other helpers "
                          "outside the SDK query pipeline"},
    "runtime": {"backend": "claude_code", "requested_backend": "claude_code",
                "adapter": "@deepseek-ai/dsh-subagent", "adapter_version": "0.2.2-rc.5",
                "version": "0.3.281", "installed_product_version": "0.3.281",
                "version_kind": "agent-sdk", "source": "started-pinned-provider"},
    "backend_session_id": "47993400-23e5-4511-b648-ba4f32df4b43",
    "product_session_id": "687ce397-a632-4b76-8a12-0ab721a8ac7d",
    "resumable": False,
    "enforced_tool_policy": "sealed",
    "tools_offered": ["Bash", "Read"],
    "tool_observation_available": True,
    "tool_policy_source": "refactory-seal-hook",
    "sealed_tools": ["Read", "Bash"],
    "working_directory": "/runs/example/proposer/sessions/1/.refactory/workspaces/proposer/scratch-1",
    "auto_compact": {"enabled": True, "source": "claude-agent-sdk-flag-settings",
                     "env_dropped": []},
    "observed_models": ["model-x"],
    "session_usage": {"status": "estimated", "tokens": 1377276, "scope": "sdk-query-pipeline",
                      "includes_nested_workers": True,
                      "excludes": "permission classifier, token-count probes and other helpers "
                                  "outside the SDK query pipeline"},
    "stop_reason": "completed",
    "finished": "2026-12-24T10:15:11.669188+00:00",
}


def _reports_at_its_end(shell: Shell) -> str:
    """A session whose worker writes its receipt as it ends, as the native backend does."""
    assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
    shell.submit()
    receipts = shell.workdir / ".refactory" / "workers"
    receipts.mkdir(parents=True, exist_ok=True)
    (receipts / f"{REAL_RECEIPT['worker_id']}.json").write_text(json.dumps(REAL_RECEIPT))
    return ""


def test_a_real_receipts_estimated_tokens_are_counted_when_the_session_ends(tmp_path):
    """The real receipt shape: ``usage.tokens`` with status ``estimated``, written once at
    the session's end. They are counted toward the run's budget at the check after the
    session ends, and the session's record says how many and that they came only then."""
    loop, model = _loop(tmp_path, _reports_at_its_end, max_tokens=10_000_000)
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal"
    assert (session["tokens"], session["token_status"]) == (1377276, "estimated")
    assert session["tokens_counted"] == "at its end only"
    assert loop.budget.snapshot()["known_tokens"] >= 1377276
    assert len(loop.population) == 2


def test_a_real_receipt_that_passes_the_budget_ends_the_run_at_the_sessions_end(tmp_path):
    loop, model = _loop(tmp_path, _reports_at_its_end, max_tokens=1_000_000)
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    assert session["ended"] == "budget" and session["outcome"] == "none"
    assert session["budget_hit"] == ["run budget"] and session["tokens"] == 1377276
    assert "token budget exhausted" in session["reason"] and "token budget exhausted" in loop.bound
    assert len(loop.population) == 1


def test_a_session_whose_worker_reports_no_tokens_says_so(tmp_path):
    loop, model = _loop(tmp_path, _fix_try_submit)
    (session,) = _journal(loop, "agentic_session")
    assert (session["tokens"], session["token_status"]) == (None, "unavailable")
    assert session["tokens_counted"] == "never: its worker reported none"


def test_drafts_are_refused_with_the_agentic_optimizer(tmp_path):
    with pytest.raises(LoopError, match="proposal_drafts above 1 .* agentic optimizer makes "
                                        "each proposal in one agent session"):
        _loop(tmp_path, lambda shell: "", run=False, proposal_drafts=2)
    with pytest.raises(profiles.ProfileError, match="set proposal_drafts to 1"):
        profiles.normalize({"optimizer": "agentic", "proposal_drafts": 2})
    assert profiles.normalize({"optimizer": "agentic", "proposal_drafts": 1})["optimizer"] == "agentic"
    assert profiles.normalize({"proposal_drafts": 2})["proposal_drafts"] == 2


# ── a new step nothing reads: refused as autoresearch's is ─────────────────

UNREAD_EDIT = {"op": "insert_after", **UNREAD_STEP}
UNREAD_REASON = "E-unread: nothing reads the output of new step 'extra_check'"


def _autoresearch_refusal(root: Path) -> list[str]:
    """What a run with ``optimizer: autoresearch`` says to the same edit, proposed by its
    one-call proposer: the reasons of the run's first rejection."""
    model = ComboModel(lambda _model, _request: [{"edit": UNREAD_EDIT, "rationale": "scripted"}])
    config = LoopConfig(epochs=1, batch_size=1, optimizer="autoresearch", seed=3,
                        runs_root=root / "run", holdout=0.0, max_evaluations=20,
                        integrity_judge="off", attempts=1)
    with _patch_mode(Combo):
        loop = strategies.create("default", MODE, config, project=Path("."), model=model)
        loop.run()
    assert len(loop.population) == 1 and loop.rejections
    return list(loop.rejections[0].reasons)


def test_an_unread_step_is_refused_in_the_session_as_autoresearch_is_refused(tmp_path):
    """A step nothing reads is refused wherever the session offers it, with the reasons a
    run with ``autoresearch`` gives the same edit: by graph-op (nothing applied), by the
    submission check, and when the session ends with it submitted (no candidate)."""
    expected = _autoresearch_refusal(tmp_path / "autoresearch")
    assert any(reason.startswith(UNREAD_REASON) for reason in expected), expected

    def submits_it(shell: Shell) -> str:
        applied = shell.run(GRAPH_OP, MODE, "insert_after", "--args", json.dumps(UNREAD_STEP))
        assert applied.returncode == REFUSED and UNREAD_REASON in applied.stderr
        assert shell.json(EDITS) == []
        assert "extra_check" not in shell.json("pipeline/state.json")["graph"]["nodes"]
        (shell.cwd / SUBMISSION).write_text(json.dumps(
            {"edits": [UNREAD_EDIT], "rationale": "scripted"}))
        checked = shell.run(SUBMIT)
        assert checked.returncode == REFUSED
        for reason in expected:
            assert reason in checked.stderr
        return ""

    loop, model = _loop(tmp_path / "agentic", submits_it)
    _session_ok(model)
    assert len(loop.population) == 1
    # Handed to the loop as submitted and refused there with the same reasons; they are
    # not ones a repair may fix, so the session is not reopened.
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and session["refused"] == expected
    assert len(model.sessions) == 1
    assert [r.reasons for r in loop.rejections] == [expected]
    assert [r.edit for r in loop.rejections] == [UNREAD_EDIT]


def test_an_unread_step_a_session_returns_is_refused_by_the_loop_itself(tmp_path, monkeypatch):
    """The session's own check is a courtesy, not the gate: with it switched off, the
    proposal the session returns meets the loop's checks (`Loop.install`,
    `Optimizer.attempt`) as any proposer's does, and is refused there with the reasons a
    run with ``autoresearch`` gives it."""
    expected = _autoresearch_refusal(tmp_path / "autoresearch")
    monkeypatch.setattr(Session, "refusal", lambda self, proposal: [])

    def submits_it(shell: Shell) -> str:
        (shell.cwd / SUBMISSION).write_text(json.dumps(
            {"edits": [UNREAD_EDIT], "rationale": "scripted"}))
        return ""

    loop, model = _loop(tmp_path / "agentic", submits_it, attempts=3)
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and "refused" not in session
    assert len(model.sessions) == 1 and len(loop.population) == 1
    assert [r.reasons for r in loop.rejections] == [expected]
    assert any(reason.startswith(UNREAD_REASON) for reason in loop.rejections[0].reasons)


# ── the edit language: the one-call request's own text, in the workspace ───

def test_the_workspace_holds_the_edit_language_the_one_call_request_holds(tmp_path, monkeypatch):
    """``reference.md`` is the one-call request's own lines for the same context: what
    the score measures, what the author says and the whole reference, the format of a
    code step and of a code gate among them. Made by the same calls, so what a session
    is told of the edit language cannot drift from what the one-call proposer is told."""
    from refactory_dsh import snippet
    from refactory_dsh.optim.agentic_workspace import REFERENCE
    from refactory_dsh.optim.request.context import _summary_section
    from refactory_dsh.optim.request.objective import generalisation_lines, objective_lines

    seen: dict[str, Any] = {}
    propose = AgenticOptimizer.propose

    def kept(self, ctx, n, parents):  # type: ignore[no-untyped-def]
        seen["ctx"] = ctx
        return propose(self, ctx, n, parents)

    monkeypatch.setattr(AgenticOptimizer, "propose", kept)

    def reads(shell: Shell) -> str:
        seen["reference"] = (shell.cwd / REFERENCE).read_text()
        seen["readme"] = (shell.cwd / "README.md").read_text()
        return "read"

    _loop_, model = _loop(tmp_path, reads)
    _session_ok(model)
    ctx, held = seen["ctx"], seen["reference"]
    request = ctx.render()
    assert ctx.code_nodes, "the run offers code steps, so the request describes them"
    parts = [ctx.reference_lines(), ctx.about_lines(),
             objective_lines(ctx.objective, gated=ctx.selection, limits=ctx.objective_limits),
             generalisation_lines(gated=ctx.selection)]
    assert "Never quote or closely paraphrase item inputs or expected answers in an edit" in held
    # The run's computed summary (noise, item stability), when the run has one.
    summary = "\n".join(_summary_section(ctx.summary))
    assert summary in request and summary in held
    from refactory_dsh.optim import request_summary

    monkeypatch.setattr(request_summary, "section_lines",
                        lambda summary: ["## Computed summary", "spread of a rescore: 0.1"])
    assert "## Computed summary\nspread of a rescore: 0.1" in dataclasses.replace(
        ctx, summary={"noise": {}}).workspace_reference()
    monkeypatch.undo()
    # Nothing in it points at a place a session does not have.
    assert "view above" not in held and "later answer" not in held
    for lines in parts:
        text = "\n".join(lines)
        assert text.strip() and text in request and text in held
    # The format of a code step and a code gate, as the request words it.
    for said in (f'`"call": "{snippet.RUN}"` with `code`, Python that defines `main(inp)`',
                 '`main` returns `{"facts": {...}, "files": {...}}`',
                 f'With `"evaluator": "{snippet.GATE}"` and `code`, `main(inp)` returns',
                 "### The rules the validator checks"):
        assert said in request and said in held, said
    assert held == ctx.workspace_reference()
    assert f"`{REFERENCE}`" in seen["readme"] and f"`{REFERENCE}`" in model.sessions[0]["prompt"]


# ── working time, the waits that are not counted, and the wall over both ───

class SlowModel(AgentModel):
    """`AgentModel` whose ``solve`` step takes a while, so an item has a duration."""

    STEP_S = 0.3

    def for_node(self, node_id: str, role: str | None = None) -> "SlowModel":
        view = object.__new__(SlowModel)
        view.__dict__ = self.__dict__.copy()
        view.node = node_id
        view._root = getattr(self, "_root", self)
        return view

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        if prompt.startswith("Item "):
            time.sleep(self.STEP_S)
        return super().complete(prompt, system=system, **kwargs)


class _Clock:
    """The session's clock, driven by the test: real time plus what the test moved it on
    by (`on`). Everything else is the real ``time`` module's."""

    def __init__(self) -> None:
        self.moved = 0.0

    def monotonic(self) -> float:
        return time.monotonic() + self.moved

    def on(self, seconds: float) -> None:
        self.moved += seconds

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def test_the_time_a_try_takes_is_not_the_sessions_working_time(tmp_path, monkeypatch):
    """Four tries take longer than the session's whole working time; the session still
    works on after them, submits, and ends by itself: only its own time is counted.

    The session's clock is the test's (`_Clock`): a try moves it on by 160 seconds and
    takes no real time, and the working time is 600 seconds, so how fast the machine is
    decides nothing here. What is asserted is what the session recorded."""
    clock = _Clock()
    monkeypatch.setattr(agentic, "time", clock)
    monkeypatch.setattr(agentic_workspace, "time", clock)
    think, a_try, item = 600.0, 160.0, 10.0
    real, build = Workbench.try_items, agentic_workspace.Session.build

    def slow(self, candidate, parent, items, until=None):  # type: ignore[no-untyped-def]
        clock.on(a_try)
        return real(self, candidate, parent, items, until=until)

    def built(self) -> None:  # type: ignore[no-untyped-def]
        # The parent's items took 10 seconds each on this clock: the tries' share of the wall.
        build(self)
        self.durations = {name: item for name in self.durations}

    monkeypatch.setattr(Workbench, "try_items", slow)
    monkeypatch.setattr(agentic_workspace.Session, "build", built)

    def tries_then_submits(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        for _ in range(4):
            tried = shell.run(TRY, "t2")
            assert tried.returncode == OK, tried.stderr
        shell.submit()
        checked = shell.run(SUBMIT)
        assert checked.returncode == OK, checked.stderr
        return "submitted"

    loop, model = _loop(tmp_path, tries_then_submits, options={"session_s": think})
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    # The tries' time is in what the session waited, and that alone outlasts its working time.
    assert session["waited_s"] >= 4 * a_try > session["budgets"]["session_s"] == think
    assert session["ended"] == "done" and session["budget_hit"] == [] and session["tries"] == 4
    assert session["outcome"] == "proposal" and session["submission_checks"] == 1
    # What is left of its seconds is its working time: none of a try's time is in it.
    assert 0 <= session["seconds"] - session["waited_s"] < a_try
    # The wall over the whole session: its working time and its tries at the parent's pace.
    # The toy pipeline works on one item at a time, so a try of four takes four rounds.
    assert loop.optimizer.workbench.items_at_once(loop.population[0]) == 1
    wall = think + agentic.MAX_TRIES * agentic.TRY_ITEMS * 2 * item
    assert session["budgets"]["wall_s"] == pytest.approx(wall) and wall < 3 * think
    assert session["seconds"] < wall
    assert "minutes of working time; the time a try or a step run takes" in model.sessions[0]["prompt"]


def test_the_wall_over_the_whole_session_ends_one_that_waits_too_long(tmp_path, monkeypatch):
    """A wait that outlasts what the session's tries may take ends it at the wall,
    though working time is left: the try is stopped there and answers that time ran
    out, the submission as it stood is taken, and the record names the wall, not the
    working time."""
    monkeypatch.setattr(agentic, "GRACE_S", 20.0)
    real = Workbench.try_items

    def stuck(self, candidate, parent, items, until=None):  # type: ignore[no-untyped-def]
        time.sleep(10.0)
        return real(self, candidate, parent, items, until=until)

    monkeypatch.setattr(Workbench, "try_items", stuck)
    late: dict[str, Any] = {}

    def waits(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        shell.submit()
        late["try"] = shell.run(TRY, "t2")
        late["command"] = shell.run(RESET)
        return "lingered"

    loop, model = _loop(tmp_path, waits, options={"session_s": 3.0, "max_tries": 1, "try_items": 1})
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    assert session["budgets"]["wall_s"] <= 9.0 < 10.0 <= session["waited_s"]
    assert session["ended"] == "wall" and session["budget_hit"] == ["wall"]
    assert session["outcome"] == "proposal"
    assert late["try"].returncode == BUDGET
    assert "time ran out during the try: 0 of 1 item(s) finished" in late["try"].stderr
    assert late["command"].returncode == BUDGET and "seconds are over" in late["command"].stderr


def test_a_try_in_flight_when_the_session_ends_is_stopped_with_what_finished(tmp_path, monkeypatch):
    """The session's end sets the run's stop: the item in flight finishes, no further
    item starts, and the try answers that time ran out, with the item that finished."""
    pace = {"s": 0.0}

    class Paced(SlowModel):
        def for_node(self, node_id: str, role: str | None = None) -> "Paced":
            view = object.__new__(Paced)
            view.__dict__ = self.__dict__.copy()
            view.node = node_id
            view._root = getattr(self, "_root", self)
            return view

        def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
            if prompt.startswith("Item "):
                time.sleep(pace["s"])
            return AgentModel.complete(self, prompt, system=system, **kwargs)

    real = Workbench.try_items
    monkeypatch.setattr(Workbench, "try_items", lambda self, candidate, parent, items, until=None:
                        real(self, candidate, parent, items, until=time.monotonic() + 1.5))
    seen: dict[str, Any] = {}

    def tries(shell: Shell) -> str:
        pace["s"] = 3.0
        seen["try"] = shell.run(TRY, "t1", "t2")
        pace["s"] = 0.0
        seen["summary"] = shell.json("tries/1/summary.json")
        return "tried"

    loop, model = _loop(tmp_path, tries, model_class=Paced)
    _session_ok(model)
    assert seen["try"].returncode == BUDGET, seen["try"].stderr
    assert "time ran out during the try: 1 of 2 item(s) finished" in seen["try"].stderr
    assert seen["summary"]["timed_out"] is True
    scored = [row["score"] is not None for row in seen["summary"]["items"]]
    assert sorted(scored) == [False, True]  # the one in flight finished, the other never ran
    (session,) = _journal(loop, "agentic_session")
    assert session["budget_hit"] == ["wall"] and session["tries"] == 1


def test_the_wall_is_made_from_the_budgets_and_the_parents_item_times(tmp_path):
    timed = _bare_session(tmp_path, think_s=100.0, max_tries=2, try_items=3,
                          durations={"a": 10.0, "b": 20.0})
    # A try's items run at the same time: each try may take twice the slowest item.
    assert timed.overall_s() == 100.0 + 2 * 2 * 20.0
    timed.at_once = 8
    assert timed.overall_s() == 100.0 + 2 * 2 * 20.0
    # A pipeline that works on two items at once runs a try of three in two rounds.
    timed.at_once = 2
    assert timed.overall_s() == 100.0 + 2 * 2 * 2 * 20.0
    # The defaults, for a parent whose slowest item took 300 s and 450 s.
    usual = _bare_session(tmp_path / "usual", think_s=agentic.SESSION_S, at_once=8,
                          durations={"a": 100.0})
    assert usual.overall_s() == 1800.0 + 8 * 2 * 100.0
    # Never more than three working times, however slow the parent's items are.
    for slowest in (300.0, 450.0, 86400.0):
        usual.durations = {"a": slowest}
        assert usual.overall_s() == 3 * 1800.0
    # The last turn runs no try: its wall is its own working time.
    usual.last_turn = True
    assert usual.overall_s() == 1800.0
    timed.durations = {}
    assert timed.overall_s() == 200.0  # no item time: the tries get the working time again


class _TrainBench:
    """A bench that names train items and whose step run must not be reached."""

    def train_ids(self) -> list[str]:
        return [f"t{n}" for n in range(1, 13)]

    def step_run_dir(self) -> Path:
        raise AssertionError("the step run started")


def test_a_step_run_takes_at_most_eight_items_and_does_not_start_after_the_wall(tmp_path):
    session = _bare_session(tmp_path, ends_at=time.monotonic() + 60.0)
    session.bench = _TrainBench()
    kept = tmp_path / "t1_0" / ".refactory" / "step_snapshots"
    kept.mkdir(parents=True)
    session.folders = {"t1": kept.parents[1]}  # the parent's run kept step records
    code, out, err = session._run_step(["check", *[f"t{n}" for n in range(1, 10)]])
    assert code == USAGE and "at most 8 items per call, got 9; nothing ran" in err
    # Eight are taken: it goes on to run (and here reaches the bench).
    with pytest.raises(AssertionError, match="the step run started"):
        session._run_step(["check", *[f"t{n}" for n in range(1, 9)]])
    # Once the session's time is over it does not start, as a try does not.
    session.ends_at = time.monotonic() - 1.0
    code, out, err = session._run_step(["check", "t1"])
    assert code == BUDGET and "not started: this session's time is over" in err
    assert session.budget_hits == ["wall"] and session.step_runs == []


@pytest.mark.parametrize("answer", ["withdraws", "same again"])
def test_a_refused_change_is_never_handed_back_unchanged(tmp_path, monkeypatch, answer):
    """A reopened session that leaves the refused edits as they are has withdrawn: it
    gets no last turn. One that submits them again unchanged has fixed nothing: its
    answer is no repair, and the loop is not handed the refused change a second time."""
    calls: list[str] = []
    refused = [{"op": "set_knob", **FIX}]

    def reopened(shell: Shell) -> str:
        assert shell.json(EDITS) == refused  # the refused edits are applied, and stay
        calls.append(answer)
        if answer == "same again":
            shell.submit()
        return "It cannot be fixed."

    scripts = [_submits(FIX), reopened]

    def turn(shell: Shell) -> str:
        if scripts:
            return scripts.pop(0)(shell)
        calls.append("one more turn")
        return "nothing to add"

    _sealable()
    loop, model = _loop(tmp_path, turn, run=False, attempts=1,
                        options={"session_s": 600, "max_tries": 6})
    _smoke_refuses(monkeypatch, loop, "E-smoke: scripted refusal")
    with _patch_mode(Combo):
        loop.run()
    _session_ok(model)
    assert calls == [answer], calls  # no last turn, and no session after it
    first, again = _journal(loop, "agentic_session")
    assert "reopened" in again and "last_turn" not in again
    assert len(loop.population) == 1  # the refused change never became a candidate
    (rejection,) = loop.rejections  # refused once, not once more for the same answer
    assert rejection.reasons == ["E-smoke: scripted refusal"] and not rejection.repaired


def _ask(session: Session, name: str, command: str) -> str:
    """Leave a request as a command's stub does, have it answered; the answer's stdout."""
    from refactory_dsh.optim import agentic_workspace as ws

    box = session.path / ws.BOX / f"request-{name}"
    box.mkdir(parents=True)
    (box / "command").write_text(command)
    assert session.serve() == 1
    return (session.path / ws.BOX / f"answer-{name}" / "stdout").read_text()


def test_the_session_is_told_once_when_little_working_time_is_left(tmp_path):
    session = _bare_session(tmp_path, think_s=100.0)
    (session.path / "pipeline").mkdir()
    session.begin(100.0)
    assert "note:" not in _ask(session, "a", RESET)  # most of its time is left
    session.started -= 95.0
    session.waited = 10.0  # ten of those seconds were a try's: 15 are left, not 5
    told = _ask(session, "b", RESET)
    assert "note: about 15 seconds of this session's working time are left" in told
    assert f"write {SUBMISSION} and run bin/{SUBMIT}" in told
    assert "note:" not in _ask(session, "c", RESET)  # once


# ── edits applied and nothing submitted: one last turn ─────────────────────

def _turns(*scripts: Script) -> Script:
    """A scripted agent whose first completion runs the first script, its next the next."""
    left = list(scripts)
    return lambda shell: left.pop(0)(shell)


def _edits_and_stops(shell: Shell) -> str:
    assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
    return "ran out of things to say"


def test_a_session_that_left_edits_and_no_submission_gets_one_turn_to_submit(tmp_path):
    """Edits applied and no submission: the same workspace gets one short turn, with no
    try, in which the agent itself submits; the change becomes the candidate."""
    seen: dict[str, Any] = {}

    def submits(shell: Shell) -> str:
        assert shell.json(EDITS) == [{"op": "set_knob", **FIX}]  # its edits are still applied
        seen["try"] = shell.run(TRY, "t2")
        shell.submit(prediction="t2 passes")
        assert shell.run(SUBMIT).returncode == OK
        return "submitted"

    loop, model = _loop(tmp_path, _turns(_edits_and_stops, submits))
    _session_ok(model)
    assert len(model.sessions) == 2
    asked = model.sessions[1]["prompt"]
    assert asked.startswith("# Improve a pipeline: the last turn")
    assert f"It left\n1 edit(s) applied (`{EDITS}`) and submitted no change: it wrote no {SUBMISSION}" in asked
    assert "Nothing is submitted for you" in asked
    assert seen["try"].returncode == BUDGET and "no try runs in the session's last turn" in seen["try"].stderr
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and session["tries"] == 0
    assert session["last_turn"] == {"why": f"it wrote no {SUBMISSION}", "ended": "done"}
    assert len(loop.population) == 2 and _journal(loop, "try") == []


def test_a_last_turn_that_withdraws_proposes_nothing_and_nothing_is_submitted_for_it(tmp_path):
    loop, model = _loop(tmp_path, _turns(_edits_and_stops, lambda shell: "I withdraw"))
    _session_ok(model)
    assert len(model.sessions) == 2
    session = _no_proposal(loop)
    assert session["edits_applied"] == [{"op": "set_knob", **FIX}]
    assert session["reason"] == (f"the session ended and it wrote no {SUBMISSION}; given a last "
                                 "turn to submit or withdraw, it submitted nothing")
    assert not (loop.root / session["session"] / SUBMISSION).exists()


def test_a_session_with_no_edit_applied_gets_no_last_turn(tmp_path):
    loop, model = _loop(tmp_path, lambda shell: "nothing to change")
    _session_ok(model)
    assert len(model.sessions) == 1
    assert "last_turn" not in _no_proposal(loop)


# ── a fault of the provider or the wire is never "submitted nothing" ───────

_FAULTS = {
    "429": "API Error: 429 {\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\"}}",
    "500": "API Error: 500 Internal server error",
    "503": "API Error: 503 Service Unavailable",
    "refused": "API Error: Connection error. connect ECONNREFUSED 127.0.0.1:8082",
    "timeout": "API Error: Request timed out.",
}


def _fails(text: str, raised: bool) -> Script:
    def turn(shell: Shell) -> str:
        if raised:
            raise RuntimeError(text)
        return text  # the worker handed the error back as the turn's reply
    return turn


@pytest.mark.parametrize("raised", [True, False], ids=["raised", "as the reply"])
@pytest.mark.parametrize("fault", sorted(_FAULTS))
@pytest.mark.parametrize("turn", ["first", "last"])
def test_a_turn_the_provider_ended_is_a_fault_not_a_session_that_submitted_nothing(
        tmp_path, turn, fault, raised):
    """An API error (429, 5xx, a refused connection, a timeout) in the session's first
    turn or in its last one, raised by the worker or returned as the reply text: the
    round is recorded as a failed session, never as one that submitted nothing."""
    failing = _fails(_FAULTS[fault], raised)
    loop, model = _loop(tmp_path, failing if turn == "first" else _turns(_edits_and_stops, failing))
    assert len(model.sessions) == (1 if turn == "first" else 2)
    session = _no_proposal(loop, "SessionFailed")
    assert session["ended"] == "failed" and _FAULTS[fault] in session["reason"]
    assert session["failed_as"] == f"SessionFailed: {session['reason']}"


@pytest.mark.parametrize("said", [
    "I looked at the 429 errors in the trajectories and found nothing to change.",
    "nothing to change",
    "The API error handling of the pipeline is fine; no change is worth making.",
])
def test_a_session_that_only_speaks_of_errors_still_submitted_nothing(tmp_path, said):
    loop, model = _loop(tmp_path, lambda shell: said)
    _session_ok(model)
    assert _no_proposal(loop)["ended"] == "done"


# ── the structure step: an empty slot does not end the phase ───────────────

def _adds_a_step(shell: Shell) -> str:
    assert shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP)).returncode == OK
    shell.submit(addresses="scripted", flow_change="a check after solve",
                 prediction="no item breaks")
    return "one addition"


def test_an_empty_slot_does_not_end_the_structure_steps_phase(tmp_path):
    """The first slot's session proposes nothing; the phase asks the next slot, whose
    session adds a step, and keeps it. Two slots were wanted, so two are asked."""
    loop, model = _loop(tmp_path, _turns(lambda shell: "nothing to add", _adds_a_step),
                        strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 2, "removals": 0})
    _session_ok(model)
    assert len(model.sessions) == 2
    state = loop.strategy_state_dict()
    assert (state["additions_wanted"], state["additions_kept"]) == (2, 1), state
    assert [s["outcome"] for s in _journal(loop, "agentic_session")] == ["none", "proposal"]


def test_a_proposer_that_never_proposes_is_asked_once_per_wanted_slot(tmp_path):
    class AskedTooOften(BaseException):
        """Ends the run at once: a loop that asks without end must fail, not hang."""

    asked: list[int] = []

    def declines(shell: Shell) -> str:
        asked.append(1)
        if len(asked) > 4:
            raise AskedTooOften(f"session {len(asked)} for 2 wanted slots")
        return "nothing to add"

    loop, model = _loop(tmp_path, declines, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 2, "removals": 0})
    _session_ok(model)
    assert len(model.sessions) == 2  # as many as wanted, and no more
    assert loop.strategy_state_dict()["additions_kept"] == 0


# ── commands while a try is running ────────────────────────────────────────


def _background(shell: Shell, command: str, *args: str) -> subprocess.Popen:
    """One of the workspace's commands, sealed, left running: a shell that moved on."""
    runner = [*shell.seal["runner"], "--ro-bind", "/", "/", "--bind", str(shell.cwd),
              str(shell.cwd), "--"]
    return subprocess.Popen([*runner, f"bin/{command}", *args], cwd=shell.cwd, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _held_try(monkeypatch) -> tuple[threading.Event, threading.Event]:
    """The loop's try, held until ``release`` is set; ``started`` says it began."""
    started, release = threading.Event(), threading.Event()
    real = Workbench.try_items

    def held(self, *args: Any, **kwargs: Any) -> Any:
        started.set()
        assert release.wait(60), "the try was never released"
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Workbench, "try_items", held)
    return started, release


def test_commands_answer_at_once_while_a_try_runs_and_do_not_change_it(tmp_path, monkeypatch):
    """A try is still running (its shell moved on). Another try and a step run are not
    started and say at once that one runs, since when and where its result will be;
    submit checks the submission; reset and graph-op change the pipeline for what comes
    next. The running try keeps the edits it started with, and is the only try spent."""
    started, release = _held_try(monkeypatch)
    seen: dict[str, Any] = {}

    def agent(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        running = _background(shell, TRY, "t2")
        assert started.wait(30)
        began = time.monotonic()
        seen["try"] = shell.run(TRY, "t1")
        seen["step"] = shell.run(agentic_workspace.RUN_STEP, "solve")
        shell.submit()
        seen["submit"] = shell.run(SUBMIT)
        seen["reset"] = shell.run(RESET)
        seen["edits_after_reset"] = shell.json(EDITS)
        seen["knob"] = shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX3))
        seen["took"] = time.monotonic() - began
        assert not (shell.cwd / "tries/1/summary.json").exists(), "the try is still running"
        release.set()
        seen["out"], seen["err"] = running.communicate(timeout=60)
        seen["code"] = running.returncode
        seen["summary"] = shell.json("tries/1/summary.json")
        return ""

    loop, model = _loop(tmp_path, agent)
    _session_ok(model)
    assert seen["took"] < 20, "none of them waited for the try"
    where = "; its result is in tries/1/summary.json when it is done"
    for name, command in (("try", TRY), ("step", agentic_workspace.RUN_STEP)):
        done = seen[name]
        assert done.returncode == agentic_workspace.BUSY and done.stdout == ""
        assert re.fullmatch(
            re.escape(f"{command}: not started: a try started ") + r"\d+ seconds ago is still "
            r"running \(try 1\)" + re.escape(where) + r"\. Wait for that file, then run this "
            r"again; nothing else is held up\n", done.stderr), done.stderr
    assert seen["submit"].returncode == OK and "passes the run's checks" in seen["submit"].stdout
    note = re.compile(r"note: a try started \d+ seconds ago is still running \(try 1\)"
                      + re.escape(where) + "; it runs on the pipeline as it was when it started")
    assert note.search(seen["submit"].stdout) and "The submission was checked as it stands." in (
        seen["submit"].stdout)
    for name in ("reset", "knob"):
        assert seen[name].returncode == OK and note.search(seen[name].stdout)
        assert "changed for what comes next, not for that run" in seen[name].stdout
    assert seen["edits_after_reset"] == []
    # The try ran what it started with, and answered its own command when it was done.
    assert seen["code"] == OK and "try 1 ran the pipeline (1 edit(s) applied)" in seen["out"]
    assert seen["summary"]["edits"] == [{"op": "set_knob", **FIX}]
    assert [(row["id"], row["passed"]) for row in seen["summary"]["items"]] == [("t2", True)]
    (session,) = _journal(loop, "agentic_session")
    assert session["tries"] == 1 and len(_journal(loop, "try")) == 1
    assert session["edits_applied"] == [{"op": "set_knob", **FIX3}]


def test_a_turn_does_not_end_while_a_try_runs(tmp_path, monkeypatch):
    """The agent ends its turn with a try still running: the session waits for it, so
    the try is in the session's record and nothing of the session is read before."""
    started, release = _held_try(monkeypatch)

    def agent(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        shell.submit()
        _background(shell, TRY, "t2")
        assert started.wait(30)
        threading.Timer(1.0, release.set).start()
        return "left while the try ran"

    loop, model = _loop(tmp_path, _turns(agent, lambda shell: "kept"))
    _session_ok(model)
    (session,) = _journal(loop, "agentic_session")
    assert session["tries"] == 1 and session["tried"]["items"] == ["t2"]
    assert "tries/1" in session["kept"] and session["waited_s"] >= 1.0


# ── a try whose answer never reached the agent is handed back ──────────────

def _leaves_with_a_try_running(started: threading.Event, release: threading.Event,
                               tried: dict[str, Any] = FIX, held_s: float = 0.5) -> Script:
    """Submits `FIX`, starts a try of ``tried`` and stops while it runs."""
    def agent(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        shell.submit()
        if tried is not FIX:
            assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(tried)).returncode == OK
        _background(shell, TRY, "t2", "t1")
        assert started.wait(30)
        threading.Timer(held_s, release.set).start()
        return "submitted; the try is still running"
    return agent


def _handed_back(loop: Loop) -> dict[str, Any]:
    (session,) = _journal(loop, "agentic_session")
    return session["handed_back"]


def test_a_try_of_the_submission_still_running_is_handed_back_to_the_session(tmp_path, monkeypatch):
    """The agent submits and stops while a try of that change runs. The run waits for
    the try and gives the same session its result, once: where it is, what the try's
    command printed, and the time and tries it has left, counted from what the first
    turn used. It keeps its submission, which becomes the candidate."""
    started, release = _held_try(monkeypatch)
    seen: dict[str, Any] = {}

    def leaves(shell: Shell) -> str:
        time.sleep(3.0)
        return _leaves_with_a_try_running(started, release)(shell)

    def reads(shell: Shell) -> str:
        seen["summary"] = shell.json("tries/1/summary.json")
        seen["submission"] = shell.json(SUBMISSION)
        return "kept"

    loop, model = _loop(tmp_path, _turns(leaves, reads), options={"session_s": 200.0})
    _session_ok(model)
    assert len(model.sessions) == 2
    asked = model.sessions[1]["prompt"]
    assert asked.startswith("# Improve a pipeline: the result of your try")
    assert "ended before the answer of try 1 reached\nyou" in asked
    assert "You are in the same workspace, as you left it" in asked
    assert f"the change you\nsubmitted (`{SUBMISSION}`)" in asked
    assert ("refactory-try: try 1 ran the pipeline (1 edit(s) applied) on 2 training item(s); "
            "results in tries/1/\n  t2: score 1.0, passed") in asked
    assert "tries left: 7" in asked and "7 tries left in this session" in asked
    assert "You have 3 minute(s) of working time" in asked
    assert seen["summary"]["try"] == 1 and seen["submission"]["edits"] == [{"op": "set_knob", **FIX}]
    (session,) = _journal(loop, "agentic_session")
    back = session["handed_back"]
    # The working time left: the session's, less what its first turn used (not the try).
    assert 150.0 < back.pop("left_s") < 197.5
    assert back == {"try": 1, "read": True, "conversation": "new", "ended": "done",
                    "submission": "kept"}
    assert session["outcome"] == "proposal" and session["submitted"] == [{"op": "set_knob", **FIX}]
    assert "last_turn" not in session and len(loop.population) == 2
    folder = loop.root / session["session"]
    assert (folder / "handed_back_prompt.md").read_text() == asked
    assert (folder / "handed_back_reply.md").read_text() == "kept"
    assert (folder / "reply.md").read_text() == "submitted; the try is still running"


def test_a_try_answered_while_the_agent_worked_but_never_returned_to_it_is_handed_back(
        tmp_path, monkeypatch):
    """The try's command gave up waiting (its shell's own limit); the try finished while
    the agent was still at work, and the answer lies where the command would have taken
    it. The agent submitted without it: the result is handed back all the same."""
    started, release = _held_try(monkeypatch)

    def gives_up(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        waiting = _background(shell, TRY, "t2")
        assert started.wait(30)
        waiting.kill()
        waiting.wait()
        release.set()
        box = shell.cwd / agentic_workspace.BOX
        until = time.monotonic() + 30
        while not any(p.name.startswith("answer-") for p in box.iterdir()):
            assert time.monotonic() < until, "the try never answered"
            time.sleep(0.05)
        shell.submit()
        return "submitted without the try's answer"

    loop, model = _loop(tmp_path, _turns(gives_up, lambda shell: "kept"))
    _session_ok(model)
    assert len(model.sessions) == 2 and "  t2: score 1.0, passed" in model.sessions[1]["prompt"]
    assert _handed_back(loop)["read"] is True and _handed_back(loop)["submission"] == "kept"


@pytest.mark.parametrize("does, became, proposes", [
    ("changes", "changed", True), ("removes", "withdrawn", False),
    ("leaves notes", "withdrawn", False), ("breaks", "unreadable", False)])
def test_what_a_session_handed_its_try_back_made_of_its_submission(
        tmp_path, monkeypatch, does, became, proposes):
    """Changed: the new change is the proposal. Withdrawn (the file removed, or left with
    notes and no edit) and unreadable (not what it was asked for) propose nothing, and
    the record tells the two apart."""
    started, release = _held_try(monkeypatch)

    def second(shell: Shell) -> str:
        path = shell.cwd / SUBMISSION
        if does == "changes":
            assert shell.run(RESET).returncode == OK
            assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX3)).returncode == OK
            shell.submit()
            assert shell.run(SUBMIT).returncode == OK
        elif does == "removes":
            path.unlink()
        elif does == "leaves notes":
            path.write_text(json.dumps({"learned": "the try shows no gain"}))
        else:
            path.write_text("{not json")
        return does

    loop, model = _loop(tmp_path, _turns(_leaves_with_a_try_running(started, release), second))
    _session_ok(model)
    assert len(model.sessions) == 2
    back = _handed_back(loop)
    assert (back["read"], back["submission"]) == (True, became)
    (session,) = _journal(loop, "agentic_session")
    assert (session["outcome"] == "proposal") is proposes
    assert "last_turn" not in session  # one further turn, never two
    if proposes:
        assert session["submitted"] == [{"op": "set_knob", **FIX3}] and len(loop.population) == 2
    else:
        assert len(loop.population) == 1


def test_a_try_of_another_change_than_the_submission_is_not_handed_back(tmp_path, monkeypatch):
    """The try that was running ran other edits than the ones submitted: the submission
    is final as it is, and the session gets no further turn."""
    started, release = _held_try(monkeypatch)
    loop, model = _loop(tmp_path, _leaves_with_a_try_running(started, release, tried=FIX3))
    _session_ok(model)
    assert len(model.sessions) == 1
    (session,) = _journal(loop, "agentic_session")
    assert "handed_back" not in session and session["outcome"] == "proposal"
    assert session["tries"] == 1 and session["submitted"] == [{"op": "set_knob", **FIX}]


def test_a_try_whose_answer_reached_the_agent_is_not_handed_back(tmp_path):
    loop, model = _loop(tmp_path, _fix_try_submit)
    _session_ok(model)
    assert len(model.sessions) == 1
    assert "handed_back" not in _journal(loop, "agentic_session")[0]


def test_a_try_without_a_submission_is_not_handed_back_and_the_last_turn_is_given(
        tmp_path, monkeypatch):
    started, release = _held_try(monkeypatch)

    def leaves(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        _background(shell, TRY, "t2")
        assert started.wait(30)
        threading.Timer(0.5, release.set).start()
        return "left with edits, a try running and no submission"

    loop, model = _loop(tmp_path, _turns(leaves, lambda shell: "I withdraw"))
    _session_ok(model)
    assert model.sessions[1]["prompt"].startswith("# Improve a pipeline: the last turn")
    (session,) = _journal(loop, "agentic_session")
    assert "handed_back" not in session and session["last_turn"]["ended"] == "done"


@pytest.mark.parametrize("ran, why", [
    ({"exit_ok": False, "error": "the evaluator stopped"}, "the try failed: the evaluator stopped"),
    ({"exit_ok": False}, "the try failed: its run did not end well"),
    ({"timed_out": True}, "the session's wall ended during the try"),
])
def test_a_try_that_did_not_end_well_is_not_handed_back_and_the_submission_stands(
        tmp_path, monkeypatch, ran, why):
    started, release = _held_try(monkeypatch)
    held = Workbench.try_items
    monkeypatch.setattr(Workbench, "try_items", lambda self, *a, **k: {**held(self, *a, **k), **ran})
    loop, model = _loop(tmp_path, _leaves_with_a_try_running(started, release))
    _session_ok(model)
    assert len(model.sessions) == 1
    assert _handed_back(loop) == {"try": 1, "read": False, "why": why}
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and len(loop.population) == 2


def test_a_try_command_that_was_refused_is_not_a_try_and_changes_nothing_of_the_last_one(tmp_path):
    """Whether the last try that ran reached the agent is that try's own matter: a later
    try command that ran nothing (refused) neither replaces it nor makes it unread."""
    box = agentic_workspace.BOX

    def job(session: Session, request: str, tries: int, answer: tuple) -> None:
        (session.path / box / request).mkdir(parents=True, exist_ok=True)
        session.running = {
            "command": TRY, "request": request, "since": time.monotonic(), "tries": tries,
            "thread": SimpleNamespace(is_alive=lambda: False, join=lambda: None), "answer": answer}

    refused = (agentic_workspace.USAGE, "", "refactory-try: nothing ran\n")
    # Answered while the agent worked, and taken by its command: read.
    session = _bare_session(tmp_path / "a")
    session.tries.append({"try": 1, "edits": []})
    job(session, "request-a1", 0, (OK, "try 1 ran\n", ""))
    assert session._collect() == 1
    shutil.rmtree(session.path / box / "answer-a1")
    assert session.unread_try() is None
    job(session, "request-b2", 1, refused)
    session.settle()
    assert session.unread_try() is None
    # Answered only after the turn had ended: not read, before and after the refusal.
    session = _bare_session(tmp_path / "b")
    session.tries.append({"try": 1, "edits": []})
    job(session, "request-a1", 0, (OK, "try 1 ran\n", ""))
    session.settle()
    shutil.rmtree(session.path / box / "answer-a1")
    assert session.unread_try() == {"try": 1, "output": "try 1 ran\n"}
    job(session, "request-b2", 1, refused)
    session.settle()
    assert session.unread_try() == {"try": 1, "output": "try 1 ran\n"}


def test_a_session_whose_own_turn_failed_is_not_handed_its_try_back(tmp_path, monkeypatch):
    started, release = _held_try(monkeypatch)
    leaves = _leaves_with_a_try_running(started, release)

    def crashes(shell: Shell) -> str:
        leaves(shell)
        raise RuntimeError("the worker crashed")

    loop, model = _loop(tmp_path, _turns(crashes, lambda shell: "kept"))
    assert len(model.sessions) == 1
    (session,) = _journal(loop, "agentic_session")
    assert "handed_back" not in session and session["ended"] == "failed"


class _Resumes:
    """A client on the dsh backend: it can continue an earlier session of its own."""

    _node_id = "proposer"

    def __init__(self, backend: str = "dsh") -> None:
        self.backend, self.resumed = backend, None

    def route(self) -> dict[str, str]:
        return {"worker_backend": self.backend}

    def with_resume(self, receipt: Path) -> "_Resumes":
        self.resumed = receipt
        return self


def _unread(tmp_path: Path) -> tuple[Session, AgenticOptimizer, list[dict[str, Any]], Any]:
    """A session whose try 1 of its submission was answered after its turn had ended, a
    proposer whose further turn is recorded and not run, and the request context."""
    session = _bare_session(tmp_path)
    edits = [{"op": "set_knob", **FIX}]
    session.files.write(SUBMISSION, json.dumps({"edits": edits, "rationale": "scripted"}))
    session.tries.append({"try": 1, "edits": edits, "exit_ok": True, "error": None})
    session.answered = {"try": 1, "request": "request-a1", "output": "refactory-try: try 1 ran\n",
                        "settled": True}
    proposer = AgenticOptimizer(object())
    turns: list[dict[str, Any]] = []

    def turn(session, place, client, prompt, folder, think_s, tokens, *, until=None):
        turns.append({"think_s": think_s, "until": until, "prompt": prompt, "client": client})
        return {"ended": "done", "over": "", "reply": "kept", "error": None, "spent": None,
                "alive": False}

    proposer._turn = turn
    return session, proposer, turns, SimpleNamespace(mode_name=MODE)


@pytest.mark.parametrize("left_s, wall_s, why", [
    (59.0, 500.0, "59 seconds of the session's working time were left, fewer than the 60 a "
                  "turn is started with"),
    (-4.0, 500.0, "0 seconds of the session's working time were left, fewer than the 60 a "
                  "turn is started with"),
    (90.0, 30.0, "30 seconds of the session's wall were left, fewer than the 60 a turn is "
                 "started with"),
])
def test_a_session_with_too_little_time_left_is_not_handed_its_try_back(tmp_path, left_s, wall_s, why):
    """The submission stands, and the record says the result was not read and why."""
    session, proposer, turns, ctx = _unread(tmp_path)
    place = SimpleNamespace(path=session.path)
    said, turn = proposer._hand_back(ctx, session, place, object(), tmp_path, {}, left_s=left_s,
                                     wall_ends=time.monotonic() + wall_s + 0.5)
    assert said == {"try": 1, "read": False, "why": why} and turn is None and turns == []


def test_a_turn_handed_back_runs_in_the_time_left_and_inside_the_wall(tmp_path):
    session, proposer, turns, ctx = _unread(tmp_path)
    place = SimpleNamespace(path=session.path)
    ends = time.monotonic() + 500.0
    said, turn = proposer._hand_back(ctx, session, place, object(), tmp_path, {}, left_s=60.0,
                                     wall_ends=ends)
    assert said == {"try": 1, "read": True, "left_s": 60.0, "conversation": "new",
                    "ended": "done", "submission": "kept"}
    assert [(t["think_s"], t["until"]) for t in turns] == [(60.0, ends)] and turn["reply"] == "kept"
    assert "1 minute(s) of working time" in turns[0]["prompt"]
    # No wall at all (a session without a clock): the working time alone decides.
    session, proposer, turns, ctx = _unread(tmp_path / "b")
    said, _turn = proposer._hand_back(ctx, session, SimpleNamespace(path=session.path), object(),
                                      tmp_path, {}, left_s=600.0, wall_ends=None)
    assert said["read"] is True and "10 minute(s) of working time" in turns[0]["prompt"]


@pytest.mark.parametrize("backend, receipt, conversation", [
    ("dsh", True, "continued"), ("dsh", False, "new"), ("claude_code", True, "new")])
def test_the_turn_continues_the_sessions_conversation_where_the_backend_can(
        tmp_path, backend, receipt, conversation):
    """DSH continues its own earlier session (the receipt that names one); any other
    backend, or no such receipt, starts a new conversation, and the record says which."""
    session, proposer, turns, ctx = _unread(tmp_path)
    workers = tmp_path / ".refactory" / "workers"
    workers.mkdir(parents=True)
    if receipt:
        (workers / "worker-1.json").write_text(json.dumps({
            "node_id": "proposer", "state": "completed", "runtime_session_id": "s-1",
            "finished": "2026-01-01T00:00:00Z"}))
    client = _Resumes(backend)
    said, _turn = proposer._hand_back(ctx, session, SimpleNamespace(path=session.path), client,
                                      tmp_path, {}, left_s=120.0, wall_ends=None)
    assert said["conversation"] == conversation and turns[0]["client"] is client
    assert client.resumed == (workers / "worker-1.json" if conversation == "continued" else None)


def test_a_turn_handed_back_that_fails_did_not_read_and_the_submission_stands(tmp_path, monkeypatch):
    started, release = _held_try(monkeypatch)

    def crashes(shell: Shell) -> str:
        raise RuntimeError("the worker crashed")

    loop, model = _loop(tmp_path, _turns(_leaves_with_a_try_running(started, release), crashes))
    assert len(model.sessions) == 2
    back = _handed_back(loop)
    assert back["read"] is False and "submission" not in back and back["ended"] == "failed"
    assert back["why"] == "the turn failed: RuntimeError: the worker crashed"
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "proposal" and len(loop.population) == 2


def test_one_hand_back_per_session_and_a_later_try_is_recorded_as_not_read(tmp_path, monkeypatch):
    """In the turn it is handed its try back, the session starts another try of the same
    change and stops again. That try is waited for (its time is not the session's
    working time), its result is not handed back, and the record says so."""
    started, release = _held_try(monkeypatch)

    def again(shell: Shell) -> str:
        started.clear(), release.clear()
        _background(shell, TRY, "t2")
        assert started.wait(30)
        threading.Timer(1.5, release.set).start()
        return "left again while a try ran"

    loop, model = _loop(tmp_path, _turns(
        _leaves_with_a_try_running(started, release, held_s=1.0), again))
    _session_ok(model)
    assert len(model.sessions) == 2
    (session,) = _journal(loop, "agentic_session")
    back = session["handed_back"]
    assert back["read"] is True and back["later_try_not_read"] == 2
    assert session["tries"] == 2 and session["waited_s"] >= 2.4
    assert session["outcome"] == "proposal"


@pytest.mark.parametrize("how", ["its worker says so", "its tokens pass the budget"])
def test_the_runs_budget_spent_in_the_turn_handed_back_ends_the_run(tmp_path, monkeypatch, how):
    """As in any turn of the session: the run's own budget, spent in the further turn, is
    the loop's to handle, not a submission to judge."""
    from refactory_dsh.budgets import BudgetExhausted

    started, release = _held_try(monkeypatch)

    def spends(shell: Shell) -> str:
        if how == "its worker says so":
            raise BudgetExhausted("token budget exhausted: said by the worker")
        receipts = shell.workdir / ".refactory" / "workers"
        receipts.mkdir(parents=True, exist_ok=True)
        (receipts / "session.json").write_text(json.dumps({
            "worker_id": "agentic-session-1", "node_id": "proposer",
            "usage": {"status": "measured", "tokens": 5000}}))
        return "kept"

    loop, _model = _loop(tmp_path, _turns(_leaves_with_a_try_running(started, release), spends),
                         max_tokens=1000)
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "none" and len(loop.population) == 1
    assert "token budget exhausted" in session["reason"]
    assert session["handed_back"]["try"] == 1


class _Walled:
    """A client that records the walls a turn gives it."""

    def __init__(self) -> None:
        self.walls: dict[str, int] = {}

    def with_wall(self, seconds: int) -> "_Walled":
        self.walls["session"] = seconds
        return self

    def with_command_wall(self, seconds: int, commands: tuple[str, ...] = ()) -> "_Walled":
        self.walls["command"], self.waiting = seconds, commands
        return self


def test_a_turns_commands_may_wait_as_long_as_the_turn_and_a_turn_handed_back_keeps_the_wall(
        tmp_path, monkeypatch):
    """Each turn's client lets one shell command wait as long as the turn may last (and
    its end's grace), so a command of the session blocks until the run answers it. A turn
    given ``until`` ends its wall, its session and its commands' wait no later."""
    from refactory_dsh import workspace as workspaces

    session = _bare_session(tmp_path)
    proposer = AgenticOptimizer(object())
    proposer.workbench = SimpleNamespace(account=lambda folder, check=True: {
        "tokens": None, "status": "unavailable"})
    monkeypatch.setattr(workspaces, "ask", lambda place, client, prompt, workdir=None: "done")
    tokens = {"used": {"tokens": None, "status": "unavailable"}, "seen": "never"}
    client = _Walled()
    proposer._turn(session, None, client, "p", tmp_path, 100.0, tokens)
    # No item time of the parent's: the wall is the working time twice.
    assert client.walls == {"session": 201, "command": 201 + int(agentic.GRACE_S)}
    # The two commands that answer only when their run ends are named as waiting.
    assert client.waiting == (TRY, agentic_workspace.RUN_STEP)
    until = time.monotonic() + 50.0
    proposer._turn(session, None, client, "p", tmp_path, 100.0, tokens, until=until)
    assert session.ends_at == until
    assert client.walls["session"] in (50, 51)
    assert client.walls["command"] in (50 + int(agentic.GRACE_S), 51 + int(agentic.GRACE_S))


# ── a try's rows show the parent's result beside the change's ──────────────

def test_a_trys_summary_and_output_show_the_parents_result_on_each_item(tmp_path):
    """Per item: the change's score, passed and the Task's own metrics and components,
    and the parent's on the same item; where the parent has no record, that is said."""
    session = _bare_session(tmp_path)
    grade = {"metrics": {"accuracy": 1.0}, "components": {"format": 1.0, "value": 1.0}}
    session.parent_results = {"t1": agentic_workspace._result(
        {"id": "t1", "score": 0.0, "passed": False, "metrics": {"accuracy": 0.0},
         "components": {"format": 1.0, "value": 0.0}, "exchanges": ["not copied"]})}
    session.bench = SimpleNamespace(
        try_items=lambda candidate, parent, items, until=None: {
            "records": [{"id": item, "score": 1.0, "passed": True, **grade} for item in items],
            "folders": {}, "seed": 3, "exit_ok": True, "error": None, "workdir": tmp_path},
        relative=lambda path: "runs/x")
    code, out, _err = session._try(["t1", "t9"])
    assert code == OK
    one, nine = json.loads((session.path / "tries/1/summary.json").read_text())["items"]
    assert one == {"id": "t1", "folder": "tries/1/t1", "score": 1.0, "passed": True, **grade,
                   "parent": {"recorded": True, "score": 0.0, "passed": False,
                              "metrics": {"accuracy": 0.0},
                              "components": {"format": 1.0, "value": 0.0}}}
    assert nine["parent"] == {"recorded": False} and nine["score"] == 1.0
    assert out.splitlines()[1:5] == [
        "  t1: score 1.0, passed [accuracy 1.0, format 1.0, value 1.0]",
        "    the parent on this item: score 0.0, failed [accuracy 0.0, format 1.0, value 0.0]",
        "  t9: score 1.0, passed [accuracy 1.0, format 1.0, value 1.0]",
        "    the parent on this item: no record"]


def test_a_real_try_shows_the_parents_own_train_record_beside_it(tmp_path):
    seen: dict[str, Any] = {}

    def agent(shell: Shell) -> str:
        assert shell.run(GRAPH_OP, MODE, "set_knob", "--args", json.dumps(FIX)).returncode == OK
        seen["out"] = shell.run(TRY, "t2", "t1").stdout
        seen["rows"] = shell.json("tries/1/summary.json")["items"]
        seen["parent"] = {row["id"]: shell.json(f"{row['folder'].replace('tries/1', 'parent')}"
                                                "/record.json") for row in seen["rows"]}
        shell.submit()
        return "submitted"

    loop, model = _loop(tmp_path, agent)
    _session_ok(model)
    for row in seen["rows"]:
        record = seen["parent"][row["id"]]
        assert row["parent"]["recorded"] is True
        assert (row["parent"]["score"], row["parent"]["passed"]) == (record["score"], record["passed"])
        for key in ("metrics", "components"):
            assert row["parent"].get(key) == (record.get(key) or None)
    assert "  t2: score 1.0, passed" in seen["out"]
    assert seen["out"].count("    the parent on this item: score ") == 2
    # What the run keeps of the session reads as before for the sessions after it.
    (session,) = _journal(loop, "agentic_session")
    kept = json.loads((loop.root / session["session"] / "tries/1/summary.json").read_text())
    assert kept["items"] == seen["rows"]


def test_a_running_try_is_not_counted_as_working_time(tmp_path):
    """While a try runs beside the serving, its time is the run's: the working time
    left does not go down with it."""
    session = _bare_session(tmp_path)
    session.begin(10.0)
    session.started -= 100.0  # the turn began 100 seconds ago, and so did a try
    session.running = {"since": session.started}
    assert 9.0 < session.left() <= 10.0
    session.running = None
    assert session.left() < -80.0


# ── no change is an answer (the structure step's neutral rules) ────────────


def _says_no_change(shell: Shell) -> str:
    applied = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
    assert applied.returncode == OK, applied.stderr
    assert shell.run(TRY, "t1").returncode == OK
    (shell.cwd / SUBMISSION).write_text(json.dumps(
        {"no_change": "nothing tried\nhelped", "learned": "a note"}))
    shell.checked = shell.run(SUBMIT)
    return "no change"


def test_no_change_is_an_answer_and_its_slot_is_not_asked_again(tmp_path):
    """Under the structure step's neutral rules a session may answer that no change it
    tried is worth judging: the check takes it, the session is recorded with that
    answer and its reason, no round failed, no last turn is given, and each slot is
    asked once."""
    loop, model = _loop(tmp_path, _says_no_change, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 2, "removals": 0})
    _session_ok(model)
    assert len(model.sessions) == 2, "one session per slot, none asked again"
    for seen in model.sessions:
        checked = seen["shell"].checked
        assert checked.returncode == OK and "says that no change you tried is worth judging" in (
            checked.stdout)
        assert "If no change you tried is worth judging, say so" in seen["prompt"]
    sessions = _journal(loop, "agentic_session")
    assert [(s["outcome"], s["no_change"], s["learned"]) for s in sessions] == [
        ("no_change", "nothing tried\\nhelped", "a note")] * 2
    assert all("last_turn" not in s and "reason" not in s for s in sessions)
    assert loop.optimizer.proposal_failures == [] and len(loop.population) == 1
    assert loop.strategy_state_dict()["additions_kept"] == 0
    progress = (loop.root / "progress.jsonl").read_text()
    assert "proposal_failed" not in progress


def test_no_change_with_an_empty_edits_list_is_the_answer_too(tmp_path):
    """``{"no_change": "x", "edits": []}`` with edits left applied: the answer, with no
    last turn and no second session for the slot."""
    def agent(shell: Shell) -> str:
        applied = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
        assert applied.returncode == OK, applied.stderr
        (shell.cwd / SUBMISSION).write_text(json.dumps({"no_change": "x", "edits": []}))
        return ""

    loop, model = _loop(tmp_path, agent, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 1, "removals": 0})
    _session_ok(model)
    assert len(model.sessions) == 1
    (session,) = _journal(loop, "agentic_session")
    assert (session["outcome"], session["no_change"]) == ("no_change", "x")
    assert "last_turn" not in session and loop.optimizer.proposal_failures == []


def test_notes_alone_are_not_the_answer_that_no_change_is_worth_judging(tmp_path):
    """``{"learned": ...}`` and nothing else, under the neutral rules: the session is
    recorded as one that proposed nothing, with its note; not as having answered that
    no change is worth judging, and the next session's summary does not say it did.
    Its slot is asked once, as every slot of a structure step is."""
    seen: list[str] = []

    def agent(shell: Shell) -> str:
        if (shell.cwd / "earlier.md").exists():
            seen.append((shell.cwd / "earlier.md").read_text())
        (shell.cwd / SUBMISSION).write_text(json.dumps({"learned": "only a note"}))
        shell.checked = shell.run(SUBMIT)
        return ""

    loop, model = _loop(tmp_path, agent, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 2, "removals": 0})
    _session_ok(model)
    assert len(model.sessions) == 2, "one session per slot"
    assert model.sessions[0]["shell"].checked.returncode == REFUSED
    sessions = _journal(loop, "agentic_session")
    assert [(s["outcome"], s["learned"], "no_change" in s) for s in sessions] == [
        ("none", "only a note", False)] * 2
    assert len(loop.optimizer.proposal_failures) == 2
    (summary,) = seen
    assert "worth judging" not in summary
    assert "- it submitted no change: the session ended and its submission.json holds no change" in summary
    assert '> "only a note"' in summary


def test_without_the_neutral_rules_no_change_is_a_round_that_proposed_nothing(tmp_path):
    """``neutral_rules: false``: as before. The check refuses a submission with no
    change, the round is recorded as failed, and neither the prompt nor the README
    offers the answer."""
    readmes: list[str] = []

    def agent(shell: Shell) -> str:
        readmes.append((shell.cwd / "README.md").read_text())
        return _says_no_change(shell)

    loop, model = _loop(tmp_path, agent, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 1, "removals": 0,
                                          "neutral_rules": False})
    _session_ok(model)
    (seen,) = model.sessions
    assert seen["shell"].checked.returncode == REFUSED
    assert "no change you tried" not in seen["prompt"] + readmes[0]
    assert "Propose exactly one structural addition: one new step" in seen["prompt"]
    (session,) = _journal(loop, "agentic_session")
    assert session["outcome"] == "none" and "no_change" not in session
    assert loop.optimizer.proposal_failures == [f"NothingSubmitted: {session['reason']}"]


# ── the trial reaches what was added (the structure step's neutral rules) ──


def _adds_and_tries(*items: str) -> Script:
    def run(shell: Shell) -> str:
        applied = shell.run(GRAPH_OP, MODE, "insert", "--args", json.dumps(NEW_STEP))
        assert applied.returncode == OK, applied.stderr
        if items:
            assert shell.run(TRY, *items).returncode == OK
        shell.submit(addresses="scripted", flow_change="a check after solve",
                     prediction="no item breaks")
        return ""
    return run


def _structure(tmp_path: Path, script: Script, resume: bool = False,
               **options: Any) -> tuple[Loop, dict[str, Any]]:
    loop, model = _loop(tmp_path, script, strategy="structure_step", batch_size=4,
                        resume=resume,
                        strategy_options={"variants": 1, "removals": 0, **options})
    _session_ok(model)
    (smoke,) = _journal(loop, "smoke")
    return loop, smoke


def test_the_trial_adds_an_item_the_sessions_tries_ran_the_added_step_on(tmp_path):
    """The session tried its change on t5 and t4. The trial runs its own items and one
    more: the first item of those tries on which the added step ran. The record says
    which, and the trial's outcome is the mechanical one as ever."""
    loop, smoke = _structure(tmp_path, _adds_and_tries("t5", "t4"))
    usual = loop._smoke_items(loop.population[0])
    assert usual and "t4" not in usual and "t5" not in usual
    assert smoke["items"] == [*usual, "t4"]
    assert smoke["reach"] == {"item": "t4", "steps": 2, "of": 2} and smoke["outcome"] == "passed"
    (kept,) = loop.strategy_state_dict()["kept"]
    assert "trial_reach" not in kept


def test_a_session_without_a_try_of_its_change_is_kept_and_marked_not_reached(tmp_path):
    """No try ran the added step: the trial runs its two items, the candidate is kept,
    and both the trial's record and the kept entry say the added steps were not
    reached."""
    loop, smoke = _structure(tmp_path, _adds_and_tries())
    assert smoke["items"] == loop._smoke_items(loop.population[0])
    assert smoke["reach"] == {"note": "added steps not reached"}
    (kept,) = loop.strategy_state_dict()["kept"]
    assert kept["trial_reach"] == "added steps not reached"
    assert loop.strategy_state_dict()["additions_kept"] == 1


def test_without_the_neutral_rules_the_trial_runs_its_two_items(tmp_path):
    loop, smoke = _structure(tmp_path, _adds_and_tries("t5", "t4"), neutral_rules=False)
    assert smoke["items"] == loop._smoke_items(loop.population[0]) and "reach" not in smoke


def test_the_item_reached_is_the_one_with_most_added_steps_and_no_parent_error(tmp_path):
    """`_reach_item` alone, on try folders: the item on which the most added steps ran;
    on a tie the first by try, then by id; never one the parent ended on with an
    error; a one-call proposer (no tries) and a candidate adding no step get none."""
    from refactory_dsh.items import PASS_MARKER, STEP_SNAPSHOTS

    loop, _model = _loop(tmp_path, lambda shell: "", strategy="structure_step", run=False,
                         strategy_options={"variants": 1, "removals": 0})
    loop.root = tmp_path / "root"
    parent = Candidate(id="p", parent=None, state={"graph": {"nodes": {"solve": {"kind": "agent"}}}})
    child = Candidate(id="c", parent="p", state={"graph": {"nodes": {
        "solve": {"kind": "agent"}, "a": {"kind": "agent"}, "b": {"kind": "agent"}}}})
    loop.structure_step = "addition"
    loop._train_item_records = {"p": [{"id": "t9", "error_text": "boom"}]}

    def ran(number: int, item: str, *steps: str) -> None:
        folder = loop.root / "runs/c/occasions" / f"try_{number}" / "passes/data" / item
        (folder / ".refactory").mkdir(parents=True)
        (folder / PASS_MARKER).write_text(json.dumps({"item": item}))
        for step in steps:
            (folder / STEP_SNAPSHOTS / step).mkdir(parents=True)

    assert loop._reach_item(parent, child) == {"note": "added steps not reached"}
    ran(1, "t3", "solve")           # no added step ran
    ran(1, "t9", "a", "b")          # the parent's error: never taken
    assert loop._reach_item(parent, child) == {"note": "added steps not reached"}
    ran(2, "t2", "a")
    ran(2, "t1", "b")
    ran(10, "t0", "a")
    assert loop._reach_item(parent, child) == {"item": "t1", "steps": 1, "of": 2}
    ran(10, "t7", "a", "b")
    assert loop._reach_item(parent, child) == {"item": "t7", "steps": 2, "of": 2}
    assert loop._reach_item(parent, parent) is None, "it adds no step"
    loop.optimizer = SimpleNamespace(uses_tools=False)
    assert loop._reach_item(parent, child) is None, "a one-call proposer has no tries"


def test_the_trial_leaves_the_added_item_out_when_no_rollout_is_left_for_it(tmp_path, monkeypatch):
    """The run has rollouts for the trial's own items and not for one more: the trial
    runs those, and its record and the kept entry say the added item was left out."""
    check = Loop._smoke_check

    def capped(self, parent, candidate, **kwargs):  # type: ignore[no-untyped-def]
        # Room for exactly the trial's own items, as the check itself counts it.
        self.config = dataclasses.replace(
            self.config, max_rollouts=self.rollouts + len(self._smoke_items(parent)))
        return check(self, parent, candidate, **kwargs)

    monkeypatch.setattr(Loop, "_smoke_check", capped)
    loop, smoke = _structure(tmp_path, _adds_and_tries("t5", "t4"))
    assert smoke["items"] == loop._smoke_items(loop.population[0]) and smoke["outcome"] == "passed"
    assert smoke["reach"] == {"item": "t4", "steps": 2, "of": 2,
                              "left_out": "the run had no rollout left for it (max_rollouts)"}
    (kept,) = loop.strategy_state_dict()["kept"]
    assert kept["trial_reach"] == ("the trial left out item t4: the run had no rollout left "
                                   "for it (max_rollouts)")


def test_a_resumed_run_s_trial_adds_the_item_its_own_session_tried(tmp_path, monkeypatch):
    """Killed as the trial was about to run, after a session that tried t5 and t4 and
    ended with its submission. The resumed run takes that session's change (the journal
    holds it as ended, the run kept its submission): no session runs again, and the
    trial adds the item its tries reached, as the unkilled run's does."""
    check = Loop._smoke_check

    def killed(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise KeyboardInterrupt("killed")

    monkeypatch.setattr(Loop, "_smoke_check", killed)
    with pytest.raises(KeyboardInterrupt):
        _structure(tmp_path, _adds_and_tries("t5", "t4"))
    monkeypatch.setattr(Loop, "_smoke_check", check)
    def again(shell: Shell) -> str:
        raise AssertionError("a session ran again")

    loop, smoke = _structure(tmp_path, again, resume=True)
    assert len(_journal(loop, "agentic_session")) == 1
    assert smoke["reach"] == {"item": "t4", "steps": 2, "of": 2}
    assert smoke["items"][-1] == "t4"
    assert loop.strategy_state_dict()["additions_kept"] == 1
    assert loop.optimizer.proposal_rounds == 1 and loop.optimizer.proposal_failures == []


# ── the analyst stage before the round's first session (`analysts` on) ────────

def _analysed_round(tmp_path, monkeypatch, script, **overrides):
    """A structure step of two slots with the analysts on; the analyst and merge calls
    the scripted model answered, and what each session found in its workspace."""
    from test_analysts import _answering_analysts

    calls = _answering_analysts(monkeypatch)
    found: list[dict[str, Any]] = []

    def session(shell: Shell) -> str:
        path = shell.cwd / agentic_workspace.ANALYSTS
        found.append({"file": path.read_text() if path.exists() else None,
                      "readme": (shell.cwd / "README.md").read_text(), "calls": len(calls)})
        return script(shell)

    settings = {"analysts": True, "parts_manifest": _parts(tmp_path), **overrides}
    loop, model = _loop(tmp_path, session, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 2, "removals": 0}, **settings)
    return loop, model, calls, found


def test_the_round_s_analysts_run_once_and_each_session_holds_their_findings(
        tmp_path, monkeypatch):
    """The analyst stage runs before the round's first session, on the parent's train
    items only, and is journaled once. Both sessions of the round find the same ranked
    findings as a file, and the README says what the file is: who read what, no advice."""
    from test_analysts import ANALYST_SYSTEMS, _items

    loop, model, calls, found = _analysed_round(tmp_path, monkeypatch, lambda shell: "")
    _session_ok(model)
    assert len(found) == 2 and found[0]["calls"] == found[1]["calls"] == len(calls) > 0
    assert found[0]["file"] == found[1]["file"]
    read = [item for system, prompt in calls if system in ANALYST_SYSTEMS
            for item in _items(prompt)]
    assert sorted(read) == sorted(TRAIN), "every train item once, and none other"
    for _system, prompt in calls:
        for item in (*VAL, *TEST):
            assert f"Item {item}" not in prompt and f'"{item}"' not in prompt, item
    text = found[0]["file"]
    assert text.startswith("## What the analysts found, ranked\n") and "FAILURE over" in text
    assert "none says what to change" in text
    line = found[0]["readme"].split(f"- `{agentic_workspace.ANALYSTS}`: ")[1].split("\n- ")[0]
    (entry,) = _journal(loop, "analyst_findings")
    assert (f"({entry['failed_items']} failed and {entry['passed_items']} passed items in all)"
            in line), line
    assert not re.search(r"\b(should|must|first|start|use it|read it)\b", line), line
    assert "its tool calls and their results as `files/step_visits.json`" in line and "in full" not in line
    assert entry["calls"] == len(calls) and not entry.get("error")
    assert entry["failed_items"] + entry["passed_items"] == len(TRAIN)
    # The file is true where it is read: a session, with the items' files under parent/.
    assert "Before this session, analysts read" in text and "this request" not in text
    assert "evidence below" not in text
    assert ("An item's files are `parent/<item>/record.json` and `parent/<item>/files/`"
            in text) and text.count("parent/<item>/record.json") == 1
    # Every finding lists all its item ids.
    for found_ in entry["findings"]:
        listed = f"{len(found_['items'])} item(s): {', '.join(found_['items'])}"
        assert found_["items"] and listed in text, listed
    # The session prompt names the file as it names earlier.md, with no advice on it.
    said = agentic.ANALYSED.format(analysts=agentic_workspace.ANALYSTS)
    for seen in model.sessions:
        assert seen["prompt"].count(said) == 1
    assert "every finding, with how\nmany items it covers and which" in said
    assert not re.search(r"\b(should|must|fix|change|pick|most)\b", said), said


def test_without_analysts_a_session_has_no_such_file_and_no_call_is_made(tmp_path, monkeypatch):
    loop, model, calls, found = _analysed_round(tmp_path, monkeypatch, lambda shell: "",
                                                analysts=False)
    _session_ok(model)
    assert len(found) == 2 and calls == [] and _journal(loop, "analyst_findings") == []
    assert all(f["file"] is None and agentic_workspace.ANALYSTS not in f["readme"] for f in found)
    # The prompt is what it was: it differs from an analysed round's by that sentence only.
    (tmp_path / "with").mkdir()
    with_loop = _analysed_round(tmp_path / "with", monkeypatch, lambda shell: "")[1]
    said = agentic.ANALYSED.format(analysts=agentic_workspace.ANALYSTS)
    assert "analysts" not in model.sessions[0]["prompt"]
    assert with_loop.sessions[0]["prompt"].replace(said, "") == model.sessions[0]["prompt"]


def test_a_failed_analyst_stage_is_a_fault_and_no_session_runs(tmp_path, monkeypatch):
    """An analyst call that fails every attempt: the round fails as a fault of the
    platform (never "submitted nothing"), no session runs on fewer findings, and the
    journal holds the stage with its error."""
    from test_analysts import ANALYST_SYSTEMS

    original = ComboModel.complete

    def refused(self, prompt, *, system="", **kwargs):  # type: ignore[no-untyped-def]
        if system in ANALYST_SYSTEMS:
            raise RuntimeError("API Error: 529 overloaded")
        return original(self, prompt, system=system, **kwargs)

    monkeypatch.setattr(ComboModel, "complete", refused)
    monkeypatch.setattr(AutoresearchOptimizer, "_wait", lambda self, seconds: None)

    def never(shell: Shell) -> str:
        raise AssertionError("a session ran")

    loop, model = _loop(tmp_path, never, strategy="structure_step", batch_size=4,
                        strategy_options={"variants": 1, "removals": 0}, analysts=True)
    assert model.sessions == [] and _journal(loop, "agentic_session") == []
    (failure,) = loop.optimizer.proposal_failures
    assert failure.startswith("SessionFailed: the analyst stage failed") and "529" in failure
    assert any(b.get("error") for e in _journal(loop, "analyst_findings") for b in e["batches"])


def test_a_resumed_round_reuses_its_analysis(tmp_path, monkeypatch):
    """Killed inside the round's first session. The resumed run's session has the same
    findings, no analyst is asked again, and the stage is in the journal once."""
    def killed(shell: Shell) -> str:
        raise KeyboardInterrupt("killed")

    with pytest.raises(KeyboardInterrupt):
        _analysed_round(tmp_path, monkeypatch, killed)
    first = (tmp_path / "run").rglob("journal.jsonl").__next__().read_text()
    paid = sum(json.loads(line).get("calls", 0) for line in first.splitlines()
               if '"analyst_findings"' in line)
    assert paid > 0
    with monkeypatch.context() as patch:
        loop, model, calls, found = _analysed_round(tmp_path, patch, lambda shell: "",
                                                    resume=True)
    _session_ok(model)
    assert calls == [], "answered from what the run kept"
    assert len(found) == 2 and found[0]["file"] and found[0]["file"] == found[1]["file"]
    assert [e["calls"] for e in _journal(loop, "analyst_findings")] == [paid]
