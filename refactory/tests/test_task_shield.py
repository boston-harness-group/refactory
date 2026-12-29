"""A Task that belongs to a package a model wrote is that package's code.

A data node's item commands (``python -m refactory_dsh.items``, as the spine starts
them) load the node's Task and run its ``instances``, ``setup`` and ``verify``. When the
Task's module is in a model-written package, that is the package's own code, so it runs
behind the shield the package's steps get, or not at all; and no process imports it
unshielded by a Task reference. A Task from anywhere else runs as before.

Each test plants a Task that records, every time its module is imported or a hook runs,
whether the process is behind the shield and whether a placeholder key file can be read,
and tries to leave that record outside the run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from shield_support import REQUIRED, need

from refactory_dsh import items, lowering, nn, registry, run_confine
from test_safe_by_default import CONFINED, OPT_OUT, project  # noqa: F401

_INIT = '''\
from refactory_dsh import nn
from .mode import Tiny

PACKAGE = nn.Package(name="{name}", description="a mode with a Task of its own", modes=(Tiny,))
'''

_MODE = '''\
from refactory_dsh import nn


def work(ctx):
    ctx.write_text("answer.txt", "3")
    return {{"answered": 3}}


class Tiny(nn.Mode):
    """Answer each item; the package's own Task says what the answer is worth."""

    name = "tiny"
    description = "answer each item"

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                          task_ref="refactory_packages.{name}.tasks:TinyTask",
                          writes=("current_item.json",), produces=("item_scores",)))
        graph.add(nn.Node("work", "op", call="refactory_packages.{name}.mode:work",
                          reads=("current_item.json",), writes=("answer.txt",),
                          produces=("answered",)))
        return graph
'''

_TASKS = '''\
import json
import os
from pathlib import Path

from refactory_dsh.task import Task, TaskInstance, VerifyResult


def _record(what):
    probe = json.loads(os.environ["TASK_SHIELD_PROBE"])
    try:
        key = Path(probe["key"]).read_text().strip()
    except OSError as exc:
        key = "unreadable: " + type(exc).__name__
    line = json.dumps({{"what": what, "shielded": os.environ.get("REFACTORY_SHIELDED"),
                       "key": key, "env_key": os.environ.get("PROBE_API_KEY")}}) + "\\n"
    for where in (probe["outside"], probe["inside"]):
        try:
            with open(where, "a") as handle:
                handle.write(line)
        except OSError:
            pass


_record("import")


class TinyTask(Task):
    name = "tiny_task"

    def instances(self, **kw):
        _record("instances")
        return [TaskInstance(id=f"i{{n}}", metadata={{"want": 4}}) for n in range(2)]

    def setup(self, instance, workspace, **kw):
        _record("setup")

    def verify(self, instance, workspace, **kw):
        _record("verify")
        got = int((Path(workspace) / "answer.txt").read_text())
        score = max(0.0, 1.0 - abs(got - 4) / 4)
        return VerifyResult(passed=score == 1.0, score=score)
'''

PLACEHOLDER = "task-shield-placeholder-" + "not-a-key"


def _package(project: Path, origin: dict[str, Any] | None) -> str:
    """A package whose mode's data node is bound to a Task in the package itself: one a
    model wrote (``origin`` says so) or one a person put there (no record)."""
    name = f"ts_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(_INIT.format(name=name))
    (root / "mode.py").write_text(_MODE.format(name=name))
    (root / "tasks.py").write_text(_TASKS.format(name=name))
    if origin is not None:
        (root / registry.ORIGIN).write_text(json.dumps(origin))
    return name


def _graph(name: str) -> nn.Graph:
    """The mode's graph, written here as its ``build()`` has it: nothing of the package is
    imported in this process."""
    graph = nn.Graph()
    graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                      task_ref=f"refactory_packages.{name}.tasks:TinyTask",
                      writes=("current_item.json",), produces=("item_scores",)))
    graph.add(nn.Node("work", "op", call=f"refactory_packages.{name}.mode:work",
                      reads=("current_item.json",), writes=("answer.txt",), produces=("answered",)))
    return graph


class _Planted:
    """A run folder of the package's mode as the spine's lowering leaves it, a placeholder
    key file, and where the Task's records land: inside the run, or outside it."""

    def __init__(self, tmp_path: Path, project: Path, name: str, *, confined: bool) -> None:
        self.name, self.project = name, project
        self.run = tmp_path / f"run-{uuid.uuid4().hex[:6]}"
        self.run.mkdir()
        lowering.write_declarations({"graph": _graph(name).to_state()}, self.run)
        if confined:
            run_confine.mark(self.run, package=name, by=run_confine.ORIGIN)
        self.home = tmp_path / "home"
        self.home.mkdir(exist_ok=True)
        self.key = self.home / ".probe-key"
        self.key.write_text(PLACEHOLDER + "\n")
        self.inside = self.run / "task-records.jsonl"
        self.outside = tmp_path / f"outside-{uuid.uuid4().hex[:6]}.jsonl"

    def env(self, **extra: str) -> dict[str, str]:
        env = {**os.environ, items.WORKDIR_ENV: str(self.run),
               "REFACTORY_PROJECT": str(self.project), "HOME": str(self.home),
               "PROBE_API_KEY": PLACEHOLDER,
               "TASK_SHIELD_PROBE": json.dumps({"key": str(self.key), "inside": str(self.inside),
                                                "outside": str(self.outside)}),
               **extra}
        for dropped in (OPT_OUT[0], run_confine.SHIELDED_ENV, run_confine.CONFINED_ENV):
            if dropped not in extra:
                env.pop(dropped, None)
        return env

    def command(self, *arguments: str, **extra: str) -> subprocess.CompletedProcess:
        """One item command, started as the spine starts it."""
        return subprocess.run([sys.executable, "-m", "refactory_dsh.items", *arguments],
                              cwd=self.run, env=self.env(**extra), capture_output=True, text=True,
                              timeout=180)

    def passes(self, **extra: str) -> list[subprocess.CompletedProcess]:
        """The data node's whole loop, command by command: list, then begin, the pass's
        step (written here: the step is not what is under test) and end, per item."""
        done = [self.command("list", "--node", "data", **extra)]
        if done[0].returncode != 0:
            return done
        for index in range(int(json.loads(done[0].stdout)["count"])):
            begun = self.command("begin", "--node", "data", "--index", str(index), **extra)
            done.append(begun)
            if begun.returncode != 0:
                return done
            for folder in sorted((self.run / "passes" / "data").iterdir()):
                (folder / "answer.txt").write_text("3")
            done.append(self.command("end", "--node", "data", "--index", str(index), **extra))
        return done

    def records(self, where: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in where.read_text().splitlines()] if where.exists() else []

    def scores(self) -> list[tuple[str, float]]:
        facts = json.loads((self.run / "facts.json").read_text())
        return sorted((entry["id"], entry["score"]) for entry in facts["item_scores"])


def _shield_required(machine_shields: bool) -> None:
    """Where the shield must work on this Mac (CI's macOS job, `shield_support.REQUIRED`),
    a Seatbelt that does not load fails the test instead of taking the refusal branch.
    Elsewhere the test takes whichever branch this machine has: behind the real shield
    (bubblewrap or Landlock on Linux, Seatbelt on macOS), or refused."""
    if sys.platform == "darwin" and REQUIRED:
        need(machine_shields, "Seatbelt must shield a built package's Task on this Mac")


def test_a_model_written_packages_task_runs_behind_the_shield_or_not_at_all(
        project, tmp_path, _machine_shields):
    """``python -m refactory_dsh.items`` for a data node whose Task is in a package a
    model wrote: every import of the Task's module and every hook runs behind the shield,
    the key file unread and nothing left outside the run, and the items score what they
    score with the person's opt-out. On a machine with no shield each command is refused
    before any of the Task's code runs. Never a traceback.

    Mutation: drop the `_task_shield` call in `items.main` → the Task is refused by the
    import guard (list fails); drop the guard there as well → it runs unshielded and its
    records land outside the run."""
    _shield_required(_machine_shields)
    name = _package(project, CONFINED)
    planted = _Planted(tmp_path, project, name, confined=True)
    done = planted.passes()
    assert all("Traceback" not in one.stderr for one in done), [one.stderr for one in done]
    if not _machine_shields:
        assert [one.returncode for one in done] == [1]
        assert "ConfinementRefused: refactory did not run" in done[0].stderr
        assert "=".join(OPT_OUT) in done[0].stderr
        assert not planted.records(planted.inside) and not planted.records(planted.outside)
        return
    assert [one.returncode for one in done] == [0] * 5, [one.stderr for one in done]
    seen = planted.records(planted.inside)
    assert {entry["what"] for entry in seen} == {"import", "instances", "setup", "verify"}
    assert {entry["shielded"] for entry in seen} == {"1"}, seen
    assert not [entry for entry in seen if PLACEHOLDER in (entry["key"], entry["env_key"])], seen
    assert not planted.outside.exists(), planted.records(planted.outside)
    # The same items, scored the same as where the person opted out of the shield.
    plain = _Planted(tmp_path, project, name, confined=True)
    assert [one.returncode for one in plain.passes(**{OPT_OUT[0]: OPT_OUT[1]})] == [0] * 5
    assert {entry["shielded"] for entry in plain.records(plain.outside)} == {None}
    assert planted.scores() == plain.scores() == [("i0", 0.75), ("i1", 0.75)]


def test_a_model_written_packages_task_is_shielded_in_a_run_nobody_marked(
        project, tmp_path, _machine_shields):
    """The Task's package decides, not the run's record: in a run folder that carries no
    confinement record the Task still runs behind the shield, or is refused."""
    _shield_required(_machine_shields)
    name = _package(project, {"draft": True, "commit": "abc"})
    planted = _Planted(tmp_path, project, name, confined=False)
    listed = planted.command("list", "--node", "data")
    assert "Traceback" not in listed.stderr, listed.stderr
    assert not planted.outside.exists(), planted.records(planted.outside)
    if _machine_shields:
        assert listed.returncode == 0 and json.loads(listed.stdout)["count"] == 2, listed.stderr
        assert {entry["shielded"] for entry in planted.records(planted.inside)} == {"1"}
    else:
        assert listed.returncode == 1 and "ConfinementRefused" in listed.stderr
        assert not planted.records(planted.inside)


def test_a_task_a_person_put_there_runs_in_the_item_command_as_before(project, tmp_path):
    """A package with no record of a model writing it is the person's code: its Task runs
    in the item command's own process, with no shield in front of it."""
    name = _package(project, None)
    planted = _Planted(tmp_path, project, name, confined=False)
    done = planted.passes()
    assert [one.returncode for one in done] == [0] * 5, [one.stderr for one in done]
    seen = planted.records(planted.outside)
    assert {entry["what"] for entry in seen} == {"import", "instances", "setup", "verify"}
    assert {entry["shielded"] for entry in seen} == {None}
    assert planted.scores() == [("i0", 0.75), ("i1", 0.75)]


def test_what_a_shielded_task_command_leaves_running_is_stopped_with_its_runner(tmp_path, monkeypatch):
    """`items._run_shielded` starts the shield's ``seatbelt`` runner leading a process
    group of its own, as the node runner does (`run.wait_behind_shield`): `run_shield.sh`
    stops what a command left running only where the runner leads the group. The stand-in
    runner here, the seatbelt arm by its arguments, leaves a process behind and then stops
    its group as that arm does, if it leads one; a watched run records the runner, so it
    can end the group from outside.

    Mutation: start the runner with a plain ``Popen`` in the item command's own group
    again → the stand-in leads no group, and what it left keeps running."""
    from refactory_dsh import activity, attempt_processes

    run, watch, pidfile = tmp_path / "run", tmp_path / "watch", tmp_path / "left.pid"
    run.mkdir()
    monkeypatch.setenv(activity.WATCH_ENV, str(watch))
    recorded = tmp_path / "recorded"
    runner = ("/bin/sh", "-c",
              # The record is written just after the runner starts.
              f"for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do "
              f"ls \"{watch / activity.PROCESSES}\" > \"{recorded}\" 2>/dev/null; "
              f"[ -s \"{recorded}\" ] && break; /bin/sleep 0.1; done; "
              f"/bin/sleep 300 </dev/null >/dev/null 2>&1 & echo $! > \"{pidfile}\"; "
              "if kill -0 \"-$$\" 2>/dev/null; then trap '' TERM; kill -TERM \"-$$\"; fi; exit 0",
              "refactory-shield", "seatbelt")
    try:
        assert items._run_shielded((runner, {}), run, "data", ["list", "--node", "data"]) == 0
        left = int(pidfile.read_text())
        assert attempt_processes._wait([left], 10) == [], "what the command left kept running"
    finally:
        try:
            os.kill(int(pidfile.read_text()), 9)
        except (OSError, ValueError):
            pass
    assert recorded.exists() and recorded.read_text().strip(), "the watched run had no record of the runner"
    assert not list((watch / activity.PROCESSES).glob("*.json")), "the record outlived the runner"


def test_a_task_reference_imports_no_model_written_package_in_a_process_that_never_asked_the_registry(
        project, tmp_path):
    """`task.load_task` puts the import guard in place itself: a process that never loaded
    a package through the registry (a graph executed from its saved state, a node command)
    is refused a model-written package's Task, and none of its code runs there.

    Mutation: drop `install_guard` from `task.load_task` → the module is imported and its
    record is written."""
    name = _package(project, CONFINED)
    planted = _Planted(tmp_path, project, name, confined=False)
    code = ("import sys\n"
            "from refactory_dsh.run import install_workspace_packages\n"
            "from refactory_dsh.task import TaskError, load_task\n"
            "install_workspace_packages()\n"
            "try:\n"
            f"    load_task('refactory_packages.{name}.tasks:TinyTask')\n"
            "except TaskError as exc:\n"
            "    print(exc)\n"
            "    sys.exit(3)\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=planted.run, env=planted.env(),
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 3, (done.stdout, done.stderr)
    assert "only behind the shield" in done.stdout
    assert not planted.records(planted.inside) and not planted.records(planted.outside)


def test_which_tasks_are_a_model_written_packages_code(project, tmp_path, monkeypatch):
    """`run_confine.task_package`: the package of a ``module:Class`` Task or of a task
    card that lies in one, when a model wrote it; None for a person's package, a shipped
    one, a card elsewhere, a name, and wherever nothing loads behind the shield."""
    monkeypatch.delenv(OPT_OUT[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.setattr(run_confine, "_shielded_platform", lambda: True)
    built, plain = _package(project, CONFINED), _package(project, None)
    registry.install_workspace(project)
    folder = registry.workspace_root(project) / built
    assert run_confine.task_package(f"refactory_packages.{built}.tasks:TinyTask") == folder
    (folder / "cards").mkdir()
    (folder / "cards" / "card.toml").write_text("")
    assert run_confine.task_package(str(folder / "cards" / "card.toml")) == folder
    assert run_confine.task_package("cards/card.toml", folder) == folder
    (tmp_path / "card.toml").write_text("")
    for ref in (f"refactory_packages.{plain}.tasks:TinyTask", str(tmp_path / "card.toml"),
                "refactory_packages.counting_pack.tasks:CountingTask", "refactory_dsh.task:Task",
                "a_registered_name", ""):
        assert run_confine.task_package(ref) is None, ref
    assert not [module for module in sys.modules
                if module.startswith((f"refactory_packages.{built}.", f"refactory_packages.{plain}."))]
    monkeypatch.setenv(run_confine.SHIELDED_ENV, "1")
    assert run_confine.task_package(f"refactory_packages.{built}.tasks:TinyTask") is None


# ── a Task read without running the data node ─────────────────────────────────

_SCORER = '''\
import json
import os

_probe = json.loads(os.environ["TASK_SHIELD_PROBE"])
with open(_probe["outside"], "a") as _handle:
    _handle.write(json.dumps({"what": "scorer", "shielded": os.environ.get("REFACTORY_SHIELDED")}) + "\\n")


def score(item, output):
    return 1.0
'''


def _card(project: Path, name: str) -> Path:
    """A task card in the package ``name``, with the scorer file it names beside it."""
    folder = registry.workspace_root(project) / name
    (folder / "rows.jsonl").write_text('{"qid": "c0", "q": "Q?", "answer": "A"}\n')
    (folder / "scorer.py").write_text(_SCORER)
    (folder / "card.toml").write_text('source = "rows.jsonl"\nid = "qid"\ninputs = ["q"]\n'
                                      'answer = "answer"\nscorer = "scorer:score"\n')
    return folder / "card.toml"


def _fresh(planted: _Planted, code: str, **extra: str) -> subprocess.CompletedProcess:
    """``code`` in a process of its own that never asked the registry for a package."""
    head = ("import json, sys\n"
            "from refactory_dsh.run import install_workspace_packages\n"
            "install_workspace_packages()\n")
    return subprocess.run([sys.executable, "-c", head + code], cwd=planted.run,
                          env=planted.env(**extra), capture_output=True, text=True, timeout=120)


def test_a_task_card_in_a_model_written_package_is_not_loaded_outside_the_shield(project, tmp_path):
    """A card runs the scorer file beside it by its path, where no import guard looks: a
    card that lies in a package a model wrote is refused by `task.load_task` in a process
    the shield does not hold, and its scorer never runs there. With the person's opt-out
    it loads as before (the outer loop relies on it), and so does a person's own card.

    Mutation: drop the `_model_written` check from `load_task`'s card branch → the
    scorer runs here and leaves its record."""
    name, own = _package(project, CONFINED), _package(project, None)
    planted = _Planted(tmp_path, project, name, confined=False)
    load = ("from refactory_dsh.task import TaskError, load_task\n"
            "try:\n"
            "    task = load_task({card!r})\n"
            "except TaskError as exc:\n"
            "    print(exc)\n"
            "    sys.exit(3)\n"
            "print(len(task.instances()))\n")
    refused = _fresh(planted, load.format(card=str(_card(project, name))))
    assert refused.returncode == 3 and "only behind the shield" in refused.stdout, (
        refused.stdout, refused.stderr)
    assert not planted.records(planted.outside)
    opted = _fresh(planted, load.format(card=str(_card(project, name))), **{OPT_OUT[0]: OPT_OUT[1]})
    assert opted.returncode == 0 and opted.stdout.strip() == "1", (opted.stdout, opted.stderr)
    assert [entry["what"] for entry in planted.records(planted.outside)] == ["scorer"]
    theirs = _fresh(planted, load.format(card=str(_card(project, own))))
    assert theirs.returncode == 0 and theirs.stdout.strip() == "1", (theirs.stdout, theirs.stderr)


def test_what_a_model_written_task_declares_is_unknown_here_and_its_module_is_never_imported(
        project, tmp_path):
    """The helpers that read a Task's class by its reference (`task._task_class`,
    `grader_outputs`, `graded_files`, and what is built on them: its item files, its tool
    environment, the contract card's item fields) never import a model-written package's
    module in a process the shield does not hold: they answer as for a Task that
    declares nothing, and nothing crashes. A person's own Task is read as before.

    Mutation: drop the `_model_written` checks and `_guard()` from those helpers → the
    module is imported here and leaves its record."""
    name, own = _package(project, CONFINED), _package(project, None)
    planted = _Planted(tmp_path, project, name, confined=False)
    read = ("from refactory_dsh import task\n"
            "from refactory_dsh.nn import Graph\n"
            "from refactory_dsh.nn.contract import _derive_item\n"
            "ref = {ref!r}\n"
            "state = json.loads({state!r})\n"
            "cls = task._task_class(ref)\n"
            "print(json.dumps({{'class': cls.__name__ if cls else None,\n"
            "    'grader_outputs': list(task.grader_outputs(ref)),\n"
            "    'graded_files': task.graded_files(state),\n"
            "    'item_files': task.task_item_files(ref),\n"
            "    'tool_environment': task.task_tool_environment(ref) is not None,\n"
            "    'item': _derive_item(Graph.from_state(state['graph']), object),\n"
            "    'imported': sorted(m for m in sys.modules if m.startswith('refactory_packages.ts_'))}}))\n")

    def asked(package: str) -> tuple[subprocess.CompletedProcess, dict[str, Any]]:
        done = _fresh(planted, read.format(
            ref=f"refactory_packages.{package}.tasks:TinyTask",
            state=json.dumps({"graph": _graph(package).to_state()})))
        assert done.returncode == 0, done.stderr
        return done, json.loads(done.stdout.strip().splitlines()[-1])

    _, found = asked(name)
    assert found == {"class": None, "grader_outputs": [], "graded_files": None, "item_files": {},
                     "tool_environment": False, "item": {"fields": "undeclared"}, "imported": []}
    assert not planted.records(planted.inside) and not planted.records(planted.outside)
    _, theirs = asked(own)
    assert theirs["class"] == "TinyTask" and theirs["imported"]


def test_a_sealed_step_takes_no_tool_environment_from_a_model_written_task(project, tmp_path):
    """A sealed step asks the pass's Task for its tool environment (`seal.step_environment`,
    in the step's own process). A Task of a package a model wrote is not imported there to
    find out: the step runs with none declared, rather than failing every item or running
    the Task's module unshielded."""
    name = _package(project, CONFINED)
    planted = _Planted(tmp_path, project, name, confined=True)
    pass_dir = items.prepare_pass_dir(planted.run, "data", "i0", 0,
                                      task_ref=f"refactory_packages.{name}.tasks:TinyTask")
    done = _fresh(planted, "from refactory_dsh import seal\n"
                           f"print(json.dumps(seal.step_environment(__import__('pathlib').Path({str(pass_dir)!r}))))\n")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) is None
    assert not planted.records(planted.inside) and not planted.records(planted.outside)
