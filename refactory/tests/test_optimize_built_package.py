"""The outer loop on a package a model wrote: optimize starts, adopt keeps the wall.

A package create built loads behind the shield (`shielded_package`), so what the
registry hands out for its mode is a stand-in class that no module here defines.
``refactory optimize`` settles its profile before the loop swaps the real class in, and
that step asked ``inspect`` for the stand-in's file. These tests run the whole command
on such a package (a scored mode over a Task-bound data node, the shape create writes),
then adopt the winner and search the adopted mode again.

The shield is a stand-in (`test_safe_by_default.STAND_IN`): the path the package takes is
the real one (a child process per load, score and step), on any machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import adopt as adopt_module
from refactory_dsh import loop as loop_module
from refactory_dsh import profiles, recovery, registry, run_confine, shielded_package, workspace

#: A command prefix shaped like the real shield's that runs the command as it is.
STAND_IN = ("/bin/sh", "-c", 'shift; exec "$@"', "refactory-shield", "stand-in")

_INIT = '''\
from refactory_dsh.nn import Package

from .mode import Made

PACKAGE = Package(name="{name}", description="a created-style package", modes=(Made,),
                  ops=("refactory_packages.{name}.ops",))
'''
_MODE = '''\
from refactory_dsh import nn

OPS = "refactory_packages.{name}.ops"
TASK_REF = "refactory_packages.{name}.tasks:MadeTask"


class Made(nn.Mode):
    """Answer every item with the `guess` knob; the Task scores how close it is."""

    name = "made"
    description = "answer each item with a knob"

    @classmethod
    def declare(cls):
        return {{"guess": nn.Knob(1, "int", lo=0, hi=9, description="the answer for every item")}}

    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                          task_ref=TASK_REF, writes=("current_item.json",),
                          produces=("item_scores",)))
        graph.add(nn.Node("work", "op", call=f"{{OPS}}:work", knobs=("guess",),
                          reads=("current_item.json",), writes=("answer.txt", "where.json"),
                          produces=("answered",)))
        graph.add(nn.Node("finish", "op", call=f"{{OPS}}:finish", writes=("result.json",),
                          produces=("done",)))
        graph.connect("data", "finish")
        return graph

    def score(self, run):
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
'''
#: The step says where it ran: the process, and whether the shield holds it.
_OPS = '''\
import os


def work(ctx):
    guess = int(ctx.knob("guess", 1))
    ctx.write_text("answer.txt", str(guess))
    ctx.write_json("where.json", {"pid": os.getpid(), "shielded": os.environ.get("REFACTORY_SHIELDED")})
    return {"answered": guess}


def finish(ctx):
    ctx.write_json("result.json", {"done": True})
    return {"done": True}
'''
_TASKS = '''\
from pathlib import Path

from refactory_dsh.task import Task, TaskInstance, VerifyResult


class MadeTask(Task):
    name = "made_task"

    def instances(self, **kw):
        return [TaskInstance(id=f"i{n}", metadata={}) for n in range(6)]

    def setup(self, instance, workspace, **kw):
        pass

    def verify(self, instance, workspace, **kw):
        try:
            got = int((Path(workspace) / "answer.txt").read_text())
        except (OSError, ValueError):
            return VerifyResult(passed=False, score=0.0)
        score = max(0.0, 1.0 - abs(got - 4) / 4)
        return VerifyResult(passed=score == 1.0, score=score)
'''
FILES = {"__init__.py": _INIT, "mode.py": _MODE, "ops.py": _OPS, "tasks.py": _TASKS}
#: What create and edit record of a package they install.
CONFINED = {"run_id": "r1", "confined": True}


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    """A project on Linux with a shield that changes nothing, and no opt-out."""
    monkeypatch.delenv(workspace.UNCONFINED_OPT_IN[0], raising=False)
    monkeypatch.delenv(run_confine.SHIELDED_ENV, raising=False)
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    monkeypatch.setattr(run_confine, "_linux", lambda: True)
    monkeypatch.setattr(run_confine, "code_shield", lambda confinement, **kw: (STAND_IN, ""))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    monkeypatch.chdir(project)
    return project


@pytest.fixture
def made(project) -> Any:
    """A package create built, not yet loaded; what this process imported of it (the
    outer loop does) is forgotten afterwards."""
    name = f"made_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    for file, text in FILES.items():
        (root / file).write_text(text.replace("{name}", name).replace("{{", "{").replace("}}", "}"))
    (root / registry.ORIGIN).write_text(json.dumps(CONFINED))
    names = [name]
    yield name, root, names
    for used in names:
        shielded_package._in_process.discard(used)
        for module in [m for m in sys.modules if m.startswith(f"refactory_packages.{used}")]:
            sys.modules.pop(module, None)


def _optimize(project: Path, mode: str, root: Path, *extra: str) -> int:
    return loop_module.main([mode, "--project", str(project), "--runs-root", str(root),
                             "--evaluator", "walker", "--optimizer", "random", "--preset", "knob_only",
                             "--epochs", "1", "--batch-size", "2", "--seed", "3", *extra])


def _imported(name: str) -> list[str]:
    return [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]


def test_a_built_modes_profile_is_settled_from_its_folder_without_importing_it(project, made):
    """The profile's record of the code a search ran on is read from the package's
    folder: the mode's file, and the file of each module of the package a node names.
    Nothing of the package is imported here to find them.

    Mutation: ask ``inspect.getfile`` for the stand-in's file → TypeError (it is a class
    no module here defines)."""
    name, root, _ = made
    mode_class = registry.resolve(project, f"{name}/made")[1]
    assert getattr(mode_class, shielded_package.ROOT_ATTRIBUTE, None), "the registry handed out the real class"
    assert shielded_package.source_file(mode_class) == root / "mode.py"
    snapshot = profiles.resolve(project, f"{name}/made",
                                overrides={"evaluator": "walker", "optimizer": "random"})
    context = snapshot["evaluation_context"]

    def sha(file: str) -> str:
        return hashlib.sha256((root / file).read_bytes()).hexdigest()

    assert context["implementation"] == sha("mode.py")
    assert context["dependencies"] == {
        f"refactory_packages.{name}.tasks:MadeTask": sha("tasks.py"),
        f"refactory_packages.{name}.ops:work": sha("ops.py"),
        f"refactory_packages.{name}.ops:finish": sha("ops.py")}
    assert _imported(name) == []
    # A module of the package that is a folder, and one that is not there.
    (root / "deep").mkdir()
    (root / "deep" / "__init__.py").write_text("")
    assert shielded_package.module_file(f"refactory_packages.{name}.deep") == root / "deep" / "__init__.py"
    assert shielded_package.module_file(f"refactory_packages.{name}") == root / "__init__.py"
    assert shielded_package.module_file(f"refactory_packages.{name}.missing") is None
    # Any other module is the caller's to import, as before.
    assert shielded_package.module_file("refactory_packages.counting_pack.ops") is None
    assert shielded_package.module_file("json") is None


def test_optimize_runs_on_a_built_package_and_leaves_its_wall_up(project, made, tmp_path, capsys):
    """``refactory optimize`` on a package create built starts, searches and reports; the
    package's record is what it was (still confined, not promoted), and each candidate's
    step ran in a process behind the shield.

    Mutation: settle the profile with ``inspect.getfile(klass)`` → the command ends
    before the search with exit 1 and names a TypeError."""
    name, root, _ = made
    runs = tmp_path / "opt"
    code = _optimize(project, f"{name}/made", runs)
    said = capsys.readouterr()
    assert code == 0, said.err[-2000:]
    report = json.loads(said.out[said.out.index("{"):])
    assert report["exit_ok"] and report["error"] is None
    assert report["seed_score"] == 0.25 and report["best_score"] >= report["seed_score"]
    assert report["evaluations"] >= 2
    assert json.loads((root / registry.ORIGIN).read_text()) == CONFINED
    assert run_confine.is_built(root)
    where = [json.loads(path.read_text()) for path in runs.rglob("where.json")]
    assert where, "no candidate's step left its record"
    assert {seen["shielded"] for seen in where} == {"1"}
    assert os.getpid() not in {seen["pid"] for seen in where}
    assert "outside the shield" in said.err, "loading the mode's code here was not said"


def test_the_winner_of_a_built_package_is_adopted_behind_the_same_wall(project, made, tmp_path, capsys):
    """Adopting the winner of a search on a built package writes a package that is
    confined too (it subclasses the searched mode and runs its ops), loads as a stand-in,
    builds the winner, and can itself be searched: the loop then loads both packages'
    code, and says so for each.

    Mutation: write no record for the adopted package → it is imported in this process,
    where importing the built package it subclasses is refused. Or look the searched
    package's ops up through the import system → the run's start is refused there."""
    name, root, names = made
    runs = tmp_path / "opt"
    assert _optimize(project, f"{name}/made", runs, "--epochs", "2") == 0
    capsys.readouterr()
    for used in list(names):  # as a new command would find it: nothing imported here
        shielded_package._in_process.discard(used)
        for module in _imported(used):
            sys.modules.pop(module, None)
    better = f"{name}_better"
    names.append(better)
    result = adopt_module.adopt(runs, as_name=better, project=project)
    adopted_root = registry.workspace_root(project) / better
    recorded = json.loads((adopted_root / registry.ORIGIN).read_text())
    assert recorded["confined"] is True and recorded["source_package"] == name
    assert run_confine.is_built(adopted_root)
    assert result["route"] == "flattened" and "behind the shield" in result["note"]
    assert "Errno" not in result["note"]
    assert _imported(name) == [] and _imported(better) == []
    adopted = registry.resolve(project, f"{better}/made")[1]
    assert getattr(adopted, shielded_package.ROOT_ATTRIBUTE, None) == str(adopted_root)
    winner = adopt_module.best(runs)
    assert adopted().state_dict()["knobs"]["guess"]["value"] == winner["state"]["knobs"]["guess"]["value"]
    assert result["score"] >= 0.25
    # A run of the adopted mode pins the searched package's ops (the adopted package
    # names them) by their file, without importing them here.
    pinned = recovery.configuration_fingerprints(tmp_path / "prepared", f"{better}/made", project)
    assert pinned[str((root / "ops.py").resolve())] == hashlib.sha256((root / "ops.py").read_bytes()).hexdigest()
    assert _imported(name) == [] and _imported(better) == []
    # The adopted mode runs where the searched one does, and is searched as it was.
    again = tmp_path / "again"
    code = _optimize(project, f"{better}/made", again)
    said = capsys.readouterr()
    assert code == 0, said.err[-2000:]
    assert json.loads(said.out[said.out.index("{"):])["seed_score"] == result["score"]
    for package in (name, better):
        assert f"loads {package}'s own code" in said.err
    assert {json.loads(path.read_text())["shielded"] for path in again.rglob("where.json")} == {"1"}


def test_a_hand_written_packages_winner_is_adopted_without_a_record(project, made, tmp_path, capsys):
    """Only a copy of code a model wrote is walled off: the winner of a package a person
    put there is adopted as before, with no record of its own."""
    name, root, names = made
    (root / registry.ORIGIN).unlink()
    runs = tmp_path / "opt"
    assert _optimize(project, f"{name}/made", runs, "--epochs", "2") == 0
    capsys.readouterr()
    better = f"{name}_better"
    names.append(better)
    result = adopt_module.adopt(runs, as_name=better, project=project)
    adopted_root = registry.workspace_root(project) / better
    assert not (adopted_root / registry.ORIGIN).exists()
    assert result["route"] == "minimal"


def test_an_adopted_package_that_cannot_be_loaded_does_not_keep_its_name(project, made, tmp_path,
                                                                        monkeypatch, capsys):
    """Adopting never overwrites, so a package left behind by a failed load would make
    its name unusable: the folder is removed and the failure is raised.

    Mutation: load outside the cleanup → the folder stays."""
    name, root, names = made
    runs = tmp_path / "opt"
    assert _optimize(project, f"{name}/made", runs) == 0
    better = f"{name}_better"
    names.append(better)
    real = registry.load

    def load(wanted: str, *args: Any, **kwargs: Any) -> Any:
        if wanted == better:
            raise registry.PackageError(f"cannot import package {better!r}")
        return real(wanted, *args, **kwargs)

    monkeypatch.setattr(registry, "load", load)
    with pytest.raises(registry.PackageError):
        adopt_module.adopt(runs, as_name=better, project=project)
    assert not (registry.workspace_root(project) / better).exists()


@pytest.mark.parametrize("where", ["settling the profile", "setting up the loop"])
def test_a_fault_before_the_search_is_one_sentence_not_a_traceback(project, made, tmp_path,
                                                                   monkeypatch, capsys, where):
    """Whatever else fails before the first candidate runs is said in one sentence that
    names the failure and where it was raised, with the exit status a crash had; a
    refusal the loop words itself keeps its own text and status.

    Mutation: drop the catch → the exception leaves ``main``."""
    name, root, _ = made

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("something nobody expected")

    with monkeypatch.context() as patch:
        if where == "settling the profile":
            patch.setattr(profiles, "resolve", broken)
        else:
            patch.setattr(shielded_package, "in_process", broken)
        code = _optimize(project, f"{name}/made", tmp_path / "opt")
    said = capsys.readouterr()
    assert code == 1
    lines = [line for line in said.err.splitlines() if "could not start" in line]
    assert len(lines) == 1, said.err
    assert lines[0].startswith(f"refactory: optimize could not start on {name}/made: "
                               "TypeError: something nobody expected (at test_optimize_built_package.py:")
    assert "Traceback" not in said.err and said.out.strip() == ""
    assert not (tmp_path / "opt" / "journal.jsonl").exists()
    # A refusal with its own words is not reworded.
    assert loop_module.main(["no_such_package/mode", "--project", str(project),
                             "--runs-root", str(tmp_path / "none"), "--evaluator", "walker",
                             "--optimizer", "random"]) == 2
    assert "could not start" not in capsys.readouterr().err
