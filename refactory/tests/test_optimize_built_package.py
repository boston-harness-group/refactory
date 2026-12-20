"""The outer loop on a package a model wrote: optimize starts, adopt keeps the wall.

A package create built loads behind the shield (`shielded_package`), so what the
registry hands out for its mode is a stand-in class that no module here defines.
``refactory optimize`` settles its profile before the loop swaps the real class in, and
that step asked ``inspect`` for the stand-in's file. These tests run the whole command
on such a package (a scored mode over a Task-bound data node, the shape create writes),
then adopt the winner and search the adopted mode again.

The loop runs a mode's code, its score and its Task in its own process, which nothing
shields, so by default it refuses such a package; it goes on only with the person's
opt-out (``REFACTORY_WORKSPACE_SANDBOX=unconfined``). The package here leaves a marker
wherever its code runs outside the shield, so a test sees whether any did.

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
#: Each place the package's own code runs outside the shield (the module's top level,
#: score(), the Task's verify) adds a line to the file ``MADE_MARKER`` names.
_MODE = '''\
import os

from refactory_dsh import nn
{extra}

def _mark(place):
    if os.environ.get("REFACTORY_SHIELDED") != "1" and os.environ.get("MADE_MARKER"):
        with open(os.environ["MADE_MARKER"], "a") as handle:
            handle.write(f"{name}:{{place}}\\n")


_mark("top")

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
        _mark("score")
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
        from .mode import _mark

        _mark("verify")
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


def _write(project: Path, name: str, *, extra: str = "", origin: dict[str, Any] | None = CONFINED) -> Path:
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    for file, text in FILES.items():
        (root / file).write_text(text.replace("{extra}", extra).replace("{name}", name)
                                 .replace("{{", "{").replace("}}", "}"))
    if origin is not None:
        (root / registry.ORIGIN).write_text(json.dumps(origin))
    return root


def _forget(names: list[str]) -> None:
    """As a new command finds it: nothing of these packages imported or admitted here."""
    for used in names:
        shielded_package._in_process.discard(used)
        for module in [m for m in sys.modules if m.startswith(f"refactory_packages.{used}")]:
            sys.modules.pop(module, None)


@pytest.fixture
def marker(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "ran-outside-the-shield"
    monkeypatch.setenv("MADE_MARKER", str(path))
    return path


@pytest.fixture
def made(project, marker) -> Any:
    """A package create built, not yet loaded; what this process imported of it is
    forgotten afterwards."""
    name = f"made_{uuid.uuid4().hex[:8]}"
    names = [name]
    yield name, _write(project, name), names
    _forget(names)


def _optimize(project: Path, mode: str, root: Path, *extra: str, opt_out: bool = False) -> int:
    """``refactory optimize`` as a new command: by default, or with the person's opt-out."""
    with pytest.MonkeyPatch.context() as patch:
        if opt_out:
            patch.setenv(*workspace.UNCONFINED_OPT_IN)
        return loop_module.main([mode, "--project", str(project), "--runs-root", str(root),
                                 "--evaluator", "walker", "--optimizer", "random",
                                 "--preset", "knob_only", "--epochs", "1", "--batch-size", "2",
                                 "--seed", "3", *extra])


def _imported(name: str) -> list[str]:
    return [module for module in sys.modules if module.startswith(f"refactory_packages.{name}")]


def _ran(marker: Path) -> set[str]:
    return set(marker.read_text().split()) if marker.exists() else set()


def test_a_built_modes_profile_is_settled_from_its_folder_without_importing_it(project, made, marker):
    """The profile's record of the code a search would run on is read from the package's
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
    assert _imported(name) == [] and _ran(marker) == set()
    # A module of the package that is a folder, and one that is not there.
    (root / "deep").mkdir()
    (root / "deep" / "__init__.py").write_text("")
    assert shielded_package.module_file(f"refactory_packages.{name}.deep") == root / "deep" / "__init__.py"
    assert shielded_package.module_file(f"refactory_packages.{name}") == root / "__init__.py"
    assert shielded_package.module_file(f"refactory_packages.{name}.missing") is None
    # Any other module is the caller's to import, as before.
    assert shielded_package.module_file("refactory_packages.counting_pack.ops") is None
    assert shielded_package.module_file("json") is None


def test_optimize_refuses_a_built_package_unless_the_person_opted_out(project, made, marker,
                                                                      tmp_path, capsys):
    """The loop would run the package's mode, score and Task in its own process, where
    they read what the person can read. By default the command says so and runs none of
    it (no marker, no run folder); the same holds for a library caller's `Loop`. With the
    opt-out it searches, and the package's record is what it was: not promoted.

    Mutation: do not refuse (go on to load the real class here, as the loop did) → the
    marker is written without the opt-out."""
    name, root, names = made
    runs = tmp_path / "opt"
    code = _optimize(project, f"{name}/made", runs)
    said = capsys.readouterr()
    assert code == 2
    assert said.err.strip() == f"refactory: {shielded_package.OUTER_LOOP_REFUSAL}"
    assert shielded_package.OUTER_LOOP_REFUSAL == (
        "optimize runs this package's code (its mode, score and Task) in its own process, "
        "outside the sandbox, with access to your keys. Review the package, then rerun with "
        "REFACTORY_WORKSPACE_SANDBOX=unconfined to proceed.")
    assert said.out.strip() == "" and "Traceback" not in said.err
    assert _ran(marker) == set() and _imported(name) == [] and not runs.exists()
    from refactory_dsh.loop import Loop, LoopConfig, LoopError

    with pytest.raises(LoopError, match="outside the sandbox"):
        Loop(f"{name}/made", LoopConfig(runs_root=str(runs), evaluator="walker", optimizer="random"),
             project=project)
    assert _ran(marker) == set() and _imported(name) == [] and not runs.exists()

    code = _optimize(project, f"{name}/made", runs, opt_out=True)
    said = capsys.readouterr()
    assert code == 0, said.err[-2000:]
    report = json.loads(said.out[said.out.index("{"):])
    assert report["exit_ok"] and report["error"] is None
    assert report["seed_score"] == 0.25 and report["best_score"] >= report["seed_score"]
    assert {f"{name}:top", f"{name}:score", f"{name}:verify"} <= _ran(marker)
    # The last words say how it ended and what to do next, and the report opens with them.
    # Seed and best on one split: under the validation gate both are val scores.
    split, started = (("val ", report["seed_val"]) if "seed_val" in report else ("", 0.25))
    ending = (f"Best {split}score {report['best_score']} (started at {started}) after "
              f"{report['evaluations']} evaluations. Report: {runs / 'report.md'}.")
    keep = f" To keep it: refactory adopt --run {runs} --as <new-name>"
    nothing = " The best is the mode as it was, so there is nothing to adopt."
    last = ending + (keep if report["best_score"] > 0.25 else nothing)
    assert said.err.rstrip().splitlines()[-1] == last
    assert (runs / "report.md").read_text().splitlines()[2] == last
    # The package declares no INPUTS, and the opt-out is on: each said once for the
    # search, not once per inner run.
    assert said.err.count("declares no INPUTS") == 1
    assert said.err.count("account's full access") == 1
    assert json.loads((root / registry.ORIGIN).read_text()) == CONFINED
    assert run_confine.is_built(root)


def test_the_winner_of_a_built_package_is_adopted_behind_the_same_wall(project, made, marker,
                                                                      tmp_path, capsys):
    """Adopting the winner of a search on a built package writes a package that is
    confined too (it subclasses the searched mode and runs its ops), loads as a stand-in
    and builds the winner. Searching the adopted mode is refused like the searched one;
    with the opt-out, the loop's process imports it and the package its record says it
    was adopted from.

    Mutation: write no record for the adopted package → it is imported in this process,
    where importing the built package it subclasses is refused. Or look the searched
    package's ops up through the import system → the run's start is refused there."""
    name, root, names = made
    runs = tmp_path / "opt"
    assert _optimize(project, f"{name}/made", runs, "--epochs", "2", opt_out=True) == 0
    capsys.readouterr()
    _forget(names)
    marker.unlink()
    better = f"{name}_better"
    names.append(better)
    result = adopt_module.adopt(runs, as_name=better, project=project)
    adopted_root = registry.workspace_root(project) / better
    recorded = json.loads((adopted_root / registry.ORIGIN).read_text())
    assert recorded["confined"] is True and recorded["source_package"] == name
    assert run_confine.is_built(adopted_root)
    assert result["route"] == "flattened" and "behind the shield" in result["note"]
    assert "Errno" not in result["note"]
    adopted = registry.resolve(project, f"{better}/made")[1]
    assert getattr(adopted, shielded_package.ROOT_ATTRIBUTE, None) == str(adopted_root)
    winner = adopt_module.best(runs)
    assert adopted().state_dict()["knobs"]["guess"]["value"] == winner["state"]["knobs"]["guess"]["value"]
    assert result["score"] >= 0.25
    # A run of the adopted mode pins the searched package's ops (the adopted package
    # names them) by their file, without importing them here.
    pinned = recovery.configuration_fingerprints(tmp_path / "prepared", f"{better}/made", project)
    assert pinned[str((root / "ops.py").resolve())] == hashlib.sha256((root / "ops.py").read_bytes()).hexdigest()
    assert _imported(name) == [] and _imported(better) == [] and _ran(marker) == set()
    # Searching the adopted copy: refused by default, as the package it came from is.
    again = tmp_path / "again"
    assert _optimize(project, f"{better}/made", again) == 2
    assert shielded_package.OUTER_LOOP_REFUSAL in capsys.readouterr().err
    assert _ran(marker) == set() and _imported(name) == [] and not again.exists()
    code = _optimize(project, f"{better}/made", again, opt_out=True)
    said = capsys.readouterr()
    assert code == 0, said.err[-2000:]
    assert json.loads(said.out[said.out.index("{"):])["seed_score"] == result["score"]
    assert "there is nothing to adopt" in said.err.rstrip().splitlines()[-1] or \
        "To keep it: refactory adopt --run" in said.err.rstrip().splitlines()[-1]
    assert f"{name}:top" in _ran(marker)


def test_a_search_imports_no_model_written_package_it_was_not_adopted_from(project, made, marker,
                                                                          tmp_path, capsys):
    """With the opt-out, the loop's process imports the searched package and the ones its
    record names as its source, and no other package a model wrote: a searched mode that
    imports an unrelated built package is refused there, and that package's code is not
    run. A package a person wrote is imported as ever.

    Mutation: admit whatever the searched code imports → the unrelated package's marker
    is written and the search runs. Or keep the limit for the life of the process → a
    later load of an unrelated built package in the same process is refused."""
    name, root, names = made
    other, reader, plain = f"{name}_other", f"{name}_reader", f"{name}_plain"
    names += [other, reader, plain]
    _write(project, other)
    _write(project, plain, origin=None)
    _write(project, reader, extra=f"import refactory_packages.{plain}.mode\n"
                                  f"import refactory_packages.{other}.mode\n")
    runs = tmp_path / "opt"
    code = _optimize(project, f"{reader}/made", runs, opt_out=True)
    said = capsys.readouterr()
    assert code == 2, said.out[-500:]
    assert f"refactory_packages.{other}" in said.err and "was not adopted from" in said.err
    assert "Traceback" not in said.err
    ran = _ran(marker)
    assert f"{plain}:top" in ran, "a hand-written package was refused too"
    assert not [line for line in ran if line.startswith(f"{other}:")]
    assert not (runs / "journal.jsonl").exists()
    # The limit lasts as long as the search: once the command has ended, and after a
    # loop that was set up and never run, this process imports a model-written package
    # as it always did under the opt-out (another verb in the same process, a later test).
    assert shielded_package._searches == []
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(*workspace.UNCONFINED_OPT_IN)
        assert _optimize(project, f"{name}/made", tmp_path / "first", opt_out=True) == 0
        from refactory_dsh.loop import Loop, LoopConfig

        Loop(f"{name}/made", LoopConfig(runs_root=str(tmp_path / "unrun"), evaluator="walker",
                                        optimizer="random"), project=project)
        assert shielded_package._searches == []
        marker.unlink()
        registry.resolve(project, f"{reader}/made")
    assert f"{other}:top" in _ran(marker)


def test_the_winner_of_a_package_still_being_built_is_adopted_confined(tmp_path, monkeypatch, project,
                                                                      marker, capsys):
    """Create's view of a package it is building has no record yet and is model-written
    all the same (`shielded_package._under_construction`): searching it is refused by
    default, and a copy adopted from it is marked confined.

    Mutation: decide by the record alone (`run_confine.is_built`) → the adopted copy has
    no record and loads in this process."""
    run = tmp_path / "create-run"
    (run / ".refactory").mkdir(parents=True)
    (run / ".refactory" / "run-config.json").write_text("{}")
    view = run / "accept" / "a1"
    view.mkdir(parents=True)
    monkeypatch.setenv("REFACTORY_PROJECT", str(view))
    monkeypatch.chdir(view)
    name = f"made_{uuid.uuid4().hex[:8]}"
    names = [name, f"{name}_better"]
    try:
        root = _write(view, name, origin=None)
        assert shielded_package.model_wrote(root) and not run_confine.is_built(root)
        runs = tmp_path / "opt"
        assert _optimize(view, f"{name}/made", runs) == 2
        assert _ran(marker) == set()
        assert _optimize(view, f"{name}/made", runs, opt_out=True) == 0
        _forget(names)
        adopt_module.adopt(runs, as_name=names[1], project=view)
        adopted_root = registry.workspace_root(view) / names[1]
        assert json.loads((adopted_root / registry.ORIGIN).read_text())["confined"] is True
        assert run_confine.is_built(adopted_root)
        assert _imported(names[1]) == []
    finally:
        _forget(names)


def test_a_hand_written_packages_winner_is_adopted_without_a_record(project, made, tmp_path, capsys):
    """Only code a model wrote is walled off: a package a person put there is searched
    without the opt-out, and its winner is adopted as before, with no record of its own."""
    name, root, names = made
    (root / registry.ORIGIN).unlink()
    runs = tmp_path / "opt"
    assert _optimize(project, f"{name}/made", runs, "--epochs", "2") == 0
    capsys.readouterr()
    assert shielded_package._searches == []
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
    assert _optimize(project, f"{name}/made", runs, opt_out=True) == 0
    _forget(names)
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
    from refactory_dsh import strategies

    name, root, _ = made
    (root / registry.ORIGIN).unlink()

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("something nobody expected")

    with monkeypatch.context() as patch:
        if where == "settling the profile":
            patch.setattr(profiles, "resolve", broken)
        else:
            patch.setattr(strategies, "create", broken)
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


# ── from a trusted project folder, as a person stands in it ───────────────────

@pytest.fixture
def trusted(tmp_path, monkeypatch, marker, graph_profile_home) -> Any:
    """A project the person trusts and stands in (a folder inside it), with no
    ``REFACTORY_PROJECT``: what `refactory list` and `refactory run` find by themselves.
    The package there is one a person wrote; the graph runtime is the real one."""
    from refactory_dsh.trust import trust

    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    project = tmp_path / "trusted"
    project.mkdir()
    trust(project)
    name = f"made_{uuid.uuid4().hex[:8]}"
    names = [name]
    _write(project, name, origin=None)
    (project / "notes").mkdir()
    monkeypatch.chdir(project / "notes")
    yield project, name, names
    _forget(names)


def test_optimize_and_adopt_find_the_trusted_project_you_stand_in(trusted, capfd):
    """`refactory optimize --evaluator dsh` and `refactory adopt`, typed in a trusted
    project's folder with no --project and no ``REFACTORY_PROJECT``: each candidate's run
    on the graph runtime finds the package there (its node commands run in the run's
    folder, so the project is stated to them), the ending's command works as printed, and
    adopt writes into that project and says how it went in one line.

    Mutation: do not state the project to the candidates' runs → every candidate fails
    (no module named the package) and there is no best score. Or let adopt keep the
    checkout as its project → "there is no package … here"."""
    from refactory_dsh import cli

    project, name, names = trusted
    assert "REFACTORY_PROJECT" not in os.environ
    code = cli.main(["optimize", f"{name}/made", "--evaluator", "dsh", "--optimizer", "random",
                     "--preset", "knob_only", "--epochs", "1", "--batch-size", "2", "--seed", "3",
                     "--runs-root", "search"])
    said = capfd.readouterr()
    assert code == 0, said.err[-3000:]
    report = json.loads(said.out[said.out.index("{"):])
    assert report["evaluator"] == "dsh" and report["seed_score"] == 0.25
    assert report["best_score"] is not None and report["best_score"] > 0.25, said.err[-3000:]
    assert "REFACTORY_PROJECT" not in os.environ, "the command left its project behind"
    ending = said.err.rstrip().splitlines()[-1]
    runs = (project / "notes" / "search").resolve()
    keep = f"To keep it: refactory adopt --run {runs} --as <new-name>"
    assert ending.endswith(keep), ending
    # The printed command, as printed (with a name), from the same folder.
    better = f"{name}_better"
    names.append(better)
    printed = keep.split("To keep it: refactory ", 1)[1].replace("<new-name>", better).split()
    code = cli.main(printed)
    said = capfd.readouterr()
    assert code == 0, said.err[-3000:]
    adopted = json.loads(said.out[said.out.index("{"):])
    assert adopted["package"] == better and adopted["adopted_from"] == f"{name}/made"
    assert Path(adopted["package_root"]) == registry.workspace_root(project).resolve() / better
    assert said.err.rstrip().splitlines()[-1] == (
        f"Adopted as {better}: score {report['best_score']} vs 0.25. "
        f"Run it: refactory run {better}/made")
