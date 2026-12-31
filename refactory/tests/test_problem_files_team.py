"""A pack generated from a problem file, searched by the team strategy: ``refactory optimize
<generated>/<mode> --strategy team`` with a scripted model, end to end on the walker.

The Task's parts manifest gives the run its val part, which the team's gate needs; a build
session's folder holds the ``program`` knob's file and, read only under
``workdir.TASK_FILES``, the problem's FILES (the Task's ``build_files``); the child the
build makes is graded and judged. No model calls, no network.
"""

from __future__ import annotations

import contextlib
import io
import json
import stat
from pathlib import Path
from typing import Any

from problem_files_support import sealed  # noqa: F401  (a fixture)
from refactory_dsh import cli, registry
from refactory_dsh import model as model_module
from refactory_dsh.strategy_trace import current_call_key
from refactory_packages import problem_files
from refactory_packages.problem_files.problem_file import ProblemFile
from refactory_packages.team import workdir
from refactory_packages.team.loop import TRACE
from refactory_packages.team.problem import task_files

VM_SORT = Path(problem_files.__file__).parent / "benchmarks" / "vm_sort.py"
REPLIES = {
    "research": {"notes": [{"title": "Cost", "body": "Insertion sort is quadratic."}]},
    "strategize": {"title": "Fewer moves", "approach": "Sort with fewer instructions.",
                   "rationale": "Cost is instructions.", "differs_from": "None yet."},
    "review": {"diagnosis": "Still insertion sort.", "keep": "Correctness.",
               "next_steps": ["Try a merge."]},
}


class Team:
    """A scripted team: each stage's reply, and each build session appending a comment to
    ``program.py``; what each build's folder held when it started is kept."""

    def __init__(self) -> None:
        self.folders: list[dict[str, tuple[bytes, int]]] = []

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        stage = current_call_key()[0]
        if stage != "build":
            return json.dumps(REPLIES[stage])
        folder = Path(session["cwd"])
        self.folders.append({path.relative_to(folder).as_posix():
                             (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
                             for path in folder.rglob("*") if path.is_file()})
        program = folder / "program.py"
        program.write_text(program.read_text() + "# a scripted build\n")
        return "appended a comment"


def test_optimize_a_generated_pack_with_the_team_reaches_a_judged_child(tmp_path, monkeypatch,
                                                                        sealed):
    project = tmp_path / "project"
    packages = project / ".factory" / "packages"
    packages.mkdir(parents=True)
    problem_files.generate_pack(VM_SORT, packages, name="pf_team_vm_sort")
    team = Team()

    class Client:
        def __new__(cls, **_kwargs: Any) -> Team:
            return team

    monkeypatch.setattr(model_module, "DshModelClient", Client)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["optimize", "pf_team_vm_sort/vm_sort", "--strategy", "team",
                         "--evaluator", "walker", "--optimizer", "random",
                         "--max-evaluations", "2", "--seed", "1", "--project", str(project),
                         "--runs-root", str(tmp_path / "run")])
    assert code == 0, err.getvalue()
    root = tmp_path / "run"
    decisions = [entry for entry in map(json.loads, (root / TRACE).read_text().splitlines())
                 if entry["type"] == "decision"]
    steps = [d["step_type"] for d in decisions]
    assert steps[:2] == ["start", "seed"] and "judged" in steps
    seed, judged = decisions[1], next(d for d in decisions if d["step_type"] == "judged")
    assert seed["val"] == 1.0 and judged["val"] == 1.0 and judged["accepted"] is False
    # The build's folder: the knob's file, and the problem's FILES read only beside it.
    (folder,) = team.folders
    vm = ProblemFile(VM_SORT).files["vm.py"]
    assert folder[f"{workdir.TASK_FILES}/vm.py"] == (vm.encode(), 0o444)
    assert folder["program.py"][0].decode() == ProblemFile(VM_SORT).seed


def test_a_build_is_given_the_problems_files_and_a_task_without_build_files_none(tmp_path):
    packages = tmp_path / "project" / ".factory" / "packages"
    packages.mkdir(parents=True)
    problem_files.generate_pack(VM_SORT, packages, name="pf_files_vm_sort")
    mode = registry.load("pf_files_vm_sort", tmp_path / "project").modes[0]()
    vm = ProblemFile(VM_SORT).files["vm.py"]
    assert task_files(mode.state_dict()) == {"vm.py": vm.encode()}
    plain = "refactory_packages.game24.tasks:Game24Task"
    other = {"graph": {"nodes": {"data": {"kind": "data", "task_ref": plain},
                                 "card": {"kind": "data", "task_ref": "rules/task.toml"},
                                 "gone": {"kind": "data", "task_ref": "nowhere_at_all:Task"}}}}
    assert task_files(other) == {} and task_files({}) == {}
