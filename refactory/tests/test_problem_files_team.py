"""A pack generated from a problem file, searched by the team strategy and adopted:
``refactory optimize <generated>/<mode> --strategy team`` with a scripted model, end to end
on the walker, on Swarm's job_shop benchmark (its seed leaves headroom), then ``refactory
adopt`` of the winner.

The Task's parts manifest gives the run its val and test parts; a build session's folder
holds the ``program`` knob's file and, read only under ``workdir.TASK_FILES``, the
problem's FILES (the Task's ``build_files``); the scripted build writes a better program
(Swarm's ``OBVIOUS`` dispatching rule), which val accepts and test audits. Adopting the
winner writes its program back into the generated mode's code (``writeback.write_back``):
the adopted package's ``mode.py`` holds it as the knob's default, loads, and grades as the
winner did. No model calls, no network.
"""

from __future__ import annotations

import contextlib
import io
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from problem_files_support import sealed  # noqa: F401  (a fixture)
from refactory_dsh import cli, registry
from refactory_dsh import model as model_module
from refactory_dsh import task as task_module
from refactory_dsh.evaluators import WalkerEvaluator
from refactory_dsh.strategy_trace import current_call_key
from refactory_packages import problem_files
from refactory_packages.problem_files.problem_file import ProblemFile
from refactory_packages.team import workdir
from refactory_packages.team.loop import TRACE
from refactory_packages.team.problem import task_files
from test_problem_files_job_shop import OBVIOUS, OBVIOUS_SCORES, SEED_SCORES

BENCHMARKS = Path(problem_files.__file__).parent / "benchmarks"
JOB_SHOP, VM_SORT = BENCHMARKS / "job_shop.py", BENCHMARKS / "vm_sort.py"
REPLIES = {
    "research": {"notes": [{"title": "Rules", "body": "A dispatching rule beats FIFO."}]},
    "strategize": {"title": "Dispatch", "approach": "Schedule by most work remaining.",
                   "rationale": "Long jobs first.", "differs_from": "None yet."},
    "review": {"diagnosis": "A greedy rule.", "keep": "Feasibility.",
               "next_steps": ["Try tabu search."]},
}


class Team:
    """A scripted team: each stage's reply, and each build session writing ``program``
    as ``program.py``; what each build's folder held when it started is kept."""

    def __init__(self, program: str) -> None:
        self.program = program
        self.folders: list[dict[str, tuple[bytes, int]]] = []

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        stage = current_call_key()[0]
        if stage != "build":
            return json.dumps(REPLIES[stage])
        folder = Path(session["cwd"])
        self.folders.append({path.relative_to(folder).as_posix():
                             (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
                             for path in folder.rglob("*") if path.is_file()})
        (folder / "program.py").write_text(self.program)
        return "wrote a dispatching rule"


def _cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


@pytest.fixture(scope="module")
def searched(tmp_path_factory, sealed) -> dict[str, Any]:
    """A team search of the generated job_shop pack, a seed and one build: the project,
    the run's root, its decisions and the scripted team."""
    tmp = tmp_path_factory.mktemp("team-job-shop")
    project = tmp / "project"
    packages = project / ".factory" / "packages"
    packages.mkdir(parents=True)
    problem_files.generate_pack(JOB_SHOP, packages, name="pf_team_job_shop")
    team = Team(OBVIOUS)

    class Client:
        def __new__(cls, **_kwargs: Any) -> Team:
            return team

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_module, "DshModelClient", Client)
        code, out, err = _cli("optimize", "pf_team_job_shop/job_shop", "--strategy", "team",
                              "--evaluator", "walker", "--optimizer", "random",
                              "--max-evaluations", "2", "--seed", "1",
                              "--project", str(project), "--runs-root", str(tmp / "run"))
    assert code == 0, err
    root = tmp / "run"
    decisions = [entry for entry in map(json.loads, (root / TRACE).read_text().splitlines())
                 if entry["type"] == "decision"]
    return {"project": project, "root": root, "decisions": decisions, "team": team,
            "out": out}


def test_the_team_searches_an_imported_benchmark_end_to_end(searched):
    decisions, root = searched["decisions"], searched["root"]
    assert [d["step_type"] for d in decisions] == [
        "start", "seed", "research", "strategize", "strategize", "judged", "stop",
        "final_selection_eval", "test_eval", "test_eval", "test_eval"]
    seed, judged, stop = decisions[1], decisions[5], decisions[6]
    assert stop["reason"] == "evaluations"
    assert [d.get("action") for d in decisions[7:]] == [
        "reused", "baseline_test", "best_test", "final_test_reused"]
    assert seed["val"] == SEED_SCORES["validate"]
    assert judged["val"] == OBVIOUS_SCORES["validate"]
    assert judged["accepted"] is True and judged["parents"] == [seed["candidate"]]
    report = json.loads((root / "report.json").read_text())
    assert report["best"]["id"] == judged["child"]
    team = report["strategy_report"]
    assert (team["test_eval"], team["baseline_test"], team["best_test"]) == (
        "done", SEED_SCORES["test"], OBVIOUS_SCORES["test"])
    assert json.loads(searched["out"])["exit_ok"] is True
    # The build's folder: the knob's file, and the problem's FILES read only beside it.
    (folder,) = searched["team"].folders
    problem = ProblemFile(JOB_SHOP)
    for name, text in problem.files.items():
        assert folder[f"{workdir.TASK_FILES}/{name}"] == (text.encode(), 0o444)
    assert folder["program.py"][0].decode() == problem.seed


def test_the_adopted_winner_is_written_back_into_the_generated_modes_code(searched):
    project, root = searched["project"], searched["root"]
    code, out, err = _cli("adopt", "--run", str(root), "--as", "pf_job_shop_adopted",
                          "--project", str(project))
    assert code == 0, err
    result = json.loads(out)
    assert result["route"] == "minimal", result.get("note")
    assert result["writeback"]["changes"] == [{"description": "set knob 'program'",
                                               "tier": 1}]
    # The code holds the winner's program as the knob's default, and loads.
    source = (project / ".factory" / "packages" / "pf_job_shop_adopted" / "mode.py").read_text()
    assert repr(OBVIOUS) in source
    mode = registry.load("pf_job_shop_adopted", project).modes[0]()
    assert mode.state_dict()["knobs"]["program"]["value"] == OBVIOUS
    # It grades as the winner did, on the generated pack's own Task.
    task = task_module.load_task(mode.build().nodes["data"].task_ref, project)
    workdir_ = root.parent / "adopted-val"
    workdir_.mkdir()
    manifest = task.parts_manifest()
    task_module.make_manifest(workdir_, train_ids=manifest["train"], val_ids=manifest["val"],
                              test_ids=manifest["test"])
    task_module.write_subset(workdir_, "val", 0.0)
    graded = WalkerEvaluator(model=None, project=project).evaluate(mode, mode.state_dict(),
                                                                   workdir_)
    assert graded.score == OBVIOUS_SCORES["validate"]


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
