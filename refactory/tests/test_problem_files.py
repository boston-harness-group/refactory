"""Problem files as packs (`refactory_packages/problem_files`): the adapter.

A Swarm Refactory problem file is generated into a pack (``generate_pack``) and graded
through the walker, the evaluation path ``refactory optimize`` takes for the seed, on each
part the Task's manifest names. Each grader return form is read as Swarm's
``custom._result`` reads it; an invalid result scores 0 with its reason as feedback; a
``score`` problem's ``main()`` runs sealed with the problem's FILES beside it, within
TIMEOUT_S; a problem file without a SEED starts from a stub that scores 0; without
``validate`` val is graded as train is, without ``test`` there is no test part. Swarm's own
two benchmarks grade their seeds here to the score Swarm gives them. No model calls, no
network.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from problem_files_support import JOB_SHOP, VM_SORT, sealed  # noqa: F401  (sealed: a fixture)
from refactory_dsh import nn, registry
from refactory_dsh import task as task_module
from refactory_dsh.evaluators import WalkerEvaluator
from refactory_packages import problem_files
from refactory_packages.problem_files import problem_file
from refactory_packages.problem_files.problem_file import Graded, ProblemFileError

#: Swarm's benchmark problem files: job_shop is bundled with the pack, vm_sort a test fixture.
BENCHMARKS = {"job_shop": JOB_SHOP, "vm_sort": VM_SORT}


def _problem(tmp_path: Path, text: str, stem: str = "toy") -> Path:
    path = tmp_path / f"{stem}.py"
    path.write_text(textwrap.dedent(text))
    return path


def _generate(tmp_path: Path, text: str, name: str) -> tuple[Path, Path]:
    """The project, and the pack ``name`` generated into it from the problem ``text``."""
    project = tmp_path / "project"
    packages = project / ".factory" / "packages"
    packages.mkdir(parents=True, exist_ok=True)
    folder = problem_files.generate_pack(_problem(tmp_path, text), packages, name=name)
    return project, folder


def _mode(project: Path, name: str) -> nn.Mode:
    package = registry.load(name, project)
    return package.modes[0]()


def _grade(project: Path, name: str, part: str, *, program: str | None = None,
           root: Path | None = None) -> nn.RunResult:
    """The pack's mode on ``part`` through the walker, as the loop runs a candidate: the
    Task's parts manifest and the part beside the run; ``program`` replaces the seed."""
    mode = _mode(project, name)
    task = task_module.load_task(mode.build().nodes["data"].task_ref, project)
    manifest = task.parts_manifest()
    state = mode.state_dict()
    if program is not None:
        state["knobs"]["program"]["value"] = program
        mode.load_state_dict(state)
    workdir = (root or project.parent / "runs") / f"{name}-{part}"
    workdir.mkdir(parents=True)
    task_module.make_manifest(workdir, train_ids=manifest["train"], val_ids=manifest.get("val"),
                              test_ids=manifest.get("test"))
    task_module.write_subset(workdir, part, 0.0)
    return WalkerEvaluator(model=None, project=project).evaluate(mode, mode.state_dict(), workdir)


def _record(result: nn.RunResult) -> dict:
    (record,) = result.item_records
    return record


SCORE_PROBLEM = '''
    BRIEF = "Return the number in data.txt as x."
    TIMEOUT_S = 5
    FILES = {"data.txt": "7"}
    SEED = """
    def main():
        return {"x": int(open("data.txt").read())}
    """
    def score(output):
        if "x" not in output:
            return None, "main() must return x"
        return output["x"], f"x was {output['x']}"
'''


# ── each return form, as Swarm reads it ────────────────────────────────────


async def _async_grader(program):
    await asyncio.sleep(0)
    return 2.5, "async"


@pytest.mark.parametrize("returned,graded", [
    (3, Graded(3.0, True, "score 3")),
    (0.25, Graded(0.25, True, "score 0.25")),
    ((4, "four"), Graded(4.0, True, "four")),
    ((0, ""), Graded(0.0, True, "score 0")),
    (None, Graded(0.0, False, "invalid (the grader returned None)")),
    ((None, "no schedule"), Graded(0.0, False, "no schedule")),
    ((None, ""), Graded(0.0, False, "invalid")),
    (float("nan"), Graded(0.0, False, "invalid score nan.")),
    ((float("inf"), "big"), Graded(0.0, False, "invalid score inf. big")),
])
def test_each_return_form_of_a_grader_is_read_as_swarm_reads_it(returned, graded):
    assert problem_file.call(lambda program: returned, "x") == graded


def test_a_raise_or_a_non_number_is_invalid_with_its_reason_and_async_graders_are_awaited():
    def raises(program):
        raise KeyError("x")

    assert problem_file.call(raises, "p") == Graded(0.0, False, "grader error: KeyError: 'x'")
    odd = problem_file.call(lambda p: "high", "p")
    assert not odd.valid and odd.feedback.startswith("grader error: ValueError")
    three = problem_file.call(lambda p: (1, 2, 3), "p")
    assert not three.valid and "3-tuple" in three.feedback
    assert problem_file.call(_async_grader, "p") == Graded(2.5, True, "async")

    async def inside_a_loop():
        return problem_file.call(_async_grader, "p")

    assert asyncio.run(inside_a_loop()) == Graded(2.5, True, "async")


# ── the generated pack ─────────────────────────────────────────────────────


def test_the_generated_pack_has_a_program_knob_a_valid_graph_and_its_parts(tmp_path):
    project, folder = _generate(tmp_path, SCORE_PROBLEM, "pf_shape")
    assert sorted(p.name for p in folder.iterdir()) == [
        "README.md", "__init__.py", "mode.py", "problem.py", "tasks.py"]
    assert (folder / "problem.py").read_text() == (tmp_path / "toy.py").read_text()
    mode = _mode(project, "pf_shape")
    assert mode.name == "toy"
    knob = mode.state_dict()["knobs"]["program"]
    assert knob["spec"]["kind"] == "code" and "return {\"x\"" in knob["value"]
    assert knob["spec"]["description"].startswith("# Problem: toy\n\nReturn the number")
    assert "## Artifact contract" in knob["spec"]["description"]
    state = mode.state_dict()
    assert nn.validate_state(state, invariants=mode.invariants(), resolve_calls=True) == []
    graph = mode.build()
    assert sorted(graph.nodes) == ["data", "finish", "place", "run"]
    assert graph.nodes["run"].reads == ("current_item.json", "program.py", "data.txt")
    assert graph.nodes["data"].task_ref == "refactory_packages.pf_shape.tasks:Problem"
    task = task_module.load_task(graph.nodes["data"].task_ref, project)
    assert task.parts_manifest() == {"train": ["train"], "val": ["val"]}
    assert type(task).item_files == {"data_txt": "data.txt"}
    # Each item shows the brief the knob describes, under the problem's own name.
    assert {i.metadata["problem"] for i in task.instances()} == {knob["spec"]["description"]}


def test_the_generated_mode_holds_the_starting_program_as_code_and_loads_alone(tmp_path):
    """The knob's default and the brief are literals in mode.py, which reads no file: a copy
    of it elsewhere (as ``refactory adopt`` writes one) builds the same state."""
    from refactory_dsh.code_edits import load_mode_from_source

    project, folder = _generate(tmp_path, SCORE_PROBLEM, "pf_literal")
    source = (folder / "mode.py").read_text()
    problem = problem_file.ProblemFile(tmp_path / "toy.py")
    namespace: dict = {}
    exec(compile(source.split("\nclass Program", 1)[0], "mode.py", "exec"), namespace)
    assert (namespace["STARTING_PROGRAM"], namespace["BRIEF"]) == (problem.seed, problem.brief)
    assert "problem.py\")" not in source and "__file__" not in source
    _, state = load_mode_from_source(source, "Program")
    assert state == _mode(project, "pf_literal").state_dict()


def test_a_score_problem_runs_main_sealed_with_its_files_and_grades_what_it_returned(
        tmp_path, sealed):
    project, _ = _generate(tmp_path, SCORE_PROBLEM, "pf_score")
    result = _grade(project, "pf_score", "train")
    assert result.exit_ok, result.error
    record = _record(result)
    assert (result.score, record["score"], record["passed"]) == (7.0, 7.0, True)
    assert record["prediction"] == "x was 7" and record["fail_reason"] is None


def test_an_invalid_result_scores_0_with_its_reason_as_feedback(tmp_path, sealed):
    project, _ = _generate(tmp_path, SCORE_PROBLEM, "pf_invalid")
    result = _grade(project, "pf_invalid", "train", program="def main():\n    return {}\n",
                    root=tmp_path / "empty")
    record = _record(result)
    assert (result.score, record["passed"]) == (0.0, False)
    assert record["fail_reason"] == record["prediction"] == "main() must return x"
    crashed = _record(_grade(project, "pf_invalid", "train", root=tmp_path / "crash",
                             program="def main():\n    return {'x': 1 / 0}\n"))
    assert crashed["score"] == 0.0 and crashed["fail_reason"].startswith("program failed: ")
    assert "ZeroDivisionError" in crashed["fail_reason"]


def test_timeout_s_bounds_a_score_problems_run_of_main(tmp_path, sealed, monkeypatch):
    monkeypatch.setattr(problem_file, "RUN_SLACK_S", 1)
    project, _ = _generate(tmp_path, SCORE_PROBLEM.replace("TIMEOUT_S = 5", "TIMEOUT_S = 1"),
                           "pf_timeout")
    result = _grade(project, "pf_timeout", "train",
                    program="def main():\n    while True:\n        pass\n")
    record = _record(result)
    assert record["score"] == 0.0 and record["fail_reason"] == "timed out after 2s"


EVALUATE_PROBLEM = '''
    BRIEF = "Write a program whose source is long."
    SEED = "x = 1\\n"
    async def evaluate(program):
        return len(program), f"{len(program)} characters"
'''


def test_an_evaluate_problem_grades_the_source_and_val_falls_back_to_it_without_test(
        tmp_path):
    project, folder = _generate(tmp_path, EVALUATE_PROBLEM, "pf_evaluate")
    mode = _mode(project, "pf_evaluate")
    assert sorted(mode.build().nodes) == ["data", "finish", "place"]
    task = task_module.load_task(mode.build().nodes["data"].task_ref, project)
    assert task.parts_manifest() == {"train": ["train"], "val": ["val"]}
    train, val = (_grade(project, "pf_evaluate", part) for part in ("train", "val"))
    assert (train.score, val.score) == (6.0, 6.0)
    assert _record(val)["prediction"] == "6 characters"
    readme = (folder / "README.md").read_text()
    assert "val equals train" in readme and "the pack has no test part" in readme


def test_validate_and_test_grade_the_val_and_test_items(tmp_path):
    project, folder = _generate(tmp_path, EVALUATE_PROBLEM + '''
    def validate(program):
        return 2, "hidden A"
    def test(program):
        return 3, "hidden B"
''', "pf_hidden")
    mode = _mode(project, "pf_hidden")
    task = task_module.load_task(mode.build().nodes["data"].task_ref, project)
    assert task.parts_manifest() == {"train": ["train"], "val": ["val"], "test": ["test"]}
    assert [_grade(project, "pf_hidden", part).score for part in ("train", "val", "test")] == [
        6.0, 2.0, 3.0]
    readme = (folder / "README.md").read_text()
    assert "- val: `validate`;" in readme and "- test: `test`." in readme


@pytest.mark.parametrize("grader", ["score", "evaluate"])
def test_a_problem_file_without_a_seed_starts_from_a_stub_that_scores_0(tmp_path, sealed,
                                                                        grader):
    text = ('BRIEF = "Return x."\n'
            + ("def score(output):\n    return output.get('x')\n" if grader == "score" else
               "def evaluate(program):\n    return None if 'def solve' not in program else 1\n"))
    project, folder = _generate(tmp_path, text, f"pf_stub_{grader}")
    mode = _mode(project, f"pf_stub_{grader}")
    assert mode.state_dict()["knobs"]["program"]["value"] == problem_file.STUB
    record = _record(_grade(project, f"pf_stub_{grader}", "train"))
    assert (record["score"], record["passed"]) == (0.0, False)
    assert "a stub" in (folder / "README.md").read_text()


def test_a_problem_file_importing_swarms_kit_gets_this_one(tmp_path):
    path = _problem(tmp_path, '''
        from swarm.problems.kit import strict_use, STRICT_RULES
        BRIEF = "Anything. " + STRICT_RULES[:10]
        def evaluate(program):
            return 0 if strict_use(program) else 1
    ''')
    problem = problem_file.ProblemFile(path)
    assert problem.grade("evaluate", "import os\n") == Graded(0.0, True, "score 0")
    assert problem.grade("evaluate", "x = 1\n") == Graded(1.0, True, "score 1")
    assert "swarm" not in sys.modules


@pytest.mark.parametrize("text,says", [
    ("SEED = 'x'\ndef score(o):\n    return 1\n", "missing BRIEF"),
    ("BRIEF = 'b'\n", "define exactly one grader"),
    ("BRIEF = 'b'\ndef score(o):\n    return 1\ndef evaluate(p):\n    return 1\n",
     "define exactly one grader"),
    ("BRIEF = 'b'\nSCALE = 'cubic'\ndef score(o):\n    return 1\n", "SCALE must be"),
    ("BRIEF = 'b'\nFILES = {'program.py': 'x'}\ndef score(o):\n    return 1\n",
     "FILES cannot name 'program.py'"),
    ("BRIEF = 'b'\nFILES = {'../up.txt': 'x'}\ndef score(o):\n    return 1\n",
     "FILES cannot name '../up.txt'"),
    ("BRIEF = 'b'\nFILES = {'my data.txt': 'x'}\ndef score(o):\n    return 1\n",
     "FILES cannot name 'my data.txt': a plain file name"),
    ("BRIEF = 'b'\nFILES = {'run_result.json': 'x'}\ndef score(o):\n    return 1\n",
     "FILES cannot name 'run_result.json'"),
    ("BRIEF = 'b'\nimport nowhere_to_be_found\n", "failed to load: ModuleNotFoundError"),
])
def test_a_problem_file_off_the_spec_is_refused_and_nothing_is_written(tmp_path, text, says):
    with pytest.raises(ProblemFileError, match=says):
        problem_files.generate_pack(_problem(tmp_path, text), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_taken_or_bad_name_is_refused_and_nothing_is_written(tmp_path):
    path = _problem(tmp_path, EVALUATE_PROBLEM)
    with pytest.raises(ProblemFileError, match="one of refactory's own packages"):
        problem_files.generate_pack(path, tmp_path / "out", name="team")
    with pytest.raises(ProblemFileError, match="is not valid"):
        problem_files.generate_pack(path, tmp_path / "out", name="Bad-Name")
    assert not (tmp_path / "out").exists()
    problem_files.generate_pack(path, tmp_path / "out")
    with pytest.raises(ProblemFileError, match="already exists; no files were written"):
        problem_files.generate_pack(path, tmp_path / "out")


def test_python_m_writes_the_pack_and_says_how_to_run_it(tmp_path):
    path = _problem(tmp_path, EVALUATE_PROBLEM, stem="long_source")
    done = subprocess.run([sys.executable, "-m", "refactory_packages.problem_files", str(path),
                           str(tmp_path / "out")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out" / "long_source" / "problem.py").is_file()
    assert done.stdout.splitlines()[-1] == ("run it from its project: refactory optimize "
                                            "long_source/long_source --strategy team "
                                            "--project <project>")
    again = subprocess.run([sys.executable, "-m", "refactory_packages.problem_files", str(path),
                            str(tmp_path / "out")], capture_output=True, text=True, timeout=120)
    assert again.returncode == 2 and "already exists" in again.stderr


# ── Swarm's benchmarks, graded here as Swarm grades them ──────────────────

#: The seed's score on each grader as Swarm gives it (refactory-swarm's ``FileProblem``,
#: ``src/swarm/problems/custom.py`` at a007e3e: ``evaluate``, ``validate`` and ``test`` of
#: the problem file's SEED), by part.
SWARM_SEED_SCORES = {
    "job_shop": {"train": 0.6344646072702066, "val": 0.5936082971115144,
                 "test": 0.630162296275756},
    "vm_sort": {"train": 1.0, "val": 1.0, "test": 1.0},
}


@pytest.mark.parametrize("benchmark", sorted(SWARM_SEED_SCORES))
def test_a_benchmarks_seed_grades_through_the_walker_to_swarms_score(tmp_path, sealed,
                                                                     benchmark):
    project = tmp_path / "project"
    packages = project / ".factory" / "packages"
    packages.mkdir(parents=True)
    name = f"pf_{benchmark}"
    problem_files.generate_pack(BENCHMARKS[benchmark], packages, name=name)
    scores = {}
    for part in SWARM_SEED_SCORES[benchmark]:
        result = _grade(project, name, part)
        assert result.exit_ok, result.error
        assert _record(result)["passed"] is True, _record(result)["prediction"]
        scores[part] = result.score
    assert scores == SWARM_SEED_SCORES[benchmark]
    again = _grade(project, name, "train", root=tmp_path / "again")
    assert again.score == scores["train"]
