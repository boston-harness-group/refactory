"""Every packaged Task and scored Mode declares what it measures, and each Task's grader
reports under exactly the names it declares (docs/objectives.md)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from refactory_dsh import nn, objective, registry
from refactory_dsh.task import Task, TaskInstance, VerifyResult
from refactory_dsh.tasks import ScorerOutput

EXAMPLES = Path(nn.__file__).resolve().parents[1] / "data" / "examples"

#: Each packaged scored mode and the primary metric it is optimized on.
PRIMARY = {
    "annealing_pack/anneal": "packed_radius", "banking77/route": "accuracy",
    "circle_packing/adaptive": "packed_radius", "counting_pack/fixed_step": "closeness",
    "counting_pack/random_walk": "closeness", "dataset_probe/dataset": "recorded",
    "discovery_math/c2": "ratio_to_best", "discovery_math/circle_packing": "ratio_to_best",
    "discovery_math/heilbronn": "ratio_to_best", "game24/solve": "solved",
    "java_build_pack/build": "built", "lean_pack/prover": "proof_within_attempts",
    "livemath/skill_graph": "exact_match", "livemath/solver": "exact_match",
    "livemath/solver_judge": "exact_match", "livemath/solver_self_check": "exact_match",
    "livemath/solver_verify": "exact_match", "loop_mode/loop": "inner_best",
    "review_pack/review": "published_chars", "spreadsheetbench/agent": "solved",
    "spreadsheetbench/solver": "solved", "spreadsheetbench_v2/agent": "cells",
    "spreadsheetbench_v2/steps": "cells", "spreadsheetbench_v2/swe": "cells",
    "sympy_pack/exact": "identities_verified",
}
#: The scored modes whose data pass is bound to no Task: they declare on the mode.
WHOLE_RUN = {"annealing_pack/anneal", "circle_packing/adaptive", "counting_pack/fixed_step",
             "counting_pack/random_walk", "lean_pack/prover", "loop_mode/loop",
             "review_pack/review", "sympy_pack/exact"}


def _scored_modes() -> dict[str, type[nn.Mode]]:
    return {f"{name}/{mode.name}": mode
            for name, package in registry.discover(None).items()
            for mode in package.modes if mode().is_scored()}


def test_every_packaged_scored_mode_declares_what_it_measures():
    found = {}
    for identifier, mode in _scored_modes().items():
        declared = objective.of_mode(mode, mode().state_dict())
        assert declared is not None, f"{identifier} declares no metrics"
        found[identifier] = declared
    assert {identifier: d.primary for identifier, d in found.items()} == PRIMARY
    assert {identifier for identifier, d in found.items() if not d.per_item} == WHOLE_RUN


@pytest.mark.parametrize("name, primary", [
    ("fix_repro", "resolved"), ("check_writer", "resolved"), ("repro_test", "reproduced"),
    ("java_repro_test", "reproduced"), ("input_report", "reported")])
def test_every_example_mode_declares_what_it_measures(name, primary):
    """The examples create mode hands a builder: read from their source, as written."""
    import ast

    tree = ast.parse((EXAMPLES / name / "mode.py").read_text())
    (cls,) = [n for n in tree.body if isinstance(n, ast.ClassDef)
              and any(isinstance(m, ast.FunctionDef) and m.name == "score" for m in n.body)]
    (metrics,) = [n.value for n in cls.body if isinstance(n, ast.Assign)
                  and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["metrics"]]
    assert [key.value for key in metrics.keys] == [primary]
    call = metrics.values[0]
    assert ast.unparse(call.func) == "nn.Metric" and call.args[1].value == "maximize"
    assert 0 < len(call.args[0].value) <= objective.TEXT_CHARS


# ── each Task's grader reports under the names it declares ─────────────────


def _reply(text: str) -> ScorerOutput:
    return ScorerOutput(reply=text, files={})


def _task(ref: str) -> Any:
    module, _, name = ref.partition(":")
    return getattr(importlib.import_module(module), name)


@pytest.mark.parametrize("name, scorer, fixture, key", [
    ("CirclePackingTask", "_score_circle_packing", "circle_packing.json", "circles"),
    ("HeilbronnTask", "_score_heilbronn", "heilbronn.json", "points"),
    ("C2Task", "_score_c2", "c2.json", "values"),
])
def test_discovery_tasks_report_the_ratio_and_an_invalid_construction_breaks_valid(
        tmp_path, name, scorer, fixture, key):
    from refactory_packages.discovery_math import tasks

    cls = getattr(tasks, name)
    declared = objective.declaration(cls)
    assert declared.primary == "ratio_to_best" and list(declared.constraints) == ["valid"]
    graded = tasks._valid_or_broken(getattr(tasks, scorer))
    good = tmp_path / "construction.json"
    good.write_text((tasks._FIXTURES / fixture).read_text())
    valid = objective.graded(cls, graded({}, ScorerOutput(reply="", files={good.name: good})))
    assert valid["passed"] and valid["constraints_broken"] == []
    assert valid["score"] == valid["metrics"]["ratio_to_best"] > 0
    good.write_text(json.dumps({key: []}))
    broken = objective.graded(cls, graded({}, ScorerOutput(reply="", files={good.name: good})))
    assert broken["constraints_broken"] == ["valid"]
    assert not broken["passed"] and broken["score"] == broken["metrics"]["ratio_to_best"] == 0.0
    # The Task grades through that wrapper: a pass that wrote no construction breaks it.
    task = cls()
    empty = tmp_path / "pass"
    empty.mkdir()
    missing = objective.graded(task, task.verify(task.instances()[0], empty))
    assert missing["constraints_broken"] == ["valid"] and missing["score"] == 0.0


def test_spreadsheetbench_v2_reports_v2s_two_ratios_as_components(tmp_path, monkeypatch):
    from refactory_packages.spreadsheetbench_v2 import evaluation_port, tasks

    for cls in (tasks.SpreadsheetBenchV2Task, tasks.SpreadsheetBenchV2SweTask,
                tasks.SpreadsheetBenchV2StepsTask):
        declared = objective.declaration(cls)
        assert declared.primary == "cells" and set(declared.metrics) == {"cells", "accuracy"}
        assert declared.components() == ("modification", "regression")
    task = tasks.SpreadsheetBenchV2SweTask.__new__(tasks.SpreadsheetBenchV2SweTask)
    instance = TaskInstance(id="t1", metadata={})

    def grade(regression: dict[str, int], modification: dict[str, int]) -> Any:
        reg, mod, accuracy = evaluation_port.score(regression, modification)
        return evaluation_port.Grade(
            exact=accuracy == 1.0, error_message="" if accuracy == 1.0 else "Modification error",
            regression=regression, modification=modification, regression_accuracy=reg,
            modification_accuracy=mod, accuracy=accuracy)

    (tmp_path / tasks.FINAL).write_text(json.dumps({}))
    half = grade({"correct": 10, "total": 10}, {"correct": 1, "total": 2})
    monkeypatch.setattr(tasks.SpreadsheetBenchV2Task, "grade", lambda self, i, pred: (half, ""))
    said = objective.graded(task, task.verify(instance, tmp_path))
    # Half the cells right: the score says so, V2's verdict is still a failed file.
    assert said["score"] == said["metrics"]["cells"] == 0.5
    assert said["metrics"]["accuracy"] == 0.0 and not said["passed"]
    assert said["components"] == {"modification": 0.5, "regression": 1.0}
    whole = grade({"correct": 999, "total": 1000}, {"correct": 2, "total": 2})
    monkeypatch.setattr(tasks.SpreadsheetBenchV2Task, "grade", lambda self, i, pred: (whole, ""))
    said = objective.graded(task, task.verify(instance, tmp_path))
    assert said["passed"] and said["score"] == 1.0
    assert said["metrics"] == {"cells": 1.0, "accuracy": 1.0}
    assert said["components"] == {"modification": 1.0, "regression": 1.0}
    # No gradable output (the code never ran cleanly, or the output cannot be opened or
    # recalculated): nothing matched, under the same names.
    (tmp_path / tasks.FINAL).write_text(json.dumps({"fail_reason": "exec-error"}))
    said = objective.graded(task, task.verify(instance, tmp_path))
    assert said["score"] == 0.0 and said["components"] == {"modification": 0.0, "regression": 0.0}
    assert said["metrics"] == {"cells": 0.0, "accuracy": 0.0} and not said["passed"]
    (tmp_path / tasks.FINAL).write_text(json.dumps({}))
    for failure in (tasks.OutputUnrecalculable("hangs"), evaluation_port.OutputUnreadable("bad")):
        def raising(self, i, pred, failure=failure):  # type: ignore[no-untyped-def]
            raise failure
        monkeypatch.setattr(tasks.SpreadsheetBenchV2Task, "grade", raising)
        said = objective.graded(task, task.verify(instance, tmp_path))
        assert said["components"] == {"modification": 0.0, "regression": 0.0}
        assert said["metrics"] == {"cells": 0.0, "accuracy": 0.0} and not said["passed"]


def test_the_tuning_view_of_a_failed_item_carries_its_score():
    """SkillOpt's ``soft`` is the item's score: the cells of a failed SpreadsheetBench 2
    file, 0 for a failed file of a Task that scores pass or fail."""
    from refactory_packages.spreadsheetbench.skillopt_view import _base

    assert (_base({"passed": False, "score": 0.25})["hard"],
            _base({"passed": False, "score": 0.25})["soft"]) == (0, 0.25)
    assert _base({"passed": False, "score": 0.0})["soft"] == 0.0
    assert _base({"passed": False, "score": None})["soft"] == 0.0
    assert (_base({"passed": True, "score": 1.0})["hard"],
            _base({"passed": True, "score": 1.0})["soft"]) == (1, 1.0)


def _counts(right: int, to_change: int, kept_right: int, kept: int) -> Any:
    from refactory_packages.spreadsheetbench_v2 import evaluation_port

    regression = {"correct": kept_right, "total": kept}
    modification = {"correct": right, "total": to_change}
    reg, mod, accuracy = evaluation_port.score(regression, modification)
    return evaluation_port.Grade(exact=accuracy == 1.0, error_message="", regression=regression,
                                 modification=modification, regression_accuracy=reg,
                                 modification_accuracy=mod, accuracy=accuracy)


@pytest.mark.parametrize("counts, cells", [
    ((5, 10, 100, 100), 0.5),          # half the cells to change are right
    ((5, 10, 999, 1000), 0.5),         # one spoiled in 1000 is within V2's tolerance
    ((5, 10, 98, 100), 0.3),           # two spoiled cost two cells
    ((5, 10, 90, 100), 0.0),           # spoiling as many as it got right is worth nothing
    ((2, 10, 50, 100), 0.0),           # never below 0
    ((10, 10, 100, 100), 1.0),
    ((10, 10, 999, 1000), 1.0),        # V2 passes it
    ((29999, 30000, 5, 5), 1.0),       # V2's rounding passes it, so it is 1
    ((30000, 30000, 1, 2), 29999 / 30000),  # V2 fails it: below 1, never rounded up
    ((3, 3, 0, 0), 0.0), ((0, 0, 5, 5), 0.0),  # no cell of a kind: 0, as V2's
])
def test_the_cell_score_counts_cells_right_less_cells_spoiled(counts, cells):
    from refactory_packages.spreadsheetbench_v2 import tasks

    g = _counts(*counts)
    assert tasks.cell_score(g) == pytest.approx(cells, abs=1e-12)
    assert (tasks.cell_score(g) == 1.0) == (g.accuracy == 1.0)
    assert 0.0 <= tasks.cell_score(g) <= 1.0


def test_spreadsheetbench_reports_one_metric_solved(tmp_path, monkeypatch):
    from refactory_packages.spreadsheetbench import tasks

    for cls in (tasks.SpreadsheetBenchTask, tasks.SpreadsheetBenchAgentTask):
        assert list(objective.declaration(cls).metrics) == ["solved"]
    task = tasks.SpreadsheetBenchTask.__new__(tasks.SpreadsheetBenchTask)
    task.grader = "cached"
    instance = TaskInstance(id="t1", metadata={"gold_path": "gold.xlsx"})
    (tmp_path / tasks.FINAL).write_text(json.dumps({}))
    for ok in (True, False):
        monkeypatch.setattr(tasks.SpreadsheetBenchTask, "_grade",
                            lambda self, i, pred, ok=ok: {"ok": ok, "reason": "cells differ"})
        said = objective.graded(task, task.verify(instance, tmp_path))
        assert said["metrics"] == {"solved": float(ok)} and said["passed"] is ok
    (tmp_path / tasks.FINAL).write_text(json.dumps({"fail_reason": "codegen-failed"}))
    assert objective.graded(task, task.verify(instance, tmp_path))["metrics"] == {"solved": 0.0}


def test_the_reply_graded_tasks_report_their_one_metric():
    from refactory_dsh.tasks import answer_match
    from refactory_packages.banking77.tasks import Banking77Task
    from refactory_packages.game24.tasks import Game24Task, game24_scorer
    from refactory_packages.livemath.tasks import LiveMathTask, _livemath_score

    choices = [{"label": "A", "text": "one"}, {"label": "B", "text": "two"}]
    item = {"correct_choice": choices[1], "choices": choices}
    cases = [
        (LiveMathTask, "exact_match", _livemath_score, item, "B", "A"),
        (Banking77Task, "accuracy", answer_match, {"answer": "card_arrival"},
         "Final answer: Card_Arrival.", "lost_card"),
        (Game24Task, "solved", game24_scorer, {"numbers": [1, 2, 3, 4]},
         "(1 + 2 + 3) * 4", "1 + 2 + 3 + 4"),
    ]
    for cls, name, scorer, item, right, wrong in cases:
        assert list(objective.declaration(cls).metrics) == [name]
        assert objective.graded(cls, scorer(item, _reply(right)))["metrics"] == {name: 1.0}
        assert objective.graded(cls, scorer(item, _reply(wrong)))["metrics"] == {name: 0.0}
        assert objective.graded(cls, scorer(item, _reply("")))["score"] == 0.0


def test_the_counting_and_java_tasks_report_their_one_metric(tmp_path):
    from refactory_packages.dataset_probe.tasks import CountingTask, _counting_score
    from refactory_packages.java_build_pack.tasks import JavaBuildTask

    seen = tmp_path / "seen.json"
    seen.write_text(json.dumps({"ids": ["alpha", "beta"]}))
    files = {"seen.json": seen}
    assert objective.graded(CountingTask, _counting_score(
        {"id": "alpha"}, ScorerOutput(reply="", files=files)))["metrics"] == {"recorded": 1.0}
    assert objective.graded(CountingTask, _counting_score(
        {"id": "beta"}, ScorerOutput(reply="", files=files)))["metrics"] == {"recorded": 0.5}
    assert objective.graded(CountingTask, _counting_score(
        {"id": "gamma"}, ScorerOutput(reply="", files=files)))["metrics"] == {"recorded": 0.0}
    java = JavaBuildTask.__new__(JavaBuildTask)
    no_script = java.verify(TaskInstance(id="hello", path=str(tmp_path)), tmp_path)
    assert objective.graded(java, no_script) == {
        "passed": False, "score": 0.0, "metrics": {"built": 0.0}, "components": {},
        "constraints_broken": []}


# ── the card, the shielded read and the loop, on packaged modes ────────────


def test_a_declared_modes_card_hash_covers_what_it_declares():
    from refactory_dsh.nn import contract

    _package, mode = registry.resolve(Path("."), "counting_pack/fixed_step")
    card = contract.Contract.from_mode(mode, "counting_pack")
    assert card.measures["objective"] == {"primary": "closeness", "limits": {}}
    import hashlib

    def digest(*measures: Any) -> str:
        data = contract._canonical(card.mode_id, card.takes, card.gives, card.item, card.needs,
                                   card.scored, *measures)
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    assert card.version["sha256"] == digest(card.measures) != digest()
    assert "Metrics:\n  closeness: maximize\n" in card.to_plain()
    task_bound = contract.Contract.from_mode(
        registry.resolve(Path("."), "spreadsheetbench_v2/swe")[1], "spreadsheetbench_v2")
    assert ("Metrics:\n  cells: maximize (components: modification, regression)\n"
            "  accuracy: maximize\n" in task_bound.to_plain())
    assert "Objective:\n  maximize cells; no limits\n" in task_bound.to_plain()


def test_a_shielded_child_answers_what_its_modes_tasks_declare():
    """What the child behind the shield answers for a card (`shielded_package._answer`):
    the item fields and the mode's declaration, which the driver holds to its bounds."""
    from refactory_dsh import shielded_package

    answer = shielded_package._answer({
        "do": "card_item", "name": "banking77", "mode": "route", "project": None,
        "package_paths": []})
    _package, mode = registry.resolve(Path("."), "banking77/route")
    declared = objective.of_mode(mode, mode().state_dict())
    assert answer["objective"] == declared.to_dict()
    checked = shielded_package._checked_card_item(answer)
    assert checked["fields"] == ["message"] and checked["objective"] == declared.to_dict()
    whole_run = shielded_package._answer({
        "do": "card_item", "name": "counting_pack", "mode": "fixed_step", "project": None,
        "package_paths": []})
    assert whole_run["objective"]["per_item"] is False
    assert list(whole_run["objective"]["metrics"]) == ["closeness"]


@pytest.mark.undeclared_refused
@pytest.mark.parametrize("mode, primary, per_item", [
    ("counting_pack/fixed_step", "closeness", False),
    ("dataset_probe/dataset", "recorded", True),
])
def test_the_loop_runs_a_packaged_mode_on_its_own_declaration(tmp_path, mode, primary, per_item):
    """No stand-in: the loop takes the packaged mode's declaration, runs, and its report
    and item records carry it."""
    from refactory_dsh.loop import Loop, LoopConfig

    loop = Loop(mode, LoopConfig(epochs=1, batch_size=1, optimizer="random", seed=3,
                                 runs_root=tmp_path / "run", holdout=0.0), project=Path("."))
    report = loop.run()
    assert loop.declared.primary == primary and loop.declared.per_item is per_item
    assert report["objective"]["primary"] == primary
    records = loop._train_item_records[loop.population[0].id]
    if per_item:
        assert records and all(set(r["metrics"]) == {primary} for r in records)
        assert all(r["score"] == r["metrics"][primary] for r in records)
    else:
        assert not any("metrics" in r for r in records)


# ── create mode: the structure check and the guidance ──────────────────────


def _staged(tmp_path: Path, monkeypatch: Any, files: dict[str, str]) -> tuple[str, Path]:
    import uuid

    project = tmp_path / "project"
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    name = f"obj_{uuid.uuid4().hex[:8]}"
    root = registry.workspace_root(project) / name
    root.mkdir(parents=True)
    for filename, body in files.items():
        (root / filename).write_text(body)
    return name, project


def _without_metrics(source: str) -> str:
    lines = [line for line in source.splitlines(keepends=True)
             if not line.lstrip().startswith("metrics = ")]
    assert len(lines) < len(source.splitlines()), "the fixture declares metrics"
    return "".join(lines)


def test_the_structure_check_refuses_a_new_package_whose_scored_mode_declares_no_metrics(
        tmp_path, monkeypatch, capsys):
    from refactory_dsh import create_ops
    from tests_support import good_files

    declared = good_files("placeholder")
    name, project = _staged(tmp_path, monkeypatch, {})
    files = good_files(name)
    assert "metrics = " in declared["mode.py"]
    root = registry.workspace_root(project) / name
    for filename, body in files.items():
        (root / filename).write_text(body)
    assert create_ops.check_package(name, project_override=project, is_new=True) == []
    (root / "mode.py").write_text(_without_metrics(files["mode.py"]))
    found = create_ops.check_package(name, project_override=project, is_new=True)
    assert len(found) == 1, found
    assert found[0].startswith(f"{name}/counter is scored and declares no metrics")
    assert 'metrics = {"<name>": Metric(' in found[0] and "docs/objectives.md" in found[0]
    # A revision of a package written before the rule is warned, not refused.
    capsys.readouterr()
    assert create_ops.check_package(name, project_override=project, is_new=False) == []
    assert "metrics (non-blocking for a revision)" in capsys.readouterr().err


def test_the_structure_check_refuses_a_declaration_that_cannot_be_used(tmp_path, monkeypatch):
    from refactory_dsh import create_ops
    from tests_support import good_data_files

    task = "refactory_packages.{name}.tasks:Graded"
    name, project = _staged(tmp_path, monkeypatch, {})
    files = good_data_files(name, task.format(name=name))
    files["tasks.py"] = (
        "from refactory_dsh.objective import Metric\n"
        "from refactory_dsh.task import Task, TaskInstance, VerifyResult\n\n\n"
        "class Graded(Task):\n"
        "    name = 'graded'\n"
        "    METRICS\n\n"
        "    def instances(self, **kw):\n"
        "        return [TaskInstance(id='a')]\n\n"
        "    def verify(self, instance, workspace, **kw):\n"
        "        return VerifyResult(passed=True, score=1.0)\n")
    root = registry.workspace_root(project) / name
    for filename, body in files.items():
        (root / filename).write_text(body)

    def check(metrics: str) -> list[str]:
        (root / "tasks.py").write_text(files["tasks.py"].replace("METRICS", metrics))
        return [p for p in create_ops.check_package(
            name, project_override=project, is_new=True, requires_task_refs=(task.format(name=name),))
            if "metrics" in p or "Metric" in p or "maximize" in p]

    assert check("metrics = {'right': Metric('1 when right', 'maximize')}") == []
    (undeclared,) = check("pass")
    assert undeclared.startswith(f"{name}/chore is scored and declares no metrics")
    (unusable,) = check("metrics = {'error': Metric('how far off', 'minimize')}")
    assert f"{name}/chore" in unusable and "maximize metric to optimize" in unusable


def test_the_create_guidance_says_to_declare_and_report_metrics():
    from refactory_dsh import create_ops, examples

    api = create_ops._API_BODY
    assert 'metrics = {"best": nn.Metric("the best value the run found", "maximize")}' in api
    guidance = Path(create_ops.__file__).read_text()
    rule = ("A Task declares `metrics` and an `objective` naming the primary one, and its\n"
            "  `verify` returns `metrics` (and `components`) with exactly the declared names.")
    assert rule in guidance
    assert "`score()` is the mean of the primary" in guidance
    said = Path(examples.__file__).read_text()
    assert ("`verify` returns `metrics` (and\n  `components`) with exactly the declared "
            "names, and `score()` is the mean of the\n  primary") in said
    # The lines these replace are gone, not kept beside them.
    for old in ("`score()` MUST be the mean of `item_scores`",
                "unless the brief explicitly asks for one",
                "explicitly asks for a custom one",
                "for a custom scoring function"):
        assert old not in guidance and old not in said, old


# ── a description says what its grader does ────────────────────────────────


def test_the_spreadsheet_descriptions_state_their_graders_rules():
    """Each rule a description names, checked against the grading code it describes."""
    from refactory_packages.spreadsheetbench import skillopt_port
    from refactory_packages.spreadsheetbench.tasks import SpreadsheetBenchTask
    from refactory_packages.spreadsheetbench_v2 import evaluation_port
    from refactory_packages.spreadsheetbench_v2.tasks import SpreadsheetBenchV2Task

    declared = objective.declaration(SpreadsheetBenchV2Task).metrics
    v2, cells = declared["accuracy"], declared["cells"]
    for said in ("less one such cell for each cell to leave alone that it spoiled",
                 "none when at least 99.8% of those match", "never below 0",
                 "exactly 1 when accuracy is 1, below 1 otherwise",
                 "0 with no cell of either kind or no gradable output"):
        assert said in cells.description, said
    for said in ("at least 99.8% of those it must leave alone", "two numbers match within 1%",
                 "with no cell of either kind it is 0",
                 "cannot recalculate is graded as written"):
        assert said in v2.description, said
    assert "0.998 or more is 1" in cells.components["regression"]
    assert "0 when there are none" in cells.components["modification"]
    assert "0 when there are none" in cells.components["regression"]
    assert evaluation_port.compare_cell_value(100, 100.9)
    assert not evaluation_port.compare_cell_value(100, 102)
    full, none = {"correct": 2, "total": 2}, {"correct": 0, "total": 0}
    assert evaluation_port.score({"correct": 998, "total": 1000}, full) == (1.0, 1.0, 1.0)
    assert evaluation_port.score({"correct": 997, "total": 1000}, full) == (0.997, 1.0, 0.0)
    assert evaluation_port.score(none, full) == (0.0, 1.0, 0.0)
    assert evaluation_port.score(full, none) == (1.0, 0.0, 0.0)

    v1 = objective.declaration(SpreadsheetBenchTask).metrics["solved"]
    assert "rounded to 2 places" in v1.description and "the same type" in v1.description
    assert skillopt_port.compare_cell_value(1.004, 1.0)
    assert skillopt_port.compare_cell_value("1.004", 1.0)
    assert not skillopt_port.compare_cell_value(1.006, 1.0)
    assert not skillopt_port.compare_cell_value("a", 1.0)


def test_the_c2_and_example_descriptions_state_their_graders_rules():
    from refactory_packages.discovery_math import tasks

    valid = objective.declaration(tasks.C2Task).constraints["valid"]
    assert "at least one positive once negatives are clipped to 0" in valid
    assert not tasks.score_c2({"values": [-1e-7, 0.0], "length": 2}).passed, "none positive"
    assert tasks.score_c2({"values": [-1e-7, 0.5], "length": 2}).passed
    said = (EXAMPLES / "fix_repro" / "mode.py").read_text()
    assert "after the fix, it and the \"\n        \"rest of the suite pass" in said
    ops = (EXAMPLES / "fix_repro" / "ops.py").read_text()
    assert "if target.all_passed and rest.all_passed and not after.holds:" in ops
    report = (EXAMPLES / "input_report" / "mode.py").read_text()
    assert "quotes every line that matches the pattern" in report
