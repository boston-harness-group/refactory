"""Task objectives: the declaration, what a grader reports, and the item record
(docs/objectives.md). The loop's side is in ``test_objective_loop.py``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import items, lowering, nn, objective
from refactory_dsh import task as task_module
from refactory_dsh import tasks as tasks_module
from refactory_dsh.nn.executor import CURRENT_ITEM, execute
from refactory_dsh.objective import (
    Metric,
    Objective,
    ObjectiveError,
    ObjectiveMismatch,
    declaration,
)
from refactory_dsh.task import Task, TaskError, TaskInstance, VerifyResult

ACC = Metric("share of answers that are right", "maximize",
             {"format": "1 when the answer parses", "value": "1 when the value is right"})
ERR = Metric("absolute error", "minimize")


def _owner(**fields):
    return type("Owner", (), fields)


# ── the declaration ────────────────────────────────────────────────────────

def test_one_maximize_metric_is_the_default_objective():
    declared = declaration(_owner(metrics={"acc": ACC, "err": ERR}))
    assert declared.objective == Objective("acc")
    assert declared.primary == "acc" and declared.components() == ("format", "value")


def test_nothing_declared_is_none():
    assert declaration(_owner()) is None
    assert declaration(Task()) is None


@pytest.mark.parametrize("fields, said", [
    (lambda: {"metrics": {"acc": Metric("x", "up")}}, "direction"),
    (lambda: {"metrics": {"acc": Metric("line one\nline two", "maximize")}}, "one printable line"),
    (lambda: {"metrics": {"acc": Metric("x" * 301, "maximize")}}, "one printable line"),
    (lambda: {"metrics": {"acc": Metric("x", "maximize", {"part": "a\tb"})}}, "one printable line"),
    (lambda: {"metrics": {"acc": "share right"}}, "must be a Metric"),
    (lambda: {"metrics": {"time": Metric("x", "maximize")}}, "built-in"),
    (lambda: {"metrics": {"cost": Metric("x", "minimize"), "acc": ACC}}, "built-in"),
    (lambda: {"metrics": {"a b": ACC}}, "identifier"),
    (lambda: {"metrics": {"err": ERR}}, "maximize metric to optimize"),
    (lambda: {"metrics": {"acc": ACC, "f1": ACC}}, "maximize metric to optimize"),
    (lambda: {"metrics": {"acc": ACC}, "objective": Objective("f1")}, "not a declared metric"),
    (lambda: {"metrics": {"acc": ACC, "err": ERR}, "objective": Objective("err")}, "must be maximize"),
    (lambda: {"metrics": {"acc": ACC}, "objective": Objective("acc", {"speed": 1})}, "names no declared"),
    (lambda: {"metrics": {"acc": ACC}, "objective": Objective("acc", {"acc": 0.5})}, "primary metric itself"),
    (lambda: {"metrics": {"acc": ACC}, "objective": {"primary": "acc"}}, "must be an Objective"),
    (lambda: {"metrics": {"acc": ACC}, "constraints": {"valid": "a\nb"}}, "one printable line"),
])
def test_a_declaration_that_cannot_be_used_is_refused_with_the_fix(fields, said):
    with pytest.raises(ObjectiveError, match=said):
        declaration(_owner(**fields()))


def test_a_limit_must_be_a_number():
    with pytest.raises(ObjectiveError, match="must be a number"):
        Objective("acc", {"time": "fast"})
    with pytest.raises(ObjectiveError, match="must be a number"):
        Objective("acc", {"time": True})


def test_limits_take_declared_metrics_and_the_built_ins():
    declared = declaration(_owner(metrics={"acc": ACC, "err": ERR},
                                  objective=Objective("acc", {"err": 0.5, "time": 30, "cost": 0.1})))
    assert dict(declared.objective.limits) == {"err": 0.5, "time": 30, "cost": 0.1}
    assert [declared.direction(n) for n in ("acc", "err", "time", "cost")] == [
        "maximize", "minimize", "minimize", "minimize"]


def test_a_runs_limits_replace_the_tasks_and_never_its_primary():
    declared = declaration(_owner(metrics={"acc": ACC, "err": ERR},
                                  objective=Objective("acc", {"err": 0.5})))
    assert declared.with_limits(None) is declared
    assert dict(declared.with_limits({"time": 9}).objective.limits) == {"time": 9}
    assert declared.with_limits({"time": 9}).primary == "acc"
    assert dict(declared.with_limits({}).objective.limits) == {}
    with pytest.raises(ObjectiveError, match="names no declared"):
        declared.with_limits({"speed": 1})


def test_a_stored_declaration_reads_back_the_same():
    declared = declaration(_owner(metrics={"acc": ACC, "err": ERR}, constraints={"valid": "parses"},
                                  objective=Objective("acc", {"time": 3})))
    assert objective.from_dict(json.loads(json.dumps(declared.to_dict()))) == declared
    assert objective.from_dict(None) is None
    with pytest.raises(ObjectiveError):
        objective.from_dict({"metrics": {"acc": {"description": "x", "direction": "sideways"}},
                             "objective": {"primary": "acc"}})


# ── checked where a Task or a Mode is loaded ───────────────────────────────

class _BadTask(Task):
    name = "objective_bad_task"
    metrics = {"err": ERR}


task_module.register_task(_BadTask.name, _BadTask)


def test_load_task_refuses_a_declaration_that_cannot_be_used():
    with pytest.raises(TaskError, match="objective_bad_task.*maximize metric to optimize"):
        task_module.load_task(_BadTask.name)
    with pytest.raises(TaskError, match="maximize metric to optimize"):
        task_module.load_task(f"{__name__}:_BadTask")


def test_a_mode_with_an_unusable_declaration_is_refused_where_it_is_defined():
    with pytest.raises(ObjectiveError, match="must be maximize"):
        class _Bad(nn.Mode):  # noqa: F841
            metrics = {"err": ERR}
            objective = Objective("err")


# ── what a grader reports ──────────────────────────────────────────────────

class _Graded(Task):
    metrics = {"acc": ACC, "err": ERR}
    constraints = {"valid": "the answer parses"}


class _Single(Task):
    metrics = {"acc": Metric("1 when right", "maximize")}
    constraints = {"valid": "the answer parses"}


def _full(**changes):
    said = {"passed": True, "metrics": {"acc": 0.5, "err": 2.0},
            "components": {"format": 1.0, "value": 0.0}}
    return VerifyResult(**{**said, **changes})


def test_the_items_score_is_its_primary_metric():
    grade = objective.graded(_Graded(), _full())
    assert grade == {"passed": True, "score": 0.5, "metrics": {"acc": 0.5, "err": 2.0},
                     "components": {"format": 1.0, "value": 0.0}, "constraints_broken": []}
    assert objective.graded(_Graded(), _full(score=0.5))["score"] == 0.5


def test_a_score_that_is_not_the_primary_is_refused():
    with pytest.raises(ObjectiveMismatch, match="is not its primary metric 'acc'"):
        objective.graded(_Graded(), _full(score=0.9))


def test_a_single_metric_task_may_give_the_score_alone():
    grade = objective.graded(_Single(), VerifyResult(passed=True, score=1.0))
    assert grade["metrics"] == {"acc": 1.0} and grade["score"] == 1.0
    # With several metrics the score alone does not say the others.
    with pytest.raises(ObjectiveMismatch, match="missing acc, err"):
        objective.graded(_Graded(), VerifyResult(passed=True, score=1.0))


def test_a_broken_constraint_fails_the_item_and_changes_no_other_value():
    grade = objective.graded(_Graded(), _full(constraints_broken=("valid",)))
    assert grade["passed"] is False and grade["score"] == 0.0
    assert grade["constraints_broken"] == ["valid"]
    assert grade["metrics"] == {"acc": 0.0, "err": 2.0}
    assert grade["components"] == {"format": 1.0, "value": 0.0}
    # A grader that already scored it 0 is not a mismatch.
    assert objective.graded(_Graded(), _full(score=0.0, passed=False,
                                             constraints_broken=("valid",)))["score"] == 0.0


@pytest.mark.parametrize("changes, said", [
    ({"metrics": {"acc": 0.5}}, "other metrics.*missing err"),
    ({"metrics": {"acc": 0.5, "err": 1.0, "f1": 0.2}}, "other metrics.*not declared f1"),
    ({"components": {"format": 1.0}}, "other components.*missing value"),
    ({"components": {"format": 1.0, "value": 1.0, "extra": 0.0}}, "not declared extra"),
    ({"constraints_broken": ("tidy",)}, "constraints its Task does not declare: tidy"),
    ({"metrics": {"acc": float("nan"), "err": 1.0}}, "not a number"),
    ({"metrics": {"acc": "high", "err": 1.0}}, "not a number"),
    ({"metrics": {"acc": True, "err": 1.0}}, "not a number"),
    ({"metrics": {"acc": -0.1, "err": 1.0}}, "at least 0"),
    ({"components": {"format": 1.5, "value": 0.0}}, "component 'format' = 1.5: a component is a share"),
    ({"components": {"format": 1.0, "value": -0.2}}, "component 'value'"),
])
def test_names_and_values_other_than_declared_are_a_mismatch(changes, said):
    with pytest.raises(ObjectiveMismatch, match=said):
        objective.graded(_Graded(), _full(**changes))


def test_a_task_that_declares_nothing_keeps_its_score_and_may_report_no_names():
    assert objective.graded(Task(), VerifyResult(passed=True, score=0.7)) == {
        "passed": True, "score": 0.7}
    assert objective.graded(None, VerifyResult(passed=False, score=0.0)) == {
        "passed": False, "score": 0.0}
    with pytest.raises(ObjectiveMismatch, match="declares no metrics"):
        objective.graded(Task(), VerifyResult(passed=True, score=0.7, metrics={"acc": 0.7}))
    with pytest.raises(ObjectiveMismatch, match="gave no score"):
        objective.graded(Task(), VerifyResult(passed=True))


def test_a_dataset_scorers_verdict_carries_its_metrics():
    class Rows(tasks_module.Dataset):
        inputs = ("q",)
        answer = "answer"

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return {"id": "a", "q": "1+1", "answer": "2"}

    class Scored(tasks_module.Task):
        metrics = {"acc": ACC}

    def scorer(item, output):
        return tasks_module.Verdict(passed=True, metrics={"acc": 1.0},
                                    components={"format": 1.0, "value": 1.0})

    task = Scored(Rows(), scorer=scorer)
    verdict = task.verify(task.instances()[0], Path("."))
    assert objective.graded(task, verdict)["components"] == {"format": 1.0, "value": 1.0}


# ── limits ─────────────────────────────────────────────────────────────────

def _limited(**limits):
    return declaration(_owner(metrics={"acc": ACC, "err": ERR, "recall": Metric("r", "maximize")},
                              objective=Objective("acc", limits)))


def test_means_are_per_item_over_the_graded_items_only():
    declared = _limited()
    records = [
        {"id": "a", "metrics": {"acc": 1.0, "err": 1.0, "recall": 0.5}, "duration_s": 2.0},
        {"id": "b", "metrics": {"acc": 0.0, "err": 3.0, "recall": 1.0}, "duration_s": 4.0},
        {"id": "c", "error_text": "boom", "score": 0.0},  # no verdict: no metrics, no time
    ]
    assert objective.means(declared, records, 0.6) == {
        "acc": 0.5, "err": 2.0, "recall": 0.75, "time": 3.0, "cost": pytest.approx(0.2)}
    assert objective.means(declared, records, None)["cost"] is None
    assert objective.means(declared, [], 1.0) == {
        "acc": None, "err": None, "recall": None, "time": None, "cost": None}


def test_a_limit_is_broken_in_its_metrics_direction():
    measured = {"err": 2.0, "recall": 0.75, "time": 3.0, "cost": 0.2}
    assert objective.breaks(_limited(err=2.0, recall=0.75, time=3.0, cost=0.2), measured) == []
    assert objective.breaks(_limited(err=1.9, recall=0.8, time=2.5), measured) == [
        {"limit": "err", "value": 2.0, "bound": 1.9},
        {"limit": "recall", "value": 0.75, "bound": 0.8},
        {"limit": "time", "value": 3.0, "bound": 2.5},
    ]


@pytest.mark.parametrize("name", ["time", "cost", "err"])
def test_a_limit_nothing_measured_is_never_passed(name):
    with pytest.raises(objective.LimitUnmeasurable, match=f"limits '{name}'"):
        objective.breaks(_limited(**{name: 1.0}), {name: None})


# ── the item record, on both runtimes ──────────────────────────────────────

NAMES = ("alpha", "beta", "gamma")


class ObjectiveCounting(Task):
    """Three items: one right, one half right, one that breaks the constraint."""

    name = "objective_counting"
    metrics = {"acc": ACC, "err": ERR}
    constraints = {"valid": "the answer parses"}

    def instances(self, **_):
        return [TaskInstance(id=name) for name in NAMES]

    def verify(self, instance, workspace, **_):
        said = {"alpha": (1.0, 0.0, ()), "beta": (0.5, 2.0, ()), "gamma": (0.5, 4.0, ("valid",))}
        acc, err, broken = said[instance.id]
        return VerifyResult(passed=acc == 1.0, metrics={"acc": acc, "err": err},
                            components={"format": 1.0, "value": acc},
                            constraints_broken=broken)


class ObjectiveMisnamed(ObjectiveCounting):
    """Its grader reports a metric under another name than it declares."""

    name = "objective_misnamed"

    def verify(self, instance, workspace, **_):
        return VerifyResult(passed=True, metrics={"accuracy": 1.0, "err": 0.0},
                            components={"format": 1.0, "value": 1.0})


for _cls in (ObjectiveCounting, ObjectiveMisnamed):
    task_module.register_task(_cls.name, _cls)


def _graph(task_ref: str, parallelism: int = 1) -> nn.Graph:
    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work", task_ref=task_ref,
        writes=(CURRENT_ITEM,), produces=("item_scores",), parallelism=parallelism,
    ))
    graph.add(nn.Node("work", "op", call="loop_ops:record_item",
                      reads=(CURRENT_ITEM,), writes=("seen.json",), produces=("seen",)))
    graph.add(nn.Node("finish", "op", call="loop_ops:write_best",
                      writes=("best.json",), produces=("best",)))
    graph.connect("data", "finish")
    return graph


EXPECTED = {
    "alpha": {"passed": True, "score": 1.0, "metrics": {"acc": 1.0, "err": 0.0},
              "components": {"format": 1.0, "value": 1.0}, "constraints_broken": []},
    "beta": {"passed": False, "score": 0.5, "metrics": {"acc": 0.5, "err": 2.0},
             "components": {"format": 1.0, "value": 0.5}, "constraints_broken": []},
    "gamma": {"passed": False, "score": 0.0, "metrics": {"acc": 0.0, "err": 4.0},
              "components": {"format": 1.0, "value": 0.5}, "constraints_broken": ["valid"]},
}


def _objective_fields(records):
    return {r["id"]: {key: r[key] for key in EXPECTED["alpha"]} for r in records}


def _spine_workdir(graph: nn.Graph, workdir: Path) -> nn.Node:
    """A run directory as the spine lays it, and its data node as `items` reads it."""
    workdir.mkdir(parents=True, exist_ok=True)
    task_module.write_subset(workdir, "train", 0.0)
    task_module.make_manifest(workdir, train_ids=list(NAMES))
    lowering.write_declarations({"graph": graph.to_state()}, workdir)
    return items.data_node(workdir, "data")


@pytest.mark.parametrize("parallelism", [1, 3])
def test_walker_item_records_carry_metrics_and_components(tmp_path, parallelism):
    result = execute(_graph(ObjectiveCounting.name, parallelism), workdir=tmp_path)
    assert result.error is None
    assert _objective_fields(result.item_records) == EXPECTED
    gamma = next(r for r in result.item_records if r["id"] == "gamma")
    assert gamma["fail_reason"] == "broke constraint: valid"


def test_spine_item_records_carry_metrics_and_components(tmp_path):
    node = _spine_workdir(_graph(ObjectiveCounting.name), tmp_path)
    records = []
    for index in range(len(NAMES)):
        items.command_begin(node, tmp_path, index)
        records.append(items.command_end(node, tmp_path, index))
    assert _objective_fields(records) == EXPECTED


@pytest.mark.parametrize("parallelism", [1, 3])
def test_walker_a_misnamed_metric_is_the_runs_error_not_a_failed_item(tmp_path, parallelism):
    result = execute(_graph(ObjectiveMisnamed.name, parallelism), workdir=tmp_path)
    assert result.error is not None and result.error.startswith("data: ObjectiveMismatch: ")
    assert "missing acc" in result.error and "not declared accuracy" in result.error
    assert result.item_records == []


def test_spine_a_misnamed_metric_fails_the_node_not_the_item(tmp_path, monkeypatch, capsys):
    """The spine records an ``end`` that failed as a failed item through ``end --failed``,
    and fails the node when that is refused too. A mismatch is recorded in the run
    (`objective.record_mismatch`), and while the record stands ``end --failed`` refuses,
    whatever reason it is handed, for the sequential and the concurrent drain alike."""
    _spine_workdir(_graph(ObjectiveMisnamed.name), tmp_path)
    monkeypatch.setenv(items.WORKDIR_ENV, str(tmp_path))
    assert items.main(["list", "--node", "data"]) == 0
    assert items.main(["begin", "--node", "data", "--index", "0"]) == 0
    capsys.readouterr()
    assert items.main(["end", "--node", "data", "--index", "0"]) == items.MISMATCH_EXIT_CODE
    assert items.MISMATCH_EXIT_CODE not in (0, 1, items.ALL_FAIL_EXIT_CODE)
    said = capsys.readouterr().err
    assert said.startswith("ObjectiveMismatch: ") and "not declared accuracy" in said
    found = objective.recorded_mismatch(tmp_path)
    assert found["node"] == "data" and "not declared accuracy" in found["error"]
    for flags in ([], ["--concurrent"]):
        assert items.main(["end", "--node", "data", "--index", "0", "--failed",
                           "a reason that says nothing of it", *flags]) == items.MISMATCH_EXIT_CODE
        assert "not declared accuracy" in capsys.readouterr().err
    # Items that end at once: while another item's ``end`` is writing the record, this
    # item's ``end --failed`` still reads it, and refuses.
    write_text, between = Path.write_text, []

    def writing(path: Path, text: str, *args: Any, **kwargs: Any) -> int:
        if path.name.startswith(Path(objective.MISMATCH_FILE).name) and not between:
            path.write_bytes(b"")  # opened for writing, nothing in it yet
            between.append(items.main(["end", "--node", "data", "--index", "0", "--failed",
                                       "ObjectiveMismatch: said by the end that failed",
                                       "--concurrent"]))
        return write_text(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", writing)
    assert items.main(["begin", "--node", "data", "--index", "1", "--concurrent"]) == 0
    assert items.main(["end", "--node", "data", "--index", "1", "--concurrent"]) == items.MISMATCH_EXIT_CODE
    monkeypatch.setattr(Path, "write_text", write_text)
    assert between == [items.MISMATCH_EXIT_CODE]
    capsys.readouterr()
    # No record was written for the item on any call.
    facts = tmp_path / "facts.json"
    assert not facts.exists() or not json.loads(facts.read_text()).get("item_scores")
    # A new pass starts clean: a failed item is then a failed item again.
    assert items.main(["list", "--node", "data"]) == 0
    assert objective.recorded_mismatch(tmp_path) is None
    assert items.main(["begin", "--node", "data", "--index", "1"]) == 0
    assert items.main(["end", "--node", "data", "--index", "1", "--failed", "boom"]) == 0


def test_the_walker_records_the_same_mismatch_and_a_new_pass_clears_it(tmp_path):
    for parallelism in (1, 3):
        workdir = tmp_path / str(parallelism)
        execute(_graph(ObjectiveMisnamed.name, parallelism), workdir=workdir)
        found = objective.recorded_mismatch(workdir)
        assert found["node"] == "data" and "not declared accuracy" in found["error"]
    objective.record_mismatch(tmp_path / "ok", "data", "an earlier pass's")
    assert execute(_graph(ObjectiveCounting.name), workdir=tmp_path / "ok").error is None
    assert objective.recorded_mismatch(tmp_path / "ok") is None


def test_gold_feedback_zeroes_the_primary_with_the_score(tmp_path, monkeypatch):
    monkeypatch.setattr(items, "told_wrong", lambda pass_dir: 1)
    record = items.make_item_record(
        "a", VerifyResult(passed=True, metrics={"acc": 1.0, "err": 0.5},
                          components={"format": 1.0, "value": 1.0}),
        pass_dir=tmp_path, task=_Graded())
    assert record["passed"] is False and record["score"] == 0.0
    assert record["metrics"] == {"acc": 0.0, "err": 0.5}
    assert record["gold_feedback"] == {"told_wrong": 1, "passed_after": True, "score_after": 1.0}


def test_a_record_with_no_verdict_carries_no_metrics():
    failed = items.make_item_record("a", None, error=RuntimeError("boom"), task=_Graded())
    assert failed["score"] == 0.0 and "metrics" not in failed and "components" not in failed
    assert items.make_item_record("a", None, task=_Graded()) is None


# ── the contract card ──────────────────────────────────────────────────────


class _CardGraded(Task):
    name = "objective_card_task"
    metrics = {"acc": ACC, "err": ERR}
    constraints = {"valid": "the answer parses"}
    objective = Objective("acc", {"err": 2.0, "time": 30})


task_module.register_task(_CardGraded.name, _CardGraded)


class _CardMode(nn.Mode):
    name = "objective_card"

    def build(self) -> nn.Graph:
        return _graph(_CardGraded.name)

    def score(self, run: nn.RunResult) -> float:
        return 0.0


class _CardUndeclared(_CardMode):
    name = "objective_card_undeclared"

    def build(self) -> nn.Graph:
        return _graph("")


class _CardOwn(_CardUndeclared):
    name = "objective_card_own"
    metrics = {"best": Metric("the best value the run found", "maximize")}


class _CardUnscored(nn.Mode):
    name = "objective_card_unscored"
    unscored_reason = "it writes a file"

    def build(self) -> nn.Graph:
        return _graph("")


def test_the_card_shows_metrics_constraints_and_the_objective():
    from refactory_dsh.nn.contract import Contract

    card = Contract.from_mode(_CardMode, "pack")
    assert card.to_dict()["metrics"] == {
        "acc": {"direction": "maximize", "components": ["format", "value"]},
        "err": {"direction": "minimize", "components": []}}
    assert card.to_dict()["constraints"] == ["valid"]
    assert card.to_dict()["objective"] == {"primary": "acc", "limits": {"err": 2.0, "time": 30}}
    assert ("Scored: yes\n\n"
            "Metrics:\n  acc: maximize (components: format, value)\n  err: minimize\n\n"
            "Constraints:\n  valid\n\n"
            "Objective:\n  maximize acc; limits: err 2, time 30\n\n"
            "Version: ") in card.to_plain()
    own = Contract.from_mode(_CardOwn, "pack")
    assert ("Metrics:\n  best: maximize\n\nConstraints:\n  (none)\n\n"
            "Objective:\n  maximize best; no limits\n") in own.to_plain()


def test_a_scored_mode_that_declares_nothing_says_so_and_an_unscored_one_says_nothing():
    from refactory_dsh.nn.contract import Contract

    undeclared = Contract.from_mode(_CardUndeclared, "pack")
    assert "Scored: yes\n\nMetrics:\n  undeclared\n\nVersion: " in undeclared.to_plain()
    assert not {"metrics", "constraints", "objective"} & set(undeclared.to_dict())
    unscored = Contract.from_mode(_CardUnscored, "pack")
    assert "Metrics:" not in unscored.to_plain() and "Objective:" not in unscored.to_plain()


def test_what_is_declared_is_part_of_the_cards_hash_and_its_change_is_classified():
    import dataclasses

    from refactory_dsh.nn import contract

    card = contract.Contract.from_mode(_CardMode, "pack")

    def with_measures(**changes: Any) -> Any:
        return dataclasses.replace(card, measures={**card.measures, **changes})

    canonical = contract._canonical(card.mode_id, card.takes, card.gives, card.item,
                                    card.needs, card.scored)
    assert not {"metrics", "constraints", "objective"} & set(canonical), (
        "a card that declares nothing hashes as it did")
    declared = contract._canonical(card.mode_id, card.takes, card.gives, card.item,
                                   card.needs, card.scored, card.measures)
    assert declared["objective"] == card.measures["objective"] and declared != canonical
    assert contract.classify(card, card) == ("same", [])
    limits = with_measures(objective={"primary": "acc", "limits": {}})
    assert contract.classify(card, limits) == (
        "compatible", ["declared metrics, constraints or limits changed"])
    other = with_measures(objective={"primary": "f1", "limits": {}})
    assert contract.classify(card, other) == ("breaking", ["primary metric changed: acc -> f1"])


def test_a_shielded_modes_declaration_is_read_behind_the_shield(monkeypatch):
    """The stand-in answers what its package's Tasks declare; the card and the outer loop
    both take it from there, never by importing the Task here."""
    from refactory_dsh.nn.contract import Contract
    from refactory_dsh.shielded_package import CARD_ITEM_ATTRIBUTE

    declared = objective.declaration(_CardGraded)
    answer = {"fields": ["question"], "objective": declared.to_dict()}
    shielded = type("Shielded", (_CardMode,), {
        "name": "objective_card_shielded",
        "build": lambda self: _graph("refactory_packages.nowhere.tasks:Hidden"),
        CARD_ITEM_ATTRIBUTE: classmethod(lambda cls: dict(answer))})
    assert objective.of_mode(shielded, shielded().state_dict()) == declared
    card = Contract.from_mode(shielded, "pack")
    assert card.item == {"fields": ["question"]}
    assert card.measures == objective.card(declared)
    answer["objective"] = None
    assert objective.of_mode(shielded, shielded().state_dict()) is None


# ── a Task built on a scorer that says what it measures ────────────────────


class _OneRow(tasks_module.Dataset):
    inputs = ("q",)
    answer = "answer"

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"id": "a", "q": "1+1", "answer": "2"}


def test_a_task_card_measures_what_its_built_in_scorer_declares():
    """A no-code card has no class to declare on: its built-in scorer says what it
    measures, so a mode bound to the card can be optimized."""
    card = task_module.load_task(str(Path(__file__).parent / "fixtures/card_probe/task.toml"))
    declared = declaration(card)
    assert list(declared.metrics) == ["exact_match"] and declared.primary == "exact_match"
    for scorer, name in ((tasks_module.exact_match, "exact_match"),
                         (tasks_module.answer_match, "answer_match"),
                         (tasks_module.numeric_close, "numeric_close")):
        built = tasks_module.Task(_OneRow(), scorer=scorer)
        assert list(declaration(built).metrics) == [name]
        verdict = built._scorer_fn({"answer": "2"}, tasks_module.ScorerOutput("2", {}))
        assert objective.graded(built, verdict)["metrics"] == {name: 1.0}
    import functools

    loose = tasks_module.Task(_OneRow(), scorer=functools.partial(
        tasks_module.numeric_close, abs_tol=0.5))
    assert list(declaration(loose).metrics) == ["numeric_close"]


def test_a_scorer_of_your_own_may_declare_and_a_tasks_own_declaration_wins():
    def scorer(item, output):  # type: ignore[no-untyped-def]
        return 1.0

    assert declaration(tasks_module.Task(_OneRow(), scorer=scorer)) is None
    scorer.metrics = {"right": Metric("1 when right", "maximize")}
    assert declaration(tasks_module.Task(_OneRow(), scorer=scorer)).primary == "right"

    class Own(tasks_module.Task):
        metrics = {"acc": ACC}

    assert declaration(Own(_OneRow(), scorer=tasks_module.exact_match)).primary == "acc"


def test_a_fused_nodes_component_tasks_are_graded_the_same_way(tmp_path):
    """Each component Task of a fused data node grades its own folder of the pass: its
    record carries its metrics, and a mismatch is raised, not skipped."""
    node = nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                   provenance={"component_task_refs": {"first": ObjectiveCounting.name}})
    (tmp_path / "first").mkdir()
    found = items.score_component_tasks(node, tmp_path, {"id": "beta"})
    assert found == {"first": {"id": "beta", **EXPECTED["beta"]}}
    wrong = nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                    provenance={"component_task_refs": {"first": ObjectiveMisnamed.name}})
    with pytest.raises(ObjectiveMismatch, match="not declared accuracy"):
        items.score_component_tasks(wrong, tmp_path, {"id": "beta"})


def test_a_modes_declaration_is_read_from_its_tasks_class_without_building_the_task():
    """A mode's card, and every listing of modes, ask what it measures: a Task may load
    its whole dataset when built, so a Task whose class declares is never built for it."""
    built: list[str] = []

    class Heavy(Task):
        name = "objective_heavy"
        metrics = {"acc": ACC}

        def __init__(self) -> None:
            built.append("built")
            raise AssertionError("the card built the Task")

    globals()["_Heavy"] = Heavy
    state = {"graph": _graph(f"{__name__}:_Heavy").to_state()}
    assert objective.of_mode(nn.Mode, state).primary == "acc" and built == []


def test_a_task_module_that_cannot_be_imported_says_the_imports_own_error():
    """As a card always said it: the import's error, not a sentence wrapped around it."""
    state = {"graph": _graph("objective_no_such_module.tasks:Missing").to_state()}
    with pytest.raises(ModuleNotFoundError, match="^No module named 'objective_no_such_module'$"):
        objective.of_mode(nn.Mode, state)
