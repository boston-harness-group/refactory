"""Task objectives in the outer loop (docs/objectives.md): the declaration a run resolves,
limits and feasibility at every place a candidate is chosen, and the report. Each test
fails when the rule it names is removed."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import adopt, nn, objective, profiles
from refactory_dsh import task as task_module
from refactory_dsh.loop import Loop, LoopConfig, LoopError
from refactory_dsh.loop.config import _candidate_rank_key, feasible, pick
from refactory_dsh.objective import Metric, Objective
from refactory_dsh.objective import for_run as REAL_FOR_RUN  # before conftest's stand-in
from refactory_dsh.optim import Candidate
from refactory_dsh.outerloop import ValidationGate
from refactory_dsh.task import Task, TaskInstance, VerifyResult

from test_skillopt import MODE_ID, TEST_IDS, TRAIN_IDS, VAL_IDS, _patch_mode, _write_parts
from test_validation_selection import Scripted, _level

TASK_REF = "objective_loop_task"


class LevelTask(Task):
    """Grades every item of a part the same, by the candidate's level: ``SCRIPT[part]
    [level]`` is ``(acc, err)``; a level a part does not list scores ``(0.0, 0.0)``."""

    name = TASK_REF
    metrics = {
        "acc": Metric("1 when the answer is right", "maximize",
                      {"exact": "1 when the answer matches exactly"}),
        "err": Metric("how far the answer is off", "minimize"),
    }
    constraints = {"parses": "the answer parses"}
    SCRIPT: dict[str, dict[int, tuple[float, float]]] = {}
    #: Levels whose every item breaks the ``parses`` constraint.
    BROKEN: set[int] = set()

    def instances(self, **_: Any) -> list[TaskInstance]:
        return [TaskInstance(id=item) for item in TRAIN_IDS + VAL_IDS + TEST_IDS]

    def verify(self, instance: TaskInstance, workspace: Path, *, part: str | None = None,
               seed: int | None = None) -> VerifyResult:
        level = int(json.loads((Path(workspace) / "level.json").read_text())["level"])
        acc, err = LevelTask.SCRIPT.get(part or "train", {}).get(level, (0.0, 0.0))
        return VerifyResult(passed=acc >= 1.0, metrics={"acc": acc, "err": err},
                            components={"exact": acc},
                            constraints_broken=("parses",) if level in LevelTask.BROKEN else ())


task_module.register_task(TASK_REF, LevelTask)


class LevelMode(nn.Mode):
    """One data pass bound to `LevelTask`; the ``level`` knob names the candidate."""

    name = "objective_level"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {"level": nn.Knob(0, "int", lo=0, hi=99, description="a level")}

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="work", subgraph_exit="work",
                          task_ref=TASK_REF, writes=("current_item.json",),
                          produces=("item_scores",)))
        graph.add(nn.Node("work", "op", call="loop_ops:record_level",
                          reads=("current_item.json",), writes=("level.json",),
                          produces=("level",), knobs=("level",)))
        graph.add(nn.Node("finish", "op", call="loop_ops:write_best",
                          writes=("best.json",), produces=("best",)))
        graph.connect("data", "finish")
        return graph

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


def _script(monkeypatch: Any, train: dict[int, tuple[float, float]],
            val: dict[int, tuple[float, float]] | None = None,
            test: dict[int, tuple[float, float]] | None = None) -> None:
    monkeypatch.setattr(LevelTask, "SCRIPT", {"train": train, "val": val or {}, "test": test or {}})


def _config(tmp_path: Path, *, val: bool = True, test: bool = False, **overrides: Any) -> LoopConfig:
    settings: dict[str, Any] = dict(
        epochs=2, batch_size=1, optimizer="random", seed=7, runs_root=tmp_path / "run",
        allowed_ops=("set_knob",), max_evaluations=200, holdout=0.0)
    if val:
        settings["parts_manifest"] = str(_write_parts(tmp_path, test=test))
    settings.update(overrides)
    return LoopConfig(**settings)


def _run(tmp_path: Path, monkeypatch: Any, plan: list[list[tuple[int, int]]], *,
         mode: type[nn.Mode] = LevelMode, **overrides: Any):
    """The default loop on the toy mode, one scripted round of ``(parent level, child
    level)`` moves per epoch."""
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    with _patch_mode(mode):
        loop = Loop(MODE_ID, _config(tmp_path, **overrides), project=Path("."))
        loop.optimizer = Scripted(plan)
        report = loop.run()
    return loop, report


def _events(loop: Loop, name: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (loop.root / "journal.jsonl").read_text().splitlines()
            if line.strip()]
    return [row for row in rows if row.get("event") == name]


def _by_level(loop: Loop) -> dict[int, Candidate]:
    return {_level(c): c for c in loop.population}


def _limits(**limits: float) -> dict[str, Any]:
    return {"limits": dict(limits)}



# ── the run's objective: resolved, refused, recorded, kept ─────────────────


class Undeclared(nn.Mode):
    """A scored mode that declares nothing about what its score measures."""

    name = "objective_undeclared"

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node("finish", "op", call="loop_ops:write_best",
                          writes=("best.json",), produces=("best",)))
        return graph

    def score(self, run: nn.RunResult) -> float:
        return 1.0


class Declared(Undeclared):
    name = "objective_declared"
    metrics = {"best": Metric("the best value the run found", "maximize")}


@pytest.mark.undeclared_refused
def test_the_loop_refuses_a_mode_that_declares_no_metrics(tmp_path, monkeypatch):
    with _patch_mode(Undeclared), pytest.raises(LoopError) as refused:
        Loop(MODE_ID, _config(tmp_path, val=False), project=Path(".")).init()
    assert "declares no metrics" in str(refused.value)
    assert 'metrics = {"<name>": Metric(' in str(refused.value), "the refusal says what to add"
    assert "docs/objectives.md" in str(refused.value)


@pytest.mark.undeclared_refused
def test_a_mode_with_no_data_pass_declares_on_itself(tmp_path, monkeypatch):
    with _patch_mode(Declared):
        loop = Loop(MODE_ID, _config(tmp_path, val=False), project=Path("."))
        loop.init()
    assert loop.declared.primary == "best" and loop.declared.per_item is False


@pytest.mark.undeclared_refused
def test_a_task_bound_mode_takes_its_tasks_declaration(tmp_path, monkeypatch):
    with _patch_mode(LevelMode):
        loop = Loop(MODE_ID, _config(tmp_path), project=Path("."))
        loop.init()
    assert loop.declared.primary == "acc" and loop.declared.per_item is True
    assert set(loop.declared.metrics) == {"acc", "err"}
    assert dict(loop.declared.constraints) == {"parses": "the answer parses"}


def test_tasks_of_one_mode_declare_the_same_metrics_and_objective():
    class Other(LevelTask):
        name = "objective_loop_other"
        metrics = {"f1": Metric("f1", "maximize")}

    class Bare(Task):
        name = "objective_loop_bare"

    for cls in (Other, Bare):
        task_module.register_task(cls.name, cls)

    def state(*refs: str) -> dict[str, Any]:
        graph = nn.Graph()
        for index, ref in enumerate(refs):
            graph.add(nn.Node(f"data{index}", "data", subgraph_entry=f"w{index}",
                              subgraph_exit=f"w{index}", task_ref=ref))
            graph.add(nn.Node(f"w{index}", "op", call="loop_ops:noop"))
        return {"graph": graph.to_state()}

    assert objective.of_mode(nn.Mode, state(TASK_REF, TASK_REF)).primary == "acc"
    with pytest.raises(objective.ObjectiveError, match="different metrics or objectives"):
        objective.of_mode(nn.Mode, state(TASK_REF, Other.name))
    with pytest.raises(objective.ObjectiveError, match="objective_loop_bare.*declares no metrics"):
        objective.of_mode(nn.Mode, state(TASK_REF, Bare.name))
    assert objective.of_mode(nn.Mode, state(Bare.name)) is None


def test_a_run_sets_limits_only_and_records_them_resolved(tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    loop, _ = _run(tmp_path, monkeypatch, [], epochs=1, objective=_limits(err=2.0))
    assert dict(loop.declared.objective.limits) == {"err": 2.0}
    assert loop.declared.primary == "acc", "the primary stays the Task's"
    assert json.loads((loop.root / "config.json").read_text())["objective"] == _limits(err=2.0)
    # With none set, the Task's own limits (none here) are what is recorded.
    other, _ = _run(tmp_path / "plain", monkeypatch, [], epochs=1)
    assert json.loads((other.root / "config.json").read_text())["objective"] == _limits()


@pytest.mark.parametrize("setting, said", [
    ({"primary": "err"}, "primary metric is its Task's"),
    ({"limits": {"err": 1}, "primary": "acc"}, "primary metric is its Task's"),
    ({"limits": ["err"]}, "primary metric is its Task's"),
    ({"limits": {"err": "low"}}, "must be a number"),
])
def test_a_profile_objective_other_than_limits_is_refused(setting, said):
    with pytest.raises(profiles.ProfileError, match=said):
        profiles.normalize({"objective": setting})
    assert profiles.normalize({"objective": _limits(time=30)})["objective"] == _limits(time=30)


def test_a_limit_on_a_metric_the_task_does_not_declare_is_refused(tmp_path, monkeypatch):
    with _patch_mode(LevelMode), pytest.raises(LoopError, match="'speed' names no declared"):
        Loop(MODE_ID, _config(tmp_path, objective=_limits(speed=1)), project=Path(".")).init()


def test_a_resume_keeps_the_recorded_objective_and_refuses_another(tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0), 1: (0.6, 1.0)}, {0: (0.5, 1.0), 1: (0.6, 1.0)})
    _run(tmp_path, monkeypatch, [], epochs=1, objective=_limits(err=2.0))
    # Left out: the recorded limits hold, whatever the Task's defaults now are.
    kept, _ = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=2, resume=True)
    assert kept.config.objective == _limits(err=2.0)
    assert dict(kept.declared.objective.limits) == {"err": 2.0}
    with pytest.raises(LoopError, match="started with objective .*resume asks for objective"):
        _run(tmp_path, monkeypatch, [], epochs=2, resume=True, objective=_limits(err=9.0))
    with pytest.raises(LoopError, match="started with objective"):
        _run(tmp_path, monkeypatch, [], epochs=2, resume=True, objective=_limits(time=1.0))


def test_a_run_started_before_modes_declared_metrics_resumes_as_it_ran(tmp_path, monkeypatch):
    """Its ``config.json`` records no objective: it is not refused for declaring none."""
    _run(tmp_path, monkeypatch, [], mode=Undeclared, val=False, epochs=1)
    saved = tmp_path / "run" / "config.json"
    config = json.loads(saved.read_text())
    config.pop("objective")
    saved.write_text(json.dumps(config))
    monkeypatch.setattr(objective, "for_run", REAL_FOR_RUN)
    loop, report = _run(tmp_path, monkeypatch, [], mode=Undeclared, val=False, epochs=1,
                        resume=True)
    assert loop.declared is None and "objective" not in report
    # A new run of the same mode is refused.
    with pytest.raises(LoopError, match="declares no metrics"):
        _run(tmp_path / "new", monkeypatch, [], mode=Undeclared, val=False, epochs=1)


# ── what an evaluation records, and what stops the run ─────────────────────


def test_every_evaluation_records_each_metrics_mean_per_item(tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.75, 3.0)}, {0: (1.0, 5.0)})
    loop, _ = _run(tmp_path, monkeypatch, [], epochs=1, test=True)
    train = _events(loop, "score")[0]["measurements"]["metric_means"]
    assert (train["acc"], train["err"], train["cost"]) == (0.5, 1.0, None)
    assert isinstance(train["time"], float)
    by_part = {r["part"]: r["result"]["metric_means"] for r in _events(loop, "part_result")}
    assert (by_part["val"]["acc"], by_part["val"]["err"]) == (0.75, 3.0)
    assert (by_part["test"]["acc"], by_part["test"]["err"]) == (1.0, 5.0)


def test_a_broken_constraint_scores_the_item_zero_in_the_run(tmp_path, monkeypatch):
    _script(monkeypatch, {0: (1.0, 0.0)}, {0: (1.0, 0.0)})
    monkeypatch.setattr(LevelTask, "BROKEN", {0})
    loop, _ = _run(tmp_path, monkeypatch, [], epochs=1)
    seed = loop.population[0]
    assert seed.score == 0.0
    records = loop._train_item_records[seed.id]
    assert all(r["constraints_broken"] == ["parses"] and not r["passed"] for r in records)


@pytest.mark.parametrize("limit", ["cost", "time"])
def test_a_limit_the_run_cannot_measure_stops_it_at_the_first_evaluation(
        tmp_path, monkeypatch, limit):
    """The walker here reports no cost; with no item reporting its time there is none."""
    from refactory_dsh import items

    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    monkeypatch.setattr(items, "item_duration", lambda pass_dir: None)
    with pytest.raises(LoopError, match=f"limits '{limit}', which this run cannot measure"):
        _run(tmp_path, monkeypatch, [], epochs=1, objective=_limits(**{limit: 100.0}))


def test_a_time_limit_is_measured_from_the_items_own_times(tmp_path, monkeypatch):
    from refactory_dsh import items

    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    monkeypatch.setattr(items, "item_duration", lambda pass_dir: 4.0)
    loop, report = _run(tmp_path, monkeypatch, [], epochs=1, objective=_limits(time=3.0))
    assert loop.population[0].infeasible == [{"limit": "time", "value": 4.0, "bound": 3.0}]
    assert report["no_feasible_candidate"] is True


def test_a_score_that_is_not_the_items_mean_is_refused_for_a_task_bound_mode(
        tmp_path, monkeypatch):
    class Padded(LevelMode):
        def score(self, run: nn.RunResult) -> float:
            return super().score(run) + 0.1

    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    with pytest.raises(LoopError, match=r"score\(\) returned 0.6 .*'acc' values average 0.5"):
        _run(tmp_path, monkeypatch, [], mode=Padded, epochs=1)


def test_a_grader_that_reports_other_names_stops_the_whole_run(tmp_path, monkeypatch):
    monkeypatch.setattr(LevelTask, "verify", lambda self, instance, workspace, **_: VerifyResult(
        passed=True, metrics={"accuracy": 1.0, "err": 0.0}, components={"exact": 1.0}))
    with pytest.raises(LoopError, match="ObjectiveMismatch: .*not declared accuracy"):
        _run(tmp_path, monkeypatch, [], epochs=1)


# ── feasibility, in one place ──────────────────────────────────────────────


def _cand(name: str, *, score: float = 0.5, infeasible: bool = False) -> Candidate:
    candidate = Candidate.from_state({"graph": {"nodes": {}}, "knobs": {"n": {"value": name}}})
    candidate.score, candidate.evaluated = score, True
    if infeasible:
        candidate.infeasible = [{"limit": "err", "value": 3.0, "bound": 2.0}]
    return candidate


def test_the_rank_key_puts_every_feasible_candidate_first():
    low, high = _cand("low", score=0.1), _cand("high", score=0.9, infeasible=True)
    assert feasible(low) and not feasible(high)
    ranked = sorted([high, low], key=lambda c: _candidate_rank_key(c, 0, None, val_score=c.score))
    assert ranked == [low, high], "a feasible 0.1 ranks before an infeasible 0.9"
    assert sorted([high, low], key=lambda c: _candidate_rank_key(c, 0, None)) == [low, high]
    assert pick([low, high]) is low
    assert pick([high]) is None and pick([]) is None, "an infeasible first means none is feasible"
    assert "infeasible" not in low.describe()
    assert high.describe()["infeasible"] == [["err", 3.0, 2.0]]


class _ValRun:
    """The Run methods the gate calls: each candidate's val score, and the candidates
    the run holds by id."""

    def __init__(self, *scored: tuple[Candidate, float]) -> None:
        self.scores = {c.id: score for c, score in scored}
        self.population = {c.id: c for c, _score in scored}

    def evaluate(self, candidate: Candidate, *, part: str = "train", seed: Any = None) -> Candidate:
        return candidate

    def val_scores(self, candidate: Candidate) -> list[dict[str, Any]]:
        return [{"score": self.scores[candidate.id]}]

    def candidate(self, candidate_id: str) -> Candidate | None:
        return self.population.get(candidate_id)

    def log(self, message: str) -> None:
        pass


def test_the_gate_never_accepts_an_infeasible_candidate():
    seed, bad, good = _cand("seed"), _cand("bad", infeasible=True), _cand("good")
    run = _ValRun((seed, 0.5), (bad, 0.9), (good, 0.6))
    gate = ValidationGate()
    gate.start(run, seed)
    verdict = gate.judge(run, bad)
    assert not verdict.accepted and verdict.score == 0.9
    assert (gate.current_id, gate.best_id) == (seed.id, seed.id)
    assert not gate.eligible(bad) and gate.eligible(good) and gate.eligible(None)
    assert gate.judge(run, good).accepted and gate.best_id == good.id
    # Against a named incumbent too.
    assert not gate.judge(run, bad, against=seed).accepted


def test_a_round_never_picks_an_infeasible_winner():
    seed, bad, good = _cand("seed"), _cand("bad", infeasible=True), _cand("good")
    run = _ValRun((seed, 0.5), (bad, 0.9), (good, 0.6))
    gate = ValidationGate()
    gate.start(run, seed)
    accepted, rejected = gate.judge_round(run, [bad, good])
    assert accepted == [good] and rejected == [bad]
    assert (gate.current_id, gate.best_id) == (good.id, good.id)
    # With only the infeasible one beating the bar, nothing is accepted.
    lone = ValidationGate()
    lone.start(run, seed)
    assert lone.judge_round(run, [bad]) == ([], [bad]) and lone.current_id == seed.id


def test_an_eligible_candidate_replaces_an_ineligible_incumbent_whatever_it_scored():
    """The start is over a limit: a candidate within them takes its place with a lower
    score, by `judge` (the current one, or a named one) and by `judge_round`; after
    that the usual strict improvement holds again."""
    seed, lower, lowest = _cand("seed", infeasible=True), _cand("lower"), _cand("lowest")
    run = _ValRun((seed, 0.9), (lower, 0.8), (lowest, 0.7))
    gate = ValidationGate()
    assert gate.start(run, seed) == 0.9
    verdict = gate.judge(run, lower)
    assert verdict.accepted and verdict.best
    assert (gate.current_id, gate.best_id, gate.best_score) == (lower.id, lower.id, 0.8)
    assert not gate.judge(run, lowest).accepted, "0.7 does not beat an eligible 0.8"
    assert gate.judge(run, lowest, against=seed).accepted, "the named incumbent is not eligible"

    rounds = ValidationGate()
    rounds.start(run, seed)
    accepted, rejected = rounds.judge_round(run, [lowest, lower])
    assert accepted == [lower] and rejected == [lowest], "of those within the limits, the best"
    assert (rounds.current_id, rounds.best_id) == (lower.id, lower.id)


def test_offer_carry_and_adopt_refuse_an_infeasible_candidate():
    seed, bad = _cand("seed"), _cand("bad", infeasible=True)
    run = _ValRun((seed, 0.5), (bad, 0.9))
    gate = ValidationGate()
    gate.start(run, seed)
    assert not gate.offer_best(bad.id, 0.9, run=run) and gate.best_id == seed.id
    gate.carry(bad, remember=True)
    assert gate.current_id == seed.id and bad.id not in gate.cache
    gate.adopt(bad.id, 0.9, run=run)
    assert (gate.current_id, gate.best_id, gate.best_score) == (seed.id, seed.id, 0.5)
    # An eligible one offered replaces a best that is not, whatever either scored.
    over = ValidationGate()
    over.start(run, bad)
    assert over.offer_best(seed.id, 0.5, run=run) and over.best_id == seed.id
    # The gate keeps no feasibility of its own: its state is what it was.
    assert set(gate.state_dict()) == {"val_cache", "current_candidate_id", "current_score",
                                      "best_candidate_id", "best_score"}


# ── every place a candidate is chosen ──────────────────────────────────────

#: Seed (level 0) within the limit; level 1 scores higher and breaks it.
OVER = {0: (0.5, 1.0), 1: (0.9, 3.0), 2: (0.6, 1.0)}
LIMIT = {"limits": {"err": 2.0}}


def test_checkpoint_does_not_apply_a_candidate_that_broke_a_limit_on_train(tmp_path, monkeypatch):
    _script(monkeypatch, OVER, OVER)
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1)], [(0, 2)]], objective=LIMIT)
    by_level = _by_level(loop)
    assert by_level[1].infeasible == [{"limit": "err", "value": 3.0, "bound": 2.0}]
    assert [e["applied"] for e in _events(loop, "checkpoint")] == [None, by_level[2].id]
    assert by_level[1].id not in loop._gate().cache, "it was never rolled out on val"
    assert report["best"]["id"] == by_level[2].id and report["best_score"] == pytest.approx(0.6)


def test_without_the_limit_the_same_candidate_wins(tmp_path, monkeypatch):
    """No limits is today's behaviour: the higher score is applied and is the best."""
    _script(monkeypatch, OVER, OVER)
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1)
    assert report["best"]["id"] == _by_level(loop)[1].id and not _by_level(loop)[1].infeasible
    assert "no_feasible_candidate" not in report and "limits" not in report


@pytest.mark.parametrize("selection", ["single", "pool", "paired"])
def test_the_val_gate_rejects_a_higher_scoring_candidate_that_broke_a_limit(
        tmp_path, monkeypatch, selection):
    _script(monkeypatch, {0: (0.0, 1.0), 1: (1.0, 1.0)}, {0: (0.0, 1.0), 1: (1.0, 3.0)})
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, selection=selection,
                        objective=LIMIT)
    seed, child = _by_level(loop)[0], _by_level(loop)[1]
    assert child.infeasible and child.id in loop._gate_rejected
    assert loop._gate().best_id == seed.id and report["best"]["id"] == seed.id
    # The same candidate within the limit is accepted, so the limit is what refused it.
    _script(monkeypatch, {0: (0.0, 1.0), 1: (1.0, 1.0)}, {0: (0.0, 1.0), 1: (1.0, 1.0)})
    free, report = _run(tmp_path / "free", monkeypatch, [[(0, 1)]], epochs=1,
                        selection=selection, objective=LIMIT)
    assert report["best"]["id"] == _by_level(free)[1].id


def test_the_pool_cut_never_lets_an_infeasible_tie_in(tmp_path, monkeypatch):
    """Pool of one: the seed (val 0.5, feasible) holds it; a candidate over the limit
    with a higher val score ranks after it and is not tied in at the edge."""
    _script(monkeypatch, {0: (0.5, 1.0), 1: (0.9, 1.0)}, {0: (0.5, 1.0), 1: (0.9, 3.0)})
    loop, _ = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, selection="pool", pool_size=1,
                   objective=LIMIT)
    assert [_level(c) for c in loop._judged_ranked()] == [0, 1], "feasible first"
    assert [_level(c) for c in loop._pool()] == [0]


def test_without_a_val_part_the_train_ranking_puts_the_infeasible_last(tmp_path, monkeypatch):
    _script(monkeypatch, OVER)
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, val=False, objective=LIMIT)
    assert [_level(c) for c in loop.leaderboard()] == [0, 1]
    assert report["best"]["id"] == _by_level(loop)[0].id
    assert [row.get("infeasible") for row in report["leaderboard"]] == [None, [["err", 3.0, 2.0]]]
    assert "| limits broken |" in (loop.root / "report.md").read_text()
    assert adopt.best(loop.root)["candidate"] == _by_level(loop)[0].id


def test_a_strategys_own_ranking_puts_the_infeasible_last_too(tmp_path, monkeypatch):
    """A strategy other than the default ranks by train score alone: feasible first."""
    _script(monkeypatch, OVER)
    loop, _ = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, val=False, objective=LIMIT)
    monkeypatch.setattr(loop.config, "strategy", "another")
    assert [_level(c) for c in loop.leaderboard()] == [0, 1]
    assert pick(loop.leaderboard()) is _by_level(loop)[0]


def test_a_task_that_cannot_be_loaded_is_said_as_such(tmp_path, monkeypatch):
    class Unbound(LevelMode):
        def build(self) -> nn.Graph:
            graph = super().build()
            graph.nodes["data"] = graph.nodes["data"].with_field("task_ref", "objective_no_such_task")
            return graph

    with _patch_mode(Unbound), pytest.raises(LoopError, match="cannot load task: no Task named"):
        Loop(MODE_ID, _config(tmp_path, val=False), project=Path(".")).init()


@pytest.mark.parametrize("val", [True, False])
def test_when_no_candidate_met_the_limits_the_report_says_so_and_adopt_refuses(
        tmp_path, monkeypatch, val):
    _script(monkeypatch, {0: (0.5, 3.0), 1: (0.9, 4.0)}, {0: (0.5, 3.0), 1: (0.9, 4.0)})
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, val=val, objective=LIMIT)
    assert report["no_feasible_candidate"] is True and report["best"] is None
    assert report["exit_ok"] is False and report["error"] == "no candidate met the limits"
    assert "**No candidate met the limits**" in (loop.root / "report.md").read_text()
    with pytest.raises(adopt.AdoptionError, match="no candidate met the limits"):
        adopt.best(loop.root)


def test_limits_are_not_applied_on_test_whose_values_are_reported(tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.5)}, {0: (0.5, 9.0)})
    loop, report = _run(tmp_path, monkeypatch, [], epochs=1, test=True, objective=LIMIT)
    seed = loop.population[0]
    assert not seed.infeasible and report["best"]["id"] == seed.id
    (on_test,) = [r["result"] for r in _events(loop, "part_result") if r["part"] == "test"]
    assert on_test["metric_means"]["err"] == 9.0 and "infeasible" not in on_test
    assert report["limits"] == [{"limit": "err", "bound": 2.0, "train": 1.0, "val": 1.5,
                                 "test": 9.0}]
    assert "| err | 2 | 1 | 1.5 | 9 |" in (loop.root / "report.md").read_text()


def test_the_report_shows_the_items_passed_beside_the_score(tmp_path, monkeypatch):
    """A Task may score an item it does not pass (a share of it right): the report says
    how many items the winner passed on each part, beside its score."""
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)}, {0: (1.0, 1.0)})
    loop, report = _run(tmp_path, monkeypatch, [], epochs=1, test=True)
    assert report["best_score"] == 0.5
    assert report["items_passed"] == {"val": [0, len(VAL_IDS)], "test": [len(TEST_IDS), len(TEST_IDS)]}
    head = (loop.root / "report.md").read_text().split("## Held-out audit")[0]
    assert (f"Items the winner passed (the Task's own verdict, beside the score): val 0 of "
            f"{len(VAL_IDS)}, test {len(TEST_IDS)} of {len(TEST_IDS)}.") in head


def test_the_report_header_states_the_objective(tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    loop, report = _run(tmp_path, monkeypatch, [], epochs=1, objective=LIMIT)
    assert report["objective"] == {"primary": "acc", "description": "1 when the answer is right",
                                   "limits": {"err": 2.0}}
    head = (loop.root / "report.md").read_text().split("## Held-out audit")[0]
    assert "Objective: maximize `acc` (1 when the answer is right); limits: `err` 2." in head
    plain, _ = _run(tmp_path / "plain", monkeypatch, [], epochs=1)
    assert "Objective: maximize `acc` (1 when the answer is right); no limits." in (
        plain.root / "report.md").read_text()


def test_a_replayed_run_flags_the_same_candidates(tmp_path, monkeypatch):
    """Level 1 is within the limit on train and over it on val; level 2 the other way
    round, so it is feasible: where a candidate was scored on val, val decides."""
    _script(monkeypatch, {0: (0.5, 1.0), 1: (0.9, 1.0), 2: (0.4, 3.0)},
            {0: (0.5, 1.0), 1: (0.9, 3.0), 2: (0.4, 1.0)})
    loop, _ = _run(tmp_path, monkeypatch, [[(0, 1)], [(0, 2)]], objective=LIMIT)
    flagged = {level: c.infeasible for level, c in _by_level(loop).items()}
    assert flagged == {0: [], 1: [{"limit": "err", "value": 3.0, "bound": 2.0}], 2: []}
    assert _events(loop, "score")[2]["measurements"]["infeasible"], "level 2 broke it on train"
    with _patch_mode(LevelMode):
        again = Loop(MODE_ID, _config(tmp_path, objective=LIMIT, resume=True), project=Path("."))
        again.init()
    assert {level: c.infeasible for level, c in _by_level(again).items()} == flagged
    assert _by_level(loop)[1].id in {e["id"] for e in _events(loop, "feasibility")
                                    if e["infeasible"]}


def test_gepa_never_names_a_program_over_a_limit_as_its_result():
    from refactory_packages.gepa.pareto import ProgramPool

    pool = ProgramPool()
    pool.add("seed", [None], {"a": 0.5}, discovered_at=0)
    pool.add("over", [0], {"a": 0.9}, discovered_at=1)
    assert pool.best() == 1
    assert pool.best([0]) == 0, "of the programs within the limits only"
    assert pool.best([]) == 1, "none within them: the report says so, not the pool"


def test_gepa_result_is_the_best_program_within_the_limits(tmp_path, monkeypatch):
    """Every program but the seed is over a limit: GEPA's result is the seed, though
    another program has the highest Pareto mean."""
    import gepa_ops
    from test_gepa import _run as run_gepa

    def over_unless_seed(self: Loop, candidate: Candidate) -> None:
        candidate.infeasible = ([{"limit": "err", "value": 3.0, "bound": 2.0}]
                                if candidate.parent is not None else [])

    monkeypatch.setattr(Loop, "_settle_feasibility", over_unless_seed)
    parts = {"train": gepa_ops.TRAIN_IDS, "val": gepa_ops.VAL_IDS, "test": gepa_ops.TEST_IDS}
    strategy, report, _client, loop = run_gepa(tmp_path, parts=parts, max_rollouts=160,
                                               options={"max_metric_calls": 120})
    seed = loop.population[0]
    assert strategy.pool.candidate_ids[strategy.pool.best()] != seed.id
    assert strategy.best_candidate(loop.population).id == seed.id
    assert report["best"]["id"] == seed.id and strategy.gate.best_id == seed.id


def test_adopt_refuses_a_strategys_own_winner_that_broke_a_limit(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"strategy": "custom"}))
    entries = [
        {"event": "candidate", "id": "w", "state": {"graph": {}, "knobs": {}}},
        {"event": "score", "id": "w", "score": 0.9, "measurements": {}},
        {"event": "strategy_state", "state": {"best_candidate_id": "w", "val_cache": {"w": 0.9}}},
    ]
    assert adopt._strategy_winner(tmp_path, entries)["candidate"] == "w"
    over = {"event": "feasibility", "id": "w",
            "infeasible": [{"limit": "err", "value": 3.0, "bound": 2.0}]}
    with pytest.raises(adopt.AdoptionError, match="no candidate met the limits.*err 3 against 2"):
        adopt._strategy_winner(tmp_path, [*entries, over])
    # The loop's latest word holds: settled within the limits again, it may be adopted.
    within = {"event": "feasibility", "id": "w", "infeasible": []}
    assert adopt._infeasible_ids([*entries, over, within]) == {}
    assert adopt._strategy_winner(tmp_path, [*entries, over, within])["candidate"] == "w"


# ── a cached rollout and a cost limit ──────────────────────────────────────


def _cached_seed(tmp_path: Path, monkeypatch: Any, *, cost: float | None) -> Path:
    """A seed-results file from a run of the toy mode, its val trial costing ``cost``."""
    from refactory_dsh import seed_cache
    from refactory_dsh.outerloop import Run

    with _patch_mode(LevelMode):
        source = Loop(MODE_ID, _config(tmp_path / "source", epochs=1), project=Path("."))
        source.init()
        Run(_loop=source).evaluate(source.population[0], part="val")
        cache = seed_cache.export(source.root, project=Path("."))
    assert cache["parts"]["val"]["trials"][0]["cost"] is None, "the walker recorded no cost"
    cache["parts"]["val"]["trials"][0]["cost"] = cost
    path = tmp_path / "seed-results.json"
    path.write_text(json.dumps(cache))
    return path


def test_a_cached_val_rollout_carries_its_recorded_cost(tmp_path, monkeypatch):
    from refactory_dsh.outerloop import Run

    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    cache = _cached_seed(tmp_path, monkeypatch, cost=2.0)
    with _patch_mode(LevelMode):
        loop = Loop(MODE_ID, _config(tmp_path / "reuse", epochs=1, seed_results=str(cache),
                                     objective=_limits(cost=0.25)), project=Path("."))
        loop.init()
        seed = loop.population[0]
        Run(_loop=loop).evaluate(seed, part="val")
    assert [e["part"] for e in _events(loop, "seed_cache_hit")] == ["val"]
    result = loop._part_results[seed.id]["val"][0]
    assert result["metric_means"]["cost"] == pytest.approx(2.0 / len(VAL_IDS))
    assert seed.infeasible == [{"limit": "cost", "value": 0.5, "bound": 0.25}]


def test_a_cached_rollout_with_no_recorded_cost_is_not_used_under_a_cost_limit(
        tmp_path, monkeypatch):
    from refactory_dsh.outerloop import Run

    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    cache = _cached_seed(tmp_path, monkeypatch, cost=None)
    with _patch_mode(LevelMode):
        loop = Loop(MODE_ID, _config(tmp_path / "reuse", epochs=1, seed_results=str(cache),
                                     objective=_limits(cost=0.25)), project=Path("."))
        loop.init()
        # Measured here instead, where the walker reports no cost either: the run stops.
        with pytest.raises(LoopError, match="limits 'cost', which this run cannot measure"):
            Run(_loop=loop).evaluate(loop.population[0], part="val")
    assert not _events(loop, "seed_cache_hit")
    assert [e["reason"] for e in _events(loop, "seed_cache_miss")] == [
        "the objective limits cost and the cached result recorded none"]
    # Without a cost limit the same entry is used.
    with _patch_mode(LevelMode):
        free = Loop(MODE_ID, _config(tmp_path / "free", epochs=1, seed_results=str(cache)),
                    project=Path("."))
        free.init()
        Run(_loop=free).evaluate(free.population[0], part="val")
    assert [e["part"] for e in _events(free, "seed_cache_hit")] == ["val"]


# ── what the optimizer is told ─────────────────────────────────────────────


def test_the_proposer_analyst_and_memory_requests_all_carry_the_objective(tmp_path, monkeypatch):
    """A Task with a component, a constraint and a limit: the proposal request, an analyst
    request built from it and the memory pass's request state the same block."""
    from refactory_dsh.optim import analysts
    from test_optimizer_memory import Remembering

    scores = {0: (0.5, 1.0), 1: (0.75, 1.5), 2: (0.75, 1.5)}
    _script(monkeypatch, scores, scores)
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    proposer = Remembering([[(0, 1)], [(1, 2)], []])
    with _patch_mode(LevelMode):
        loop = Loop(MODE_ID, _config(tmp_path, epochs=3, selection="single", objective=LIMIT),
                    project=Path("."))
        loop.optimizer = proposer
        loop.run()
    said = objective.said(loop.declared)
    assert said == [
        "- The score is `acc`: 1 when the answer is right",
        "- The run's score is its mean over the items; higher is better.",
        "- Component `exact`, reported per item, not optimized: 1 when the answer matches exactly",
        "- Constraint `parses`: the answer parses. An item that breaks it scores 0.",
        "- Limit: `err` at most 2, as the run's mean per item (how far the answer is off).",
        "- Winners are picked by the score among the candidates within every limit; one "
        "that breaks a limit is never applied, kept or picked, whatever it scores.",
    ]
    block = "## What the score measures\n" + "\n".join(said)
    ctx = proposer.contexts[-1]
    request = ctx.render()
    record = loop._train_item_records[loop.population[0].id][0]
    asked = analysts.analyst_prompt(ctx, "failure", 1, 1, [record], "PIPE")
    assert proposer.asked, "the memory pass ran"
    for text in (request, asked, proposer.asked[0]["prompt"]):
        assert text.count(block) == 1
        # The gate's rule says what the limits do to it, in every one of them.
        assert "and it breaks no limit (a current candidate over a limit is replaced" in text
    assert "Time per item" not in request and "Compute policy" not in request


def test_where_points_are_lost_counts_what_the_grader_reported():
    from refactory_dsh.optim import request_summary

    declared = objective.declaration(type("Graded", (), {
        "metrics": {"acc": Metric("right", "maximize", {"exact": "matches", "format": "parses"}),
                    "err": Metric("off by", "minimize"), "recall": Metric("found", "maximize")},
        "constraints": {"safe": "names no person", "short": "under 100 words"},
        "objective": Objective("acc", {"err": 2.0, "recall": 0.5, "time": 30.0, "cost": 1.0})}))

    def record(item: str, passed: bool, exact: float, fmt: float, broken=()) -> dict[str, Any]:
        return {"id": item, "passed": passed, "score": exact, "metrics": {"acc": exact},
                "components": {"exact": exact, "format": fmt}, "constraints_broken": list(broken)}

    # ``a`` passes though its format is short of 1: only failing items are counted short.
    records = [record("a", True, 1.0, 0.5), record("b", False, 0.0, 1.0),
               record("c", False, 0.5, 0.0, ("safe",)), record("d", False, 0.0, 0.0, ("safe",)),
               {"id": "e", "passed": False, "score": 0.0, "error_text": "boom"}]  # no verdict
    lost = request_summary.build_points_lost(
        records, declared.to_dict(), {"err": 3.0, "recall": 0.75, "time": 12.0, "cost": None})
    assert (lost["items"], lost["failing"]) == (4, 3), "the item with no verdict is not counted"
    assert lost["components"] == [
        {"component": "exact", "short": 3, "alone": 1, "with_others": 2, "mean": 0.375},
        {"component": "format", "short": 2, "alone": 0, "with_others": 2, "mean": 0.375}]
    assert lost["constraints"] == [{"constraint": "safe", "items": 2},
                                   {"constraint": "short", "items": 0}]
    assert lost["limits"] == [
        {"limit": "err", "bound": 2.0, "value": 3.0, "within": False},
        {"limit": "recall", "bound": 0.5, "value": 0.75, "within": True},
        {"limit": "time", "bound": 30.0, "value": 12.0, "within": True},
        {"limit": "cost", "bound": 1.0, "value": None, "within": None}]
    text = "\n".join(request_summary.section_lines({"points_lost": lost}))
    assert "### Where points are lost" in text
    assert "the 4 graded train item(s) of the candidate being edited (3 failing)" in text
    assert "| `exact` | 3 | 1 | 2 | 0.375 |" in text and "| `safe` | 2 |" in text
    assert "| `err` | 2 | 3 | no |" in text and "| `cost` | 1 | n/a | n/a |" in text
    # Nothing declared, or nothing graded: no section.
    assert request_summary.build_points_lost(records, None) is None
    assert request_summary.build_points_lost(records[-1:], declared.to_dict()) is None
    assert "Where points are lost" not in "\n".join(
        request_summary.section_lines({"points_lost": None, "by_group": None}))


def test_the_request_shows_where_points_are_lost_and_each_items_components(tmp_path, monkeypatch):
    from test_gate_aware_context import Recording

    _script(monkeypatch, {0: (0.5, 1.0), 1: (0.75, 3.0)}, {0: (0.5, 1.0), 1: (0.75, 3.0)})
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    proposer = Recording([[(0, 1)], []])
    with _patch_mode(LevelMode):
        loop = Loop(MODE_ID, _config(tmp_path, objective=LIMIT), project=Path("."))
        loop.optimizer = proposer
        loop.run()
    request = proposer.contexts[-1].render()
    lost = request.split("### Where points are lost\n", 1)[1].split("\n###", 1)[0]
    assert f"the {len(TRAIN_IDS)} graded train item(s) of the candidate being edited" in lost
    assert "| `exact` |" in lost and "| 0.5 |" in lost
    assert "| `parses` | 0 |" in lost and "| `err` | 2 | 1 | yes |" in lost


def test_the_every_item_table_shows_each_items_components():
    from test_request_order import FINDINGS, _ctx as request_ctx, _many

    records = [{**r, "components": {"exact": 0.5, "format": 1.0},
                "constraints_broken": ["parses"] if index == 0 else []}
               for index, r in enumerate(_many())]
    # With the analysts' findings (no items in full) and without them: the same column.
    for ctx in (request_ctx(records, findings=FINDINGS), request_ctx(records)):
        table = ctx.render().split("### Every item\n", 1)[1]
        header, _rule, first, second = table.split("\n")[:4]
        assert "| predicted | components |" in header
        assert "| exact 0.5, format 1, broke parses |" in first
        assert "| exact 0.5, format 1 |" in second
    # A Task that reports no components adds no column.
    bare = request_ctx(_many(), findings=FINDINGS).render().split("### Every item\n", 1)[1]
    assert "components" not in bare.split("\n")[0]


# ── one winner under every selection rule ──────────────────────────────────

#: The start scores highest and breaks the limit; its child is within it.
SEED_OVER = {0: (0.9, 3.0), 1: (0.8, 1.0)}


@pytest.mark.parametrize("settings", [
    {"selection": "single"}, {"selection": "pool"}, {"selection": "paired"},
    {"selection": "checkpoint"}, {"val": False}], ids=lambda s: next(iter(s.values())) or "no val")
def test_the_same_candidates_give_the_same_winner_under_every_selection_rule(
        tmp_path, monkeypatch, settings):
    """A start over the limit and a child within it: the child wins, the report, the
    held-out audit and adopt all name it, and nothing says no candidate met the limits."""
    _script(monkeypatch, SEED_OVER, SEED_OVER)
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, objective=LIMIT, **settings)
    seed, child = _by_level(loop)[0], _by_level(loop)[1]
    assert seed.infeasible and not child.infeasible
    assert report["best"]["id"] == child.id
    assert "no_feasible_candidate" not in report and report["error"] != "no candidate met the limits"
    assert pick(loop.leaderboard()) is child
    assert report["holdout"]["winner"] == child.id
    assert adopt.best(loop.root)["candidate"] == child.id
    if settings.get("val", True):
        gate = loop._gate()
        assert (gate.current_id, gate.best_id) == (child.id, child.id)


def test_no_candidate_met_the_limits_is_said_only_when_none_evaluated_did(tmp_path, monkeypatch):
    """The winner's train run fails, so nothing can win, but the start is within the
    limits: the report says no candidate is eligible, not that none met the limits."""
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    loop, _ = _run(tmp_path, monkeypatch, [], epochs=1, val=False, objective=LIMIT)
    monkeypatch.setattr(loop, "leaderboard", lambda limit=None: [])
    report = loop.report()
    assert report["best"] is None and "no_feasible_candidate" not in report
    assert report["error"] == "no successfully evaluated candidate is eligible to win"


def test_checkpoint_tries_the_next_candidate_when_the_first_breaks_a_limit_on_val(
        tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0), 1: (0.9, 1.0), 2: (0.6, 1.0)},
            {0: (0.5, 1.0), 1: (0.9, 3.0), 2: (0.6, 1.0)})
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1), (0, 2)]], epochs=1, batch_size=2,
                        objective=LIMIT)
    by_level = _by_level(loop)
    assert by_level[1].infeasible and not by_level[2].infeasible
    assert _events(loop, "checkpoint")[0]["applied"] == by_level[2].id
    assert report["best"]["id"] == by_level[2].id


def test_a_person_rejecting_the_only_feasible_candidate_leaves_no_winner(tmp_path, monkeypatch):
    """Pool: the start is within the limit, its child scores higher on val and breaks it.
    A person rejects the start after the run. The gate's best is recomputed among the
    eligible (none), and the finished run's report, read through the one picker, names
    no winner; adopt refuses."""
    from refactory_dsh.control import Control
    from refactory_dsh.finished_control import recover_selection

    _script(monkeypatch, {0: (0.5, 1.0), 1: (0.9, 1.0)}, {0: (0.5, 1.0), 1: (0.9, 3.0)})
    loop, report = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, selection="pool",
                        objective=LIMIT)
    seed, child = _by_level(loop)[0], _by_level(loop)[1]
    assert report["best"]["id"] == seed.id and child.infeasible
    Control(loop.root).path.write_text(json.dumps(
        {"action": "reject", "target": seed.id, "at": 1.0}))
    with _patch_mode(LevelMode):
        outcome = recover_selection(loop.root, project=Path("."))
    assert outcome["gate_best"] is None and outcome["gate_current"] is None
    recovered = json.loads((loop.root / "report.json").read_text())
    assert recovered["best"] is None
    assert [row["id"] for row in recovered["leaderboard"]] == [child.id]
    with pytest.raises(adopt.AdoptionError, match="no candidate met the limits"):
        adopt.best(loop.root)


def test_the_held_out_audit_picks_as_the_report_does(tmp_path, monkeypatch):
    _script(monkeypatch, OVER)
    loop, _ = _run(tmp_path, monkeypatch, [[(0, 1)]], epochs=1, val=False, objective=LIMIT)
    seed, child = _by_level(loop)[0], _by_level(loop)[1]
    # Whatever order a board comes in, the audit's own pick is its first feasible one.
    monkeypatch.setattr(loop, "leaderboard", lambda limit=None: [child, seed])
    loop.holdout_audit = None
    assert loop.audit_holdout()["winner"] == seed.id
    assert loop.report()["best"]["id"] == seed.id, "and so is the report's"


def test_feasibility_follows_the_latest_finished_val_rollout(tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    loop, _ = _run(tmp_path, monkeypatch, [], epochs=1, objective=LIMIT)
    seed = loop.population[0]
    broke = [{"limit": "err", "value": 3.0, "bound": 2.0}]
    loop._part_results[seed.id]["val"] = [{"infeasible": broke}, {}]
    loop._settle_feasibility(seed)
    assert seed.infeasible == [], "the later rollout is within the limit"
    loop._part_results[seed.id]["val"] = [{}, {"infeasible": broke}]
    loop._settle_feasibility(seed)
    assert seed.infeasible == broke
    # A rollout a budget stopped is no rollout: the one before it holds.
    loop._part_results[seed.id]["val"] = [{"infeasible": broke}, {"budget_stopped": True}]
    loop._settle_feasibility(seed)
    assert seed.infeasible == broke
    last = _events(loop, "feasibility")[-1]
    assert (last["id"], last["infeasible"]) == (seed.id, broke)


def test_an_evaluation_that_did_not_complete_is_not_judged_against_the_limits(
        tmp_path, monkeypatch):
    _script(monkeypatch, {0: (0.5, 1.0)}, {0: (0.5, 1.0)})
    loop, _ = _run(tmp_path, monkeypatch, [], epochs=1, objective=LIMIT)
    records = [{"id": "a", "metrics": {"acc": 0.5, "err": 3.0}}]
    cut = {"complete": False, "cost": None}
    loop._limits_broken(cut, records, "train")
    assert cut["metric_means"]["err"] == 3.0 and "infeasible" not in cut
    whole = {"complete": True, "cost": None}
    loop._limits_broken(whole, records, "train")
    assert whole["infeasible"] == [{"limit": "err", "value": 3.0, "bound": 2.0}]
    # Nor is a limit it could not measure a reason to stop the run on a cut evaluation.
    loop.declared = loop.declared.with_limits({"cost": 1.0})
    loop._limits_broken({"complete": False, "cost": None}, records, "train")
    with pytest.raises(LoopError, match="limits 'cost'"):
        loop._limits_broken({"complete": True, "cost": None}, records, "train")


def test_the_pool_cut_is_mains_without_limits_and_keeps_the_infeasible_out_with_them():
    import types

    from refactory_dsh.loop.gating import _GatingMixin

    def cand(name: str, over: bool = False) -> Any:
        return types.SimpleNamespace(id=name, infeasible=[{"limit": "err"}] if over else [])

    gate = types.SimpleNamespace(cache={"incumbent": 0.5, "a": 0.9, "b": 0.9, "c": 0.4, "x": 0.95})
    loop = types.SimpleNamespace(_gate=lambda: gate, config=types.SimpleNamespace(pool_size=2))
    inc, a, b, c = cand("incumbent"), cand("a"), cand("b"), cand("c")
    # As `_pool` hands it: the incumbent first, the rest by val. No limits: as on main,
    # the two best val scores and their ties, which leaves the incumbent out.
    assert [m.id for m in _GatingMixin._top(loop, [inc, a, b, c])] == ["a", "b"]
    assert [m.id for m in _GatingMixin._top(loop, [a, b, c])] == ["a", "b"]
    assert [m.id for m in _GatingMixin._top(loop, [a, c])] == ["a", "c"]
    # A candidate over a limit takes a place only one within them leaves free.
    x = cand("x", over=True)
    assert [m.id for m in _GatingMixin._top(loop, [a, b, c, x])] == ["a", "b"]
    assert [m.id for m in _GatingMixin._top(loop, [c, x])] == ["c", "x"]


def test_no_objective_flag_the_setting_lives_in_a_profile():
    """The run's limits are a profile setting in this version, on the machine interface
    as on the command line."""
    import argparse

    parser = argparse.ArgumentParser()
    profiles.add_arguments(parser)
    assert "--objective" not in parser.format_help()
    with pytest.raises(SystemExit):
        parser.parse_args(["--objective", '{"limits": {"time": 30}}'])
    assert profiles.normalize({"objective": _limits(time=30)})["objective"] == _limits(time=30)


# ── the mismatch stop, on the real spine ───────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]
SPINE = REPO_ROOT / "packages/workflow/workflow-spine"
MISNAMED_REF = f"{__name__}:MisnamedLevelTask"


class MisnamedLevelTask(LevelTask):
    """Its grader reports ``accuracy`` where the Task declares ``acc``. Named by
    ``module:Class`` so the spine's own item commands can load it."""

    name = "objective_loop_misnamed"

    def verify(self, instance: TaskInstance, workspace: Path, **_: Any) -> VerifyResult:
        return VerifyResult(passed=True, metrics={"accuracy": 1.0, "err": 0.0},
                            components={"exact": 1.0})


class MisnamedMode(LevelMode):
    name = "objective_misnamed"
    PARALLELISM = 1

    def build(self) -> nn.Graph:
        graph = super().build()
        graph.nodes["data"] = (graph.nodes["data"].with_field("task_ref", MISNAMED_REF)
                               .with_field("parallelism", type(self).PARALLELISM))
        return graph


def _real_spine(graphs: Path, runs: list[Path]) -> Any:
    """``dsh_runtime.run_on_dsh`` through the real TS spine drain, in the folder the loop
    hands it: the state lowered there, the drain driven to its end, its facts read back.
    The item commands run this checkout's code."""
    import os
    import shutil
    import subprocess

    from refactory_dsh import lowering
    from refactory_dsh.dsh_runtime import FACTS, DshRun

    here = Path(__file__).resolve().parent
    python_bin = REPO_ROOT / ".venv/bin"

    def run_on_dsh(state: Any, workdir: Any, *, name: str = "mode", **_kwargs: Any) -> Any:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        runs.append(workdir)
        lowering.write_declarations(state, workdir)
        graph_path, _ = lowering.write_mode_graph(state, graphs / str(len(runs)), name="misnamed")
        responses = graphs / f"responses-{len(runs)}.json"
        responses.write_text("{}")
        env = {**os.environ, "REFACTORY_WORKDIR": str(workdir),
               "PYTHONPATH": f"{here}{os.pathsep}{here.parent}",
               **lowering.knob_environment(state)}
        env["PATH"] = f"{python_bin}:{env.get('PATH', '')}"
        done = subprocess.run(
            [str(shutil.which("node")), "--import", "tsx/esm",
             str(SPINE / "tests/fixtures/data-drain-agent.mts"), str(graph_path), str(workdir),
             f"{python_bin}/python", "30000", str(responses)],
            capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=180, env=env)
        facts_path = workdir / FACTS
        facts = json.loads(facts_path.read_text()) if facts_path.exists() else {}
        return DshRun(facts=facts, workdir=workdir, returncode=done.returncode,
                      stdout=done.stdout, stderr=done.stderr)

    return run_on_dsh


@pytest.mark.skipif(
    __import__("shutil").which("node") is None
    or not (SPINE / "node_modules/@deepseek-ai/cordis").exists(),
    reason="the spine drain needs Node and the installed workspace (pnpm install)")
@pytest.mark.parametrize("parallelism", [1, 3])
def test_spine_a_misnamed_metric_stops_the_loop_from_its_own_trial_folder(
        tmp_path, monkeypatch, parallelism):
    """[spine] The real spine runs a mode whose Task misnames a metric, one item at a
    time and three at once. Its ``end`` refuses, and so does the ``end --failed`` the
    spine falls back to, so the node fails: the run ends failed with the message, no
    item record is kept, and the record of the mismatch lies in the loop's own trial
    folder, where the loop reads it and stops."""
    import sys

    from refactory_dsh import dsh_runtime

    runs: list[Path] = []
    monkeypatch.setattr(dsh_runtime, "run_on_dsh", _real_spine(tmp_path / "graphs", runs))
    # The spine evaluator names its run after a package mode's dotted module.
    dotted = f"tests.{__name__}"
    monkeypatch.setitem(sys.modules, dotted, sys.modules[__name__])
    monkeypatch.setattr(MisnamedMode, "__module__", dotted)
    monkeypatch.setattr(MisnamedMode, "PARALLELISM", parallelism)
    monkeypatch.setattr(Loop, "_seed_population", lambda self, seed: None)
    with _patch_mode(MisnamedMode):
        loop = Loop(MODE_ID, _config(tmp_path, val=False, epochs=1, evaluator="dsh"),
                    project=Path("."))
        with pytest.raises(LoopError) as stopped:
            loop.run()
    assert "ObjectiveMismatch: " in str(stopped.value)
    assert "not declared accuracy" in str(stopped.value)
    # The spine ran once, in the loop's trial folder for the seed, and the record of the
    # mismatch is there: the folder the item commands wrote to is the one the loop reads.
    trial = loop.root / "runs" / loop.population[0].id
    assert runs == [trial]
    found = objective.recorded_mismatch(trial)
    assert found is not None and found["node"] == "data"
    assert "not declared accuracy" in found["error"]
    # The spine's run did not finish: its data node failed, with what the grader did
    # (the spine records a failed node as the run's ``last_failure``).
    status = json.loads((trial / ".refactory/spine-status.json").read_text())
    assert status["status"] != "done"
    failure = status["last_failure"]
    assert failure["node"] == "data"
    assert "exited with code 8: ObjectiveMismatch: " in failure["error"]
    assert "not declared accuracy" in failure["error"]
    # No item was recorded: not as graded, and not as merely failed.
    assert not status.get("item_records")
    records = trial / "item_records.json"
    assert not records.exists() or json.loads(records.read_text()) == []
    facts = trial / "facts.json"
    assert not facts.exists() or not json.loads(facts.read_text()).get("item_scores")
