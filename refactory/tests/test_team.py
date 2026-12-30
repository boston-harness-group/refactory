"""The team strategy (``refactory_packages/team``): its stage tasks over the core blocks.

``team`` is found by package discovery and selected by name; its planned options are
accepted (and change nothing yet) and any other is refused. End to end, through
``refactory optimize`` on the walker with a scripted model: the rules policy researches
once, keeps two strategies open, reviews the elite and otherwise builds; each build
becomes a ``set_knob`` proposal, the validation gate decides, and the final evaluation
scores the seed and the best on test. Notes, strategies, reviews and every judged child
land on the board, which feeds the next tasks train scores only (never a val score) and is
journaled with the task counter, so a resumed run makes the same next request with the
same call key. A malformed reply is asked for again, then recorded as the task's failure;
no failure crashes the run, and the search always ends. A profile's node routes choose
each stage's model. The toy mode is GEPA's planted task (``tests/gepa_ops.py``): an
instruction that says ALPHA passes the A items, one that says BETA the B items. Each test
fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest

import gepa_ops
from refactory_dsh import cli, profiles, registry, strategies
from refactory_dsh import model as model_module
from refactory_dsh.loop import LoopConfig
from refactory_dsh.workers import ROUTE_FIELDS, resolve_route

from refactory_packages.team import stages
from refactory_packages.team.loop import (
    FAILED_TASKS, IDLE_BUILDS, STATE_VERSION, TRACE, TeamLoop,
)
from refactory_packages.team.policy import MOST_BETWEEN_BUILDS
from test_gepa import MODE_ID, FakeClient, OneKnob, _patch_mode

ALPHA, BETA = "Always answer ALPHA.", "Say BETA."
#: The tasks a run on ALPHA then BETA makes with three evaluations, by the rules: research
#: once, two strategies, a build (ALPHA, accepted), a review of it, a build (BETA).
TASKS = [("research", 1), ("strategize", 2), ("strategize", 3), ("build", 4), ("review", 5),
         ("build", 6)]
UNREADABLE = "I would rather explain than answer in JSON."


@pytest.fixture(autouse=True)
def _no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("refactory_dsh.strategy_trace._sleep", lambda _s: None)


REPLIES = {
    "research": lambda task: {"notes": [
        {"title": "Labels", "body": "Each item wants its category's word."},
        {"title": "Uncertain", "body": "Both words may cancel out."}]},
    "strategize": lambda task: {"title": f"Strategy of task {task}",
                                "approach": f"Approach of task {task}.",
                                "rationale": "Graders read words.",
                                "differs_from": "No strategy names words."},
    "review": lambda task: {"diagnosis": f"Diagnosis of task {task}.", "keep": "The word.",
                            "next_steps": [f"Step of task {task}."]},
}


class Team(FakeClient):
    """A scripted team: research writes two notes, strategize a strategy and review a
    diagnosis named for their task, and each build writes the next of ``texts`` with the
    rationale ``why build <n>`` (``done``: the builds the run it resumes made)."""

    def __init__(self, *texts: str, done: int = 0) -> None:
        super().__init__(self.answer)
        self.texts, self.done = texts, done
        self.build_tasks: list[int] = []

    def answer(self, _prompt: str, key: tuple) -> str:
        stage, task = key[0], key[1]
        if stage != "build":
            return json.dumps(REPLIES[stage](task))
        if task not in self.build_tasks:
            self.build_tasks.append(task)
        n = self.done + self.build_tasks.index(task)
        return json.dumps({"value": self.texts[n], "rationale": f"why build {n + 1}"})


class _Crash(BaseException):
    """A process dying mid-task: not an error a strategy or the loop catches."""


def _dies_at(stage: str, task: int, team: Team) -> FakeClient:
    """``team``, dying at ``stage``'s call in task ``task``."""
    def answer(prompt: str, key: tuple) -> str:
        if tuple(key[:2]) == (stage, task):
            raise _Crash
        return team.answer(prompt, key)

    return FakeClient(answer)


def _parts(root: Path, *, val: bool = True, val_ids: list[str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "parts.json"
    path.write_text(json.dumps({"train": gepa_ops.TRAIN_IDS, "test": gepa_ops.TEST_IDS,
                                **({"val": val_ids or gepa_ops.VAL_IDS} if val else {})}))
    return path


def _run(tmp_path: Path, client: Any, *, options: dict[str, Any] | None = None,
         resume: bool = False, val: bool = True, val_ids: list[str] | None = None,
         max_evaluations: int = 3) -> dict[str, Any]:
    """A team run through the Python API (``strategies.create``)."""
    parts = _parts(tmp_path, val=val, val_ids=val_ids)
    config = LoopConfig(epochs=2, batch_size=1, optimizer="random", seed=1,
                        runs_root=tmp_path / "run", parts_manifest=str(parts),
                        max_evaluations=max_evaluations, holdout=0.0, resume=resume)
    with _patch_mode(OneKnob):
        loop = strategies.create("team", MODE_ID, config, strategy_options=options,
                                 project=Path("."), model=client)
        return loop.run()


def _decisions(root: Path) -> list[dict[str, Any]]:
    lines = (root / TRACE).read_text().splitlines()
    return [entry for entry in map(json.loads, lines) if entry["type"] == "decision"]


def _steps(root: Path) -> list[str]:
    return [entry["step_type"] for entry in _decisions(root)]


def _journal(root: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (root / "journal.jsonl").read_text().splitlines()
            if line.strip()]


def _strategy_state(root: Path) -> dict[str, Any]:
    """The strategy state the run journaled last."""
    return [e["state"] for e in _journal(root) if e.get("event") == "strategy_state"][-1]


def _keys(client: FakeClient) -> list[tuple]:
    return [tuple(call["call_key"]) for call in client.calls]


def _prompt(client: FakeClient, stage: str, task: int) -> str:
    return next(c["prompt"] for c in client.calls if tuple(c["call_key"][:2]) == (stage, task))


# ── selectable by name ─────────────────────────────────────────────────────


def test_team_is_found_by_package_discovery_and_listed():
    assert "team" not in strategies.STRATEGIES, "team joined the library's own table"
    assert strategies.resolve("team", Path(".")) is TeamLoop
    assert "team" in strategies.available(Path("."))
    assert "team" in strategies.package_strategies(Path("."))
    package = registry.load("team", Path("."))
    assert package.strategies == (TeamLoop,) and package.modes == ()


def test_the_planned_options_are_accepted_and_any_other_is_refused():
    strategies.check_options("team", {"agents": 4, "layout": "ring", "stages": "build",
                                      "knobs": "instruction"}, Path("."))
    with pytest.raises(ValueError, match="the team strategy has no option rounds; it reads "
                                         "agents, knobs, layout, stages"):
        strategies.check_options("team", {"agents": 4, "rounds": 9}, Path("."))


def test_the_planned_options_are_recorded_and_change_nothing_yet(tmp_path):
    plain, optioned = Team(ALPHA, BETA), Team(ALPHA, BETA)
    _run(tmp_path / "plain", plain)
    options = {"agents": 4, "layout": "ring", "stages": "build", "knobs": "instruction"}
    report = _run(tmp_path / "optioned", optioned, options=options)
    assert report["strategy_report"]["options"] == options
    assert _decisions(tmp_path / "optioned" / "run")[0]["options"] == options
    assert [c["prompt"] for c in optioned.calls] == [c["prompt"] for c in plain.calls]
    assert _steps(tmp_path / "optioned" / "run") == _steps(tmp_path / "plain" / "run")


# ── end to end, as a person runs it ────────────────────────────────────────


class _Routed:
    """A scripted model that routes as ``DshModelClient.for_node`` does -- the core's
    ``resolve_route`` over the route maps it was made with -- and takes a tool policy as
    ``DshModelClient.with_tool_policy`` does; each call is answered by ``team`` and
    recorded with the node, model, effort and tool policy it ran on."""

    def __init__(self, team: Team, route: dict[str, str], role_routes: dict[str, Any],
                 node_routes: dict[str, Any], node: str = "", tool_policy: str = "") -> None:
        self.team, self._route, self.node, self.tool_policy = team, route, node, tool_policy
        self.role_routes, self.node_routes = role_routes, node_routes

    def route(self) -> dict[str, str]:
        return dict(self._route)

    def for_node(self, node: str, role: str = "worker") -> "_Routed":
        route = resolve_route(self._route, node=node, role=role, role_routes=self.role_routes,
                              node_routes=self.node_routes)
        return _Routed(self.team, route, self.role_routes, self.node_routes, node,
                       self.tool_policy)

    def with_tool_policy(self, policy: str) -> "_Routed":
        return _Routed(self.team, self._route, self.role_routes, self.node_routes, self.node,
                       policy)

    def complete(self, prompt: str, *, system: str = "") -> str:
        reply = self.team.complete(prompt, system=system)
        self.team.calls[-1].update(node=self.node, model=self._route.get("model"),
                                   effort=self._route.get("effort"),
                                   tool_policy=self.tool_policy)
        return reply


def _cli(tmp_path: Path, client: Any, monkeypatch: pytest.MonkeyPatch, *extra: str,
         settings: dict[str, Any] | None = None, routed: bool = False) -> tuple[int, str, str]:
    """``refactory optimize <toy>/<mode> --strategy team`` on the walker, in-process, with
    ``client`` as the model (``routed``: behind ``_Routed``, made with the route the run
    resolved); the parts manifest and ``settings`` come from a profile, as only a profile
    sets them."""

    class ScriptedRoute:
        def __new__(cls, **kwargs: Any) -> Any:
            if not routed:
                return client
            route = {k: v for k, v in kwargs.items() if k in ROUTE_FIELDS and isinstance(v, str)}
            return _Routed(client, route, kwargs.get("role_routes") or {},
                           kwargs.get("node_routes") or {})

    monkeypatch.setattr(model_module, "DshModelClient", ScriptedRoute)
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    profiles.save(project, "parts", {"settings": {"parts_manifest": str(_parts(tmp_path)),
                                                  "holdout": 0.0, **(settings or {})}})
    out, err = io.StringIO(), io.StringIO()
    with _patch_mode(OneKnob), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["optimize", MODE_ID, "--strategy", "team", "--evaluator", "walker",
                         "--optimizer", "random", "--max-evaluations", "3", "--seed", "1",
                         "--project", str(project), "--profile", "parts",
                         "--runs-root", str(tmp_path / "run"), *extra])
    return code, out.getvalue(), err.getvalue()


def test_optimize_with_strategy_team_takes_the_rules_tasks_and_gates_each_build(tmp_path,
                                                                                 monkeypatch):
    """Research, two strategies, a build writing ALPHA (val 0 -> 0.5, accepted), a review
    of it, a build writing BETA (0.5, not a strict improvement, rejected); the evaluation
    budget ends the search; the final evaluation scores the seed and the best on test."""
    client = Team(ALPHA, BETA)
    code, out, err = _cli(tmp_path, client, monkeypatch, "--strategy-option", "agents=4")
    assert code == 0, err
    root = tmp_path / "run"
    config = json.loads((root / "config.json").read_text())
    assert (config["strategy"], config["strategy_options"]) == ("team", {"agents": 4})
    assert {k: config["package_sources"]["strategy"][k] for k in ("name", "package")} == {
        "name": "team", "package": "team"}

    # One call a task, keyed by its stage and its number; the second build edits the
    # accepted child.
    assert _keys(client) == [(stage, task, 0, 0) for stage, task in TASKS]
    assert "Solve the item." in _prompt(client, "research", 1)
    assert "Solve the item." in _prompt(client, "build", 4)
    assert ALPHA in _prompt(client, "build", 6) and "Solve the item." not in _prompt(client, "build", 6)

    decisions = _decisions(root)
    assert [d["step_type"] for d in decisions] == [
        "start", "seed", "research", "strategize", "strategize", "judged", "review", "judged",
        "stop", "final_selection_eval", "test_eval", "test_eval", "test_eval"]
    seed, first, second, stop = (decisions[1], decisions[5], decisions[7], decisions[8])
    assert (seed["val"], first["val"], first["accepted"], first["best"]) == (0.0, 0.5, True, True)
    assert (second["val"], second["incumbent"], second["accepted"]) == (0.5, 0.5, False)
    assert second["parent"] == first["child"] != seed["candidate"]
    assert stop["reason"] == "evaluations"
    assert [d.get("action") for d in decisions[9:]] == [
        "reused", "baseline_test", "best_test", "final_test_reused"]

    report = json.loads((root / "report.json").read_text())
    assert report["best"]["id"] == first["child"]
    team = report["strategy_report"]
    assert (team["test_eval"], team["baseline_test"], team["best_test"], team["best_test_delta"]) == (
        "done", 0.0, 0.5, 0.5)
    assert (team["count_accepted"], team["count_rejected"], team["tasks"]) == (1, 1, 6)
    assert team["stage_tasks"] == {"research": 1, "strategize": 2, "review": 1, "build": 2}
    assert (team["count_researched"], team["count_strategized"], team["count_reviewed"]) == (1, 2, 1)
    assert json.loads(out)["exit_ok"] is True


def test_optimize_refuses_an_option_team_does_not_read_before_anything_runs(tmp_path, monkeypatch):
    client = Team(ALPHA)
    code, _out, err = _cli(tmp_path, client, monkeypatch, "--strategy-option", "rounds=9")
    assert code == 2 and "the team strategy has no option rounds" in err
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


def test_a_profile_routes_each_stage_by_its_node_on_a_text_only_client(tmp_path, monkeypatch):
    """A profile's ``node_routes`` name the stage nodes (``team_research``, ...): each
    stage's calls run on its node's route, over the run's optimizer route (``role_routes``
    ``optimizer``); a stage with no node route keeps that one. Every call of every stage
    runs with tool policy ``none``: a prompt in and JSON out, never tools."""
    client = Team(ALPHA, BETA)
    routes = {"role_routes": {"optimizer": {"model": "m-optimizer", "effort": "low"}},
              "node_routes": {"team_research": {"model": "m-research", "effort": "high"},
                              "team_review": {"model": "m-review"},
                              "team_build": {"effort": "medium"}}}
    code, _out, err = _cli(tmp_path, client, monkeypatch, settings={"model": "m-run", **routes},
                           routed=True)
    assert code == 0, err
    assert json.loads((tmp_path / "run" / "config.json").read_text())["node_routes"] == (
        routes["node_routes"])
    assert [(c["call_key"][0], c["node"], c["model"], c["effort"], c["tool_policy"])
            for c in client.calls] == [
        ("research", "team_research", "m-research", "high", "none"),
        ("strategize", "team_strategize", "m-optimizer", "low", "none"),
        ("strategize", "team_strategize", "m-optimizer", "low", "none"),
        ("build", "team_build", "m-optimizer", "medium", "none"),
        ("review", "team_review", "m-review", "low", "none"),
        ("build", "team_build", "m-optimizer", "medium", "none")]


def test_a_reply_that_writes_a_tool_call_is_corrected_within_the_same_call(tmp_path):
    """A stage call has no tools; a research reply that writes a tool call instead of its
    JSON is answered at once, within the same call and key, with the correction that it
    has none, and the corrected reply's notes land."""
    team = Team(ALPHA, BETA)

    def answer(prompt: str, key: tuple) -> str:
        if key[0] == "research" and "You have no tools in this call" not in prompt:
            return '<tool_call>{"name": "read_file", "arguments": {"path": "data"}}</tool_call>'
        return team.answer(prompt, key)

    client = FakeClient(answer)
    _run(tmp_path, client)
    assert _keys(client)[:2] == [("research", 1, 0, 0), ("research", 1, 0, 0)]
    assert client.calls[1]["prompt"].startswith(client.calls[0]["prompt"])
    assert "You have no tools in this call" in client.calls[1]["prompt"]
    research = next(d for d in _decisions(tmp_path / "run") if d.get("task") == 1)
    assert (research["step_type"], research["landed"]) == ("research", ["n1", "n2"])


# ── the stages on the board ────────────────────────────────────────────────


def test_each_stage_lands_on_the_board_and_reaches_the_builds(tmp_path):
    """The research notes, both strategies and the review land on the board, each with its
    decision naming what it landed; the first build follows s1, the second s2 with the
    review of its parent; the review is shown the child's value and train feedback."""
    client = Team(ALPHA, BETA)
    report = _run(tmp_path, client)
    root = tmp_path / "run"
    seed = next(d for d in _decisions(root) if d["step_type"] == "seed")["candidate"]
    tasks = [d for d in _decisions(root) if "task" in d]
    child = tasks[3]["child"]
    assert [(d["step_type"], d["stage"], d["task"], d["landed"]) for d in tasks] == [
        ("research", "research", 1, ["n1", "n2"]), ("strategize", "strategize", 2, ["s1"]),
        ("strategize", "strategize", 3, ["s2"]), ("judged", "build", 4, [child]),
        ("review", "review", 5, ["r1"]), ("judged", "build", 6, [tasks[5]["child"]])]
    assert (tasks[1]["title"], tasks[1]["differs_from"]) == ("Strategy of task 2",
                                                             "No strategy names words.")
    assert (tasks[3]["strategy"], tasks[4]["candidate"], tasks[5]["strategy"]) == ("s1", child, "s2")

    board = _strategy_state(root)["board"]
    assert [(n["id"], n["kind"], n["author"], n["title"]) for n in board["notes"]] == [
        ("n1", "research", "researcher-1", "Labels"), ("n2", "research", "researcher-1", "Uncertain")]
    assert [(s["id"], s["author"], s["title"]) for s in board["strategies"]] == [
        ("s1", "strategist-1", "Strategy of task 2"), ("s2", "strategist-1", "Strategy of task 3")]
    assert board["reviews"] == [{"id": "r1", "candidate": child, "author": "reviewer-1",
                                 "diagnosis": "Diagnosis of task 5.", "keep": "The word.",
                                 "next_steps": ["Step of task 5."]}]
    assert [c["strategy"] for c in board["candidates"]] == [None, "s1", "s2"]
    assert report["strategy_report"]["board"] == {
        "notes": 2, "strategies": 2, "candidates": 3, "reviews": 1}

    assert all(c["system"] == stages.SYSTEM for c in client.calls if c["call_key"][0] != "build")
    research = _prompt(client, "research", 1)
    assert "TASK: RESEARCH" in research and "Notes already on the board:\n(none yet)" in research
    assert "- t1: score 0: a category A item: the instruction must say ALPHA" in research
    assert "Notes:\n- n1 [research] Labels: Each item wants" in _prompt(client, "strategize", 2)
    assert "- s1 [open; not built yet] Strategy of task 2" in _prompt(client, "strategize", 3)
    first = _prompt(client, "build", 4)
    assert ("The strategy to follow:\ns1 (by strategist-1): Strategy of task 2\nApproach: "
            "Approach of task 2.\nRationale: Graders read words.") in first
    assert "carries out strategy s1 and should score higher" in first
    assert "review" not in first
    review = _prompt(client, "review", 5)
    assert f"```\n{ALPHA}\n```" in review
    assert (f"{child}: train score 0.5 (the board's best: 0.5); refine by builder-1 from "
            f"{seed} on strategy s1") in review
    assert "Why it was built: why build 1" in review
    assert "- t2: score 0: a category B item: the instruction must say BETA" in review
    second = _prompt(client, "build", 6)
    assert "The strategy to follow:\ns2 (by strategist-1): Strategy of task 3" in second
    assert (f"The latest review of the parent:\nr1 of {child}, by reviewer-1\nDiagnosis: "
            "Diagnosis of task 5.\nKeep: The word.\nNext step 1: Step of task 5.") in second


def test_the_seed_and_every_judged_child_go_on_the_board_and_feed_the_next_build(tmp_path):
    """The first build's child (accepted) and the second's (rejected) both go on the
    board, and both are kept by the run, which holds their train scores; the second build
    is shown the seed and the first child with their train scores and the first build's
    rationale."""
    client = Team(ALPHA, BETA)
    _run(tmp_path, client)
    root = tmp_path / "run"
    seed, first, second = [d for d in _decisions(root) if d["step_type"] in ("seed", "judged")]
    assert (first["accepted"], second["accepted"]) == (True, False)
    board = _strategy_state(root)["board"]
    assert [(c["id"], c["author"], c["mode"], c["parents"], c["rationale"])
            for c in board["candidates"]] == [
        (seed["candidate"], "seed", "seed", [], ""),
        (first["child"], "builder-1", "refine", [seed["candidate"]], "why build 1"),
        (second["child"], "builder-1", "refine", [first["child"]], "why build 2")]
    assert "score" not in json.dumps(board), "the board holds no score; the run does"
    kept = {e["id"] for e in _journal(root) if e.get("event") == "candidate"}
    assert {seed["candidate"], first["child"], second["child"]} <= kept, "rejected, yet kept"

    before, after = _prompt(client, "build", 4), _prompt(client, "build", 6)
    assert f"- {seed['candidate']} (this build's parent): train 0, the seed" in before
    assert first["child"] not in before
    assert (f"- {first['child']} (this build's parent): train 0.5, refine by builder-1 from "
            f"{seed['candidate']} on strategy s1; why: why build 1") in after
    assert f"- {seed['candidate']}: train 0, the seed" in after


def test_no_request_of_any_stage_shows_a_val_score_or_item(tmp_path):
    """On a val part of three A items and one B item, ALPHA scores 0.75 on val and 0.5 on
    train: the gate decides on 0.75 and the review takes its child, chosen by val; no
    request of any stage shows 0.75, a val or test item, or the word val."""
    client = Team(ALPHA, BETA)
    _run(tmp_path, client, val_ids=["v1", "v3", "v5", "v2"])
    first = next(d for d in _decisions(tmp_path / "run") if d["step_type"] == "judged")
    assert (first["train"], first["val"], first["accepted"]) == (0.5, 0.75, True)
    assert {c["call_key"][0] for c in client.calls} == {"research", "strategize", "build", "review"}
    assert f"{first['child']}: train score 0.5" in _prompt(client, "review", 5)
    assert f"- {first['child']} (this build's parent): train 0.5," in _prompt(client, "build", 6)
    for call in client.calls:
        text = call["system"] + "\n" + call["prompt"]
        assert "0.75" not in text, call["call_key"]
        assert not re.search(r"\bval(idation)?\b", text, re.I), call["call_key"]
        assert not re.search(r"\b[vx]\d+\b", text), call["call_key"]


# ── failures, stops and refusals ───────────────────────────────────────────


def test_a_malformed_reply_is_asked_for_again_then_recorded_and_the_run_goes_on(tmp_path):
    """Research's first reply cannot be read: it is asked for again (read 1) and its notes
    land. Strategize's replies in task 2 cannot be read twice: the task is recorded as
    ``strategize_unreadable`` and the run goes on to the next task, and to its end."""
    team = Team(ALPHA, BETA)

    def answer(prompt: str, key: tuple) -> str:
        if key[0] == "research" and key[2] == 0 or tuple(key[:2]) == ("strategize", 2):
            return UNREADABLE
        return team.answer(prompt, key)

    client = FakeClient(answer)
    report = _run(tmp_path, client)
    assert _keys(client) == [("research", 1, 0, 0), ("research", 1, 1, 0),
                             ("strategize", 2, 0, 0), ("strategize", 2, 1, 0),
                             ("strategize", 3, 0, 0), ("build", 4, 0, 0),
                             ("strategize", 5, 0, 0), ("review", 6, 0, 0), ("build", 7, 0, 0)]
    assert client.calls[0]["prompt"] == client.calls[1]["prompt"], "the same request again"
    decisions = {(d["step_type"], d.get("task")): d for d in _decisions(tmp_path / "run")}
    assert decisions[("research", 1)]["landed"] == ["n1", "n2"]
    failed = decisions[("strategize_unreadable", 2)]
    assert (failed["stage"], failed["landed"]) == ("strategize", [])
    assert len(failed["errors"]) == 2 and "no JSON object in the agent's reply" in failed["error"]
    assert report["exit_ok"] is True
    team_report = report["strategy_report"]
    assert (team_report["count_strategize_unreadable"], team_report["count_strategized"]) == (1, 2)
    assert team_report["test_eval"] == "done"


def test_a_model_that_never_answers_fails_the_run_without_spending_or_scoring_test(tmp_path):
    def down(_prompt: str, _key: tuple) -> str:
        raise RuntimeError("provider down")

    client = FakeClient(down)
    report = _run(tmp_path, client, max_evaluations=10)
    assert FAILED_TASKS == MOST_BETWEEN_BUILDS + 1
    assert len(client.calls) == FAILED_TASKS * 3, "three attempts a task, never read again"
    assert [k[0] for k in _keys(client)[::3]] == [
        "research", "strategize", "strategize", "build", "strategize"]
    assert report["evaluations"] == 1, "only the seed was rolled out"
    assert report["exit_ok"] is False
    assert (f"the model failed {FAILED_TASKS} tasks in a row: strategize_failed: "
            "RuntimeError: provider down") in report["error"]
    team = report["strategy_report"]
    assert team["test_eval"] == "skipped" and "the search failed" in team["test_eval_reason"]


def test_a_model_whose_other_replies_never_read_still_builds_and_is_scored(tmp_path):
    """Every research, strategize and review reply is unreadable; the builds work. The
    policy builds after at most three such tasks, fewer than ``FAILED_TASKS``, so the run
    builds, is not failed, and is scored on test."""
    team = Team(ALPHA, BETA)
    client = FakeClient(lambda prompt, key: team.answer(prompt, key) if key[0] == "build"
                        else UNREADABLE)
    report = _run(tmp_path, client)
    assert [k[:2] for k in _keys(client) if k[2] == 0] == [
        ("research", 1), ("strategize", 2), ("strategize", 3), ("build", 4),
        ("strategize", 5), ("strategize", 6), ("review", 7), ("build", 8)]
    assert report["exit_ok"] is True and report["evaluations"] == 3
    team_report = report["strategy_report"]
    assert (team_report["count_accepted"], team_report["count_rejected"]) == (1, 1)
    assert team_report["test_eval"] == "done" and team_report["stopped_by"] == "evaluations"
    assert team_report["board"] == {"notes": 0, "strategies": 0, "candidates": 3, "reviews": 0}


def test_a_model_whose_builds_always_fail_fails_the_run(tmp_path):
    """Research and strategize answer; every build call fails. The other stages' answers
    do not hide it: ``IDLE_BUILDS`` failed builds in a row fail the run."""
    team = Team()

    def answer(prompt: str, key: tuple) -> str:
        if key[0] == "build":
            raise RuntimeError("build route down")
        return team.answer(prompt, key)

    report = _run(tmp_path, FakeClient(answer), max_evaluations=10)
    assert report["exit_ok"] is False and report["evaluations"] == 1
    assert (f"the model failed {IDLE_BUILDS} builds in a row: build_failed: RuntimeError: "
            "build route down") in report["error"]
    team_report = report["strategy_report"]
    assert team_report["stage_tasks"] == {"research": 1, "strategize": 2, "review": 0,
                                          "build": IDLE_BUILDS}
    assert team_report["test_eval"] == "skipped"


def test_refused_builds_end_the_search_and_the_other_stages_neither_count_nor_reset(tmp_path):
    """A build that rewrites the value it was shown is refused by ``Run.attempt``, costs no
    evaluation, and is recorded with its reasons; the search stops after ``IDLE_BUILDS``
    of them in a row, and the final evaluation still runs. The research and strategize
    tasks before them make no candidate either, yet do not count; two that land strategies
    between refused builds do not start the count again."""
    client = Team(*["Solve the item."] * IDLE_BUILDS)
    report = _run(tmp_path / "plain", client, max_evaluations=10)
    refused = [d for d in _decisions(tmp_path / "plain" / "run") if d["step_type"] == "refused"]
    assert len(refused) == IDLE_BUILDS and all(d["reasons"] for d in refused)
    assert report["evaluations"] == 1
    team = report["strategy_report"]
    assert team["stopped_by"] == f"no new candidate in {IDLE_BUILDS} builds in a row"
    assert team["test_eval"] == "done" and team["count_refused"] == IDLE_BUILDS
    assert team["tasks"] == 3 + IDLE_BUILDS

    same = Team(*["Solve the item."] * IDLE_BUILDS)

    def answer(prompt: str, key: tuple) -> str:
        return UNREADABLE if tuple(key[:2]) in (("strategize", 2), ("strategize", 3)) else (
            same.answer(prompt, key))

    report = _run(tmp_path / "between", FakeClient(answer), max_evaluations=10)
    steps = [d["step_type"] for d in _decisions(tmp_path / "between" / "run") if "task" in d]
    assert steps == ["research", "strategize_unreadable", "strategize_unreadable", "refused",
                     "strategize", "strategize", "refused", "refused"]
    assert report["strategy_report"]["stopped_by"] == (
        f"no new candidate in {IDLE_BUILDS} builds in a row")


def test_a_run_without_val_items_is_refused_before_any_call_or_rollout(tmp_path):
    client = Team(ALPHA)
    with pytest.raises(ValueError, match="team: the validation gate needs val items"):
        _run(tmp_path, client, val=False)
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


# ── resume ─────────────────────────────────────────────────────────────────


def test_a_resumed_run_makes_the_unfinished_task_again_from_the_saved_gate(tmp_path):
    with pytest.raises(_Crash):
        _run(tmp_path, _dies_at("build", 6, Team(ALPHA)), max_evaluations=4)
    resumed = Team(ALPHA, BETA, "Answer ALPHA, or BETA when unsure.", done=1)
    report = _run(tmp_path, resumed, resume=True, max_evaluations=4)
    # The second build is asked again, of the child the first accepted; the seed is not
    # rolled out again.
    assert _keys(resumed) == [("build", 6, 0, 0), ("build", 7, 0, 0)]
    assert ALPHA in resumed.calls[0]["prompt"]
    root = tmp_path / "run"
    assert _steps(root).count("seed") == 1 and report["evaluations"] == 4
    assert report["strategy_report"]["test_eval"] == "done"
    # Resumed after the search ended, it only finishes: no call, no new decision.
    again = Team()
    before = _steps(root)
    _run(tmp_path, again, resume=True, max_evaluations=4)
    assert again.calls == [] and _steps(root) == before


@pytest.mark.parametrize("stage, task, done", [("review", 5, 1), ("build", 7, 2)])
def test_a_resume_mid_task_makes_the_same_next_request_as_an_uninterrupted_run(
        tmp_path, stage, task, done):
    """A run that dies in a task's call, resumed, makes that task with the same request
    and call key as a run that never stopped -- the board, the task counter and the
    per-stage counts come back from the journal -- and ends the same."""
    texts = (ALPHA, BETA, "Answer ALPHA.")
    whole = Team(*texts)
    whole_report = _run(tmp_path / "whole", whole, max_evaluations=4)
    assert [k[:2] for k in _keys(whole)] == [*TASKS, ("build", 7)]

    with pytest.raises(_Crash):
        _run(tmp_path / "cut", _dies_at(stage, task, Team(*texts)), max_evaluations=4)
    resumed = Team(*texts, done=done)
    report = _run(tmp_path / "cut", resumed, resume=True, max_evaluations=4)

    assert _keys(resumed) == _keys(whole)[task - 1:]
    assert resumed.calls[0]["call_key"] == (stage, task, 0, 0)
    assert resumed.calls[0]["prompt"] == whole.calls[task - 1]["prompt"]
    if stage == "build":
        assert "why build 2" in resumed.calls[0]["prompt"], "the rejected child is on the board"
    assert _strategy_state(tmp_path / "cut" / "run")["board"] == _strategy_state(
        tmp_path / "whole" / "run")["board"]
    assert report["evaluations"] == whole_report["evaluations"] == 4
    assert report["best"]["id"] == whole_report["best"]["id"]
    assert report["strategy_report"]["stage_tasks"] == whole_report["strategy_report"]["stage_tasks"]


def test_a_strategy_state_of_another_version_or_malformed_is_refused(tmp_path):
    _run(tmp_path, Team(ALPHA, BETA))
    state = _strategy_state(tmp_path / "run")
    assert state["team_state_version"] == STATE_VERSION == 3

    def load(data: dict[str, Any]) -> TeamLoop:
        loop = TeamLoop()
        loop.configure(model=object())
        loop.load_strategy_state(data)
        return loop

    loaded = load(state)
    assert loaded.board.state_dict() == state["board"]
    assert (loaded.task, loaded.stage_tasks) == (6, {"research": 1, "strategize": 2,
                                                     "build": 2, "review": 1})
    with pytest.raises(ValueError, match=r"cannot resume strategy state version 2; this code "
                                         r"reads 3 \(version 2 was written before the stage "
                                         r"tasks, akashgit/refactory#5: start a new run\)"):
        load({**state, "team_state_version": 2})
    with pytest.raises(ValueError, match=r"version 1 was written before the board"):
        load({**state, "team_state_version": 1})
    with pytest.raises(ValueError, match="cannot resume a strategy state without its board"):
        load({k: v for k, v in state.items() if k != "board"})
    with pytest.raises(ValueError, match="cannot resume the strategy state's stage_tasks"):
        load({**state, "stage_tasks": {"brainstorm": 1}})
    malformed = json.loads(json.dumps(state))
    malformed["board"]["candidates"][1]["score"] = 0.5
    with pytest.raises(ValueError, match=r"team: cannot resume the board: board: candidates\[1\] "
                                         r"has fields .* \(unknown \['score'\]\)"):
        load(malformed)
