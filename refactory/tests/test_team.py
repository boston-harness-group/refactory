"""The team strategy (``refactory_packages/team``): its stage tasks over the core blocks.

``team`` is found by package discovery and selected by name; its planned options are
accepted, ``knobs`` names the knobs it may edit (checked before anything is spent) and any
other option is refused. End to end, through ``refactory optimize`` on the walker with a
scripted model: the rules policy researches once, keeps two strategies open, reviews the
elite and otherwise builds. A build is an agent session sealed to a fresh folder outside
the run, holding the knob files: the bandit picks a fresh line, a refinement or a
crossover, the session rewrites files, the changed ones become a ``set_knob`` proposal
(several a compound one) that ``Run.attempt`` validates, the validation gate decides, and
the final evaluation scores the seed and the best on test. Notes, strategies, reviews,
refused builds and every judged child -- with its mode and parents -- land on the board,
which feeds the next tasks train scores only (never a val score), and is journaled with
the task counter and the bandit's windows, so a resumed run makes the same next request,
in the same build mode, with the same call key. A malformed reply is asked for again, then
recorded as the task's failure; a session that fails, times out or changes nothing is a
failed build; no failure crashes the run, and the search always ends. A profile's node
routes choose each stage's model. The toy mode is GEPA's planted task
(``tests/gepa_ops.py``): an instruction that says ALPHA passes the A items, one that says
BETA the B items. Each test fails when the behaviour it names is reverted.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Callable

import pytest

import gepa_ops
from refactory_dsh import cli, profiles, registry, seal, strategies
from refactory_dsh import model as model_module
from refactory_dsh.loop import LoopConfig
from refactory_dsh.strategy_trace import current_call_key
from refactory_dsh.workers import ROUTE_FIELDS, resolve_route

from refactory_packages.team import build, sealed_shell, stages, workdir
from refactory_packages.team.bandit import Pick
from refactory_packages.team.engine import BUILD_WALL_S, FAILED_TASKS, IDLE_BUILDS
from refactory_packages.team.loop import STATE_VERSION, TRACE, TeamLoop
from refactory_packages.team.policy import MOST_BETWEEN_BUILDS
from test_gepa import MODE_ID, OneKnob, TwoKnobs, _patch_mode

ALPHA, BETA = "Always answer ALPHA.", "Say BETA."
SEED_TEXT = OneKnob.seed_text
#: The tasks a run on ALPHA then BETA makes with three evaluations, by the rules: research
#: once, two strategies, a fresh build on s1 (ALPHA, accepted), a review of it, a fresh
#: build on s2 (BETA) -- the bandit's choice, its fresh builds having paid.
TASKS = [("research", 1), ("strategize", 2), ("strategize", 3), ("build", 4), ("review", 5),
         ("build", 6)]
UNREADABLE = "I would rather explain than answer in JSON."


@pytest.fixture(autouse=True)
def _no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("refactory_dsh.strategy_trace._sleep", lambda _s: None)


@pytest.fixture(autouse=True)
def _a_seal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The seal, as on a machine that has one: a scripted session runs no command, so its
    runner is a stand-in naming its folder (``test_team_workdir`` runs the real one)."""
    monkeypatch.setattr(seal, "available", lambda: (True, ""))
    monkeypatch.setattr(seal, "runner_command",
                        lambda folder, *a, **k: ["seal-runner", str(folder)])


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

Policy = Callable[[str, tuple, "Path | None"], str]


def _files(folder: Path) -> dict[str, str]:
    """Every file in ``folder``, by path relative to it, with its text."""
    return {path.relative_to(folder).as_posix(): path.read_text()
            for path in sorted(folder.rglob("*")) if path.is_file()}


class Scripted:
    """A scripted model: ``policy(prompt, call_key, folder)`` answers each call, where
    ``folder`` is a build session's working folder (its ``cwd``), in which it may write
    files, else ``None``. Each call is recorded with its key, its session keywords and the
    files its folder held when the session started."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.calls: list[dict[str, Any]] = []

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        key = current_call_key()
        folder = Path(session["cwd"]) if session.get("cwd") is not None else None
        self.calls.append({"prompt": prompt, "system": system, "call_key": key, **session,
                           "files": _files(folder) if folder is not None else None})
        return self.policy(prompt, key, folder)


class Team(Scripted):
    """A scripted team: research writes two notes, strategize a strategy and review a
    diagnosis named for their task, and each build session writes the next of ``texts``
    into ``instruction.txt`` and replies ``why build <n>`` (``done``: the builds the run it
    resumes made)."""

    def __init__(self, *texts: str, done: int = 0) -> None:
        super().__init__(self.answer)
        self.texts, self.done = texts, done
        self.build_tasks: list[int] = []

    def answer(self, _prompt: str, key: tuple, folder: Path | None) -> str:
        stage, task = key[0], key[1]
        if stage != "build":
            return json.dumps(REPLIES[stage](task))
        if task not in self.build_tasks:
            self.build_tasks.append(task)
        n = self.done + self.build_tasks.index(task)
        assert folder is not None
        (folder / "instruction.txt").write_text(self.texts[n])
        return f"why build {n + 1}"


def _also(team: Team, **builds: Policy) -> Scripted:
    """``team``, with the build sessions of the tasks ``builds`` names (``t<n>``) answered by
    their policy instead."""
    def answer(prompt: str, key: tuple, folder: Path | None) -> str:
        own = builds.get(f"t{key[1]}") if key[0] == "build" else None
        return own(prompt, key, folder) if own else team.answer(prompt, key, folder)

    return Scripted(answer)


class _Crash(BaseException):
    """A process dying mid-task: not an error a strategy or the loop catches."""


def _dies_at(stage: str, task: int, team: Team) -> Scripted:
    """``team``, dying at ``stage``'s call in task ``task``."""
    def answer(prompt: str, key: tuple, folder: Path | None) -> str:
        if tuple(key[:2]) == (stage, task):
            raise _Crash
        return team.answer(prompt, key, folder)

    return Scripted(answer)


def _parts(root: Path, *, val: bool = True, val_ids: list[str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "parts.json"
    path.write_text(json.dumps({"train": gepa_ops.TRAIN_IDS, "test": gepa_ops.TEST_IDS,
                                **({"val": val_ids or gepa_ops.VAL_IDS} if val else {})}))
    return path


#: The options of a run whose test names none: one agent, the sequential loop these tests
#: script reply by reply. ``options={}`` is the strategy's own default team.
SEQUENTIAL = {"agents": 1}


def _run(tmp_path: Path, client: Any, *, options: dict[str, Any] | None = None,
         resume: bool = False, val: bool = True, val_ids: list[str] | None = None,
         max_evaluations: int = 3, mode: type = OneKnob, **limits: Any) -> dict[str, Any]:
    """A team run through the Python API (``strategies.create``), with the resource
    ``limits`` named (``LoopConfig``'s); one agent unless ``options`` say otherwise."""
    options = SEQUENTIAL if options is None else options
    parts = _parts(tmp_path, val=val, val_ids=val_ids)
    config = LoopConfig(epochs=2, batch_size=1, optimizer="random", seed=1,
                        runs_root=tmp_path / "run", parts_manifest=str(parts),
                        max_evaluations=max_evaluations, holdout=0.0, resume=resume, **limits)
    with _patch_mode(mode):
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


def _island(root: Path, index: int = 0) -> dict[str, Any]:
    """Island ``index``'s state (a flat team's one board) as the run journaled it last."""
    return _strategy_state(root)["islands"][index]


def _board(root: Path, index: int = 0) -> dict[str, Any]:
    return _island(root, index)["board"]


def _keys(client: Scripted) -> list[tuple]:
    return [tuple(call["call_key"]) for call in client.calls]


def _call(client: Scripted, stage: str, task: int) -> dict[str, Any]:
    return next(c for c in client.calls if tuple(c["call_key"][:2]) == (stage, task))


def _prompt(client: Scripted, stage: str, task: int) -> str:
    return _call(client, stage, task)["prompt"]


def _task(root: Path, task: int) -> dict[str, Any]:
    """Task ``task``'s decision."""
    return next(d for d in _decisions(root) if d.get("task") == task)


def _forcing(monkeypatch: pytest.MonkeyPatch, picks: dict[int, Callable[[TeamLoop], Pick]]
             ) -> None:
    """The bandit's build for each task ``picks`` names, chosen instead by its function of
    the loop (the rest are the bandit's own)."""
    chosen = TeamLoop._pick

    def pick(self: TeamLoop, island: Any, task: Any) -> Pick:
        return picks[self.task](self) if self.task in picks else chosen(self, island, task)

    monkeypatch.setattr(TeamLoop, "_pick", pick)


# ── selectable by name ─────────────────────────────────────────────────────


def test_team_is_found_by_package_discovery_and_listed():
    assert "team" not in strategies.STRATEGIES, "team joined the library's own table"
    assert strategies.resolve("team", Path(".")) is TeamLoop
    assert "team" in strategies.available(Path("."))
    assert "team" in strategies.package_strategies(Path("."))
    package = registry.load("team", Path("."))
    assert package.strategies == (TeamLoop,) and package.modes == ()


def test_the_team_options_are_accepted_and_any_other_is_refused():
    strategies.check_options("team", {"agents": 4, "layout": "islands", "islands": 2,
                                      "stages": "fixed", "shares": "build:0.7,review:0.3",
                                      "knobs": "instruction"}, Path("."))
    with pytest.raises(ValueError, match="the team strategy has no option rounds; it reads "
                                         "agents, islands, knobs, layout, shares, stages"):
        strategies.check_options("team", {"agents": 4, "rounds": 9}, Path("."))


@pytest.mark.parametrize("options, says", [
    ({"agents": 0}, "the agents option is a whole number from 1 to 16, not 0"),
    ({"agents": "17"}, "the agents option is a whole number from 1 to 16, not '17'"),
    ({"agents": True}, "the agents option is a whole number from 1 to 16, not True"),
    ({"layout": "ring"}, "the layout option is one of flat, islands, not 'ring'"),
    ({"layout": "islands", "agents": 2, "islands": 3},
     "2 agent(s) cannot work 3 islands (set agents to 3 or more)"),
    ({"layout": "islands", "agents": 4, "islands": 1},
     "the islands option is a whole number from 2 to 16, not 1"),
    ({"islands": 2}, "the islands option counts the islands of the islands layout; this run's "
                     "layout is flat"),
    ({"stages": "build"}, "the stages option is one of rules, fixed, adaptive, not 'build'"),
    ({"shares": "build:1"}, "the shares option is a fixed policy's shares; this run's policy "
                            "is rules (set stages to fixed)"),
    ({"stages": "fixed", "shares": "build:0.7,nap:0.3"}, "nap"),
])
def test_a_team_option_it_cannot_take_is_refused_before_any_call_or_rollout(tmp_path, options,
                                                                            says):
    client = Team(ALPHA)
    with pytest.raises(ValueError, match=r"^team: .*" + re.escape(says)):
        _run(tmp_path, client, options=options)
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


def test_four_agents_on_a_flat_board_by_the_rules_is_the_default_and_the_options_are_recorded(
        tmp_path):
    """``agents=4``, ``layout=flat`` and ``stages=rules`` are the defaults: named, they
    change no request and no decision, and are recorded; nor does ``knobs`` naming the
    knobs the team edits anyway. With several agents a task's decision names its agent,
    and on a flat team no island. ``agents=1`` is the sequential loop, one agent: its
    decisions name no agent."""
    plain, optioned = Team(ALPHA, BETA), Team(ALPHA, BETA)
    _run(tmp_path / "plain", plain, options={})
    options = {"agents": 4, "layout": "flat", "stages": "rules", "knobs": "instruction"}
    report = _run(tmp_path / "optioned", optioned, options=options)
    assert report["strategy_report"]["options"] == options
    assert _decisions(tmp_path / "optioned" / "run")[0]["options"] == options
    assert sorted(c["prompt"] for c in optioned.calls) == sorted(c["prompt"] for c in plain.calls)
    assert _steps(tmp_path / "optioned" / "run") == _steps(tmp_path / "plain" / "run")
    tasks = [d for d in _decisions(tmp_path / "plain" / "run") if "task" in d]
    assert tasks and all("agent" in d for d in tasks) and not any("island" in d for d in tasks)
    one = Team(ALPHA, BETA)
    _run(tmp_path / "one", one, options={"agents": 1})
    tasks = [d for d in _decisions(tmp_path / "one" / "run") if "task" in d]
    assert tasks and not any("agent" in d or "island" in d for d in tasks)


@pytest.mark.parametrize("options, shape", [
    ({}, "4 agents · one board · stage policy rules"),
    ({"agents": 1}, "1 agent · one board · stage policy rules"),
    ({"agents": 6, "layout": "islands", "islands": 3, "stages": "fixed"},
     "6 agents · 3 islands · stage policy fixed"),
    ({"agents": 0}, ""),
])
def test_the_run_header_names_the_team_in_place_of_the_epochs_and_batch_size(options, shape):
    """The team ignores the epochs and the batch size, so its ``run_shape`` names what shapes
    its search; options it cannot take name none (the run is refused as it starts)."""
    loop = TeamLoop()
    loop.configure(**options)
    assert loop.run_shape() == shape


def test_a_team_runs_init_event_carries_its_shape(tmp_path):
    _run(tmp_path, Team(ALPHA, BETA))
    records = [json.loads(line)
               for line in (tmp_path / "run" / "progress.jsonl").read_text().splitlines()]
    init = next(record for record in records if record.get("step") == "init")
    assert init["optimizer"] == "team"
    assert init["shape"] == "1 agent · one board · stage policy rules"


def test_the_knobs_option_names_the_knobs_a_build_may_edit(tmp_path):
    """On the two-knob mode, ``knobs=alpha_rule`` puts only that knob's file in a build's
    folder, and the board's knobs are those; by default both are."""
    def rule(_prompt: str, _key: tuple, folder: Path | None) -> str:
        assert folder is not None
        (folder / "alpha_rule.txt").write_text("Say ALPHA.")
        return "the A rule"

    team = _also(Team(), t4=rule)
    report = _run(tmp_path / "one", team, options={"knobs": "alpha_rule"}, mode=TwoKnobs,
                  max_evaluations=2)
    first = _call(team, "build", 4)
    assert sorted(first["files"]) == sorted(["alpha_rule.txt", workdir.TASK_FILE,
                                             workdir.ITEMS_FILE])
    assert "beta_rule" not in first["prompt"]
    assert report["strategy_report"]["knobs"] == ["alpha_rule"]
    both = _also(Team(), t4=rule)
    _run(tmp_path / "both", both, mode=TwoKnobs, max_evaluations=2)
    assert {"alpha_rule.txt", "beta_rule.txt"} <= set(_call(both, "build", 4)["files"])


@pytest.mark.parametrize("knobs, says", [
    ("nope", "the knobs option names nope, which the mode does not declare; the team may "
             "edit alpha_rule, beta_rule"),
    ("alpha_rule,alpha_rule", "the knobs option names alpha_rule more than once"),
    ("alpha_rule,", "names an empty knob"),
    (7, "the knobs option names knobs, comma-separated, not 7"),
])
def test_the_knobs_option_is_refused_before_any_call_or_rollout(tmp_path, knobs, says):
    client = Team(ALPHA)
    with pytest.raises(ValueError, match=r"^team: .*" + re.escape(says)):
        _run(tmp_path, client, options={"knobs": knobs}, mode=TwoKnobs)
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


def test_a_run_that_cannot_seal_a_build_session_is_refused_before_any_call(tmp_path,
                                                                           monkeypatch):
    monkeypatch.setattr(seal, "available", lambda: (False, "sandbox-exec is missing"))
    client = Team(ALPHA)
    with pytest.raises(ValueError, match="team: a build is an agent session whose shell is "
                                         "sealed to its own folder .* this run cannot seal one: "
                                         "sandbox-exec is missing"):
        _run(tmp_path, client)
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


# ── end to end, as a person runs it ────────────────────────────────────────


class _Routed:
    """A scripted model that routes as ``DshModelClient.for_node`` does -- the core's
    ``resolve_route`` over the route maps it was made with -- takes a tool policy as
    ``DshModelClient.with_tool_policy`` does, moves to the sealed route
    (``for_sealed``) and takes a wall (``with_wall``); each call is answered by ``team``
    and recorded with the node, model, effort, tool policy, sealing and wall it ran on."""

    def __init__(self, team: Team, route: dict[str, str], role_routes: dict[str, Any],
                 node_routes: dict[str, Any], node: str = "", tool_policy: str = "",
                 sealed: bool = False, wall: int | None = None) -> None:
        self.team, self._route, self.node, self.tool_policy = team, route, node, tool_policy
        self.role_routes, self.node_routes = role_routes, node_routes
        self.sealed, self.wall = sealed, wall

    def _copy(self, **changes: Any) -> "_Routed":
        fields = {"route": self._route, "role_routes": self.role_routes,
                  "node_routes": self.node_routes, "node": self.node,
                  "tool_policy": self.tool_policy, "sealed": self.sealed, "wall": self.wall}
        return _Routed(self.team, **{**fields, **changes})

    def route(self) -> dict[str, str]:
        return dict(self._route)

    def for_node(self, node: str, role: str = "worker") -> "_Routed":
        route = resolve_route(self._route, node=node, role=role, role_routes=self.role_routes,
                              node_routes=self.node_routes)
        return self._copy(route=route, node=node)

    def with_tool_policy(self, policy: str) -> "_Routed":
        return self._copy(tool_policy=policy)

    def for_sealed(self) -> "_Routed":
        return self._copy(sealed=True)

    def with_wall(self, seconds: int) -> "_Routed":
        return self._copy(wall=seconds)

    def complete(self, prompt: str, *, system: str = "", **session: Any) -> str:
        reply = self.team.complete(prompt, system=system, **session)
        self.team.calls[-1].update(node=self.node, model=self._route.get("model"),
                                   effort=self._route.get("effort"),
                                   tool_policy=self.tool_policy, sealed=self.sealed,
                                   wall=self.wall)
        return reply


def _cli(tmp_path: Path, client: Any, monkeypatch: pytest.MonkeyPatch, *extra: str,
         settings: dict[str, Any] | None = None, routed: bool = False) -> tuple[int, str, str]:
    """``refactory optimize <toy>/<mode> --strategy team`` on the walker, in-process, with
    ``client`` as the model (``routed``: behind ``_Routed``, made with the route the run
    resolved); the parts manifest and ``settings`` come from a profile, as only a profile
    sets them. One agent unless ``extra`` names another team."""
    if not any(str(flag).startswith("agents=") for flag in extra):
        extra = ("--strategy-option", "agents=1", *extra)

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
    """Research, two strategies, a fresh build on s1 writing ALPHA (val 0 -> 0.5,
    accepted), a review of it, a fresh build on s2 writing BETA (0.5, not a strict
    improvement, rejected); the evaluation budget ends the search; the final evaluation
    scores the seed and the best on test."""
    client = Team(ALPHA, BETA)
    code, out, err = _cli(tmp_path, client, monkeypatch, "--strategy-option", "agents=1")
    assert code == 0, err
    root = tmp_path / "run"
    config = json.loads((root / "config.json").read_text())
    assert (config["strategy"], config["strategy_options"]) == ("team", {"agents": 1})
    assert {k: config["package_sources"]["strategy"][k] for k in ("name", "package")} == {
        "name": "team", "package": "team"}

    # One call a task, keyed by its stage and its number; each fresh build starts from the
    # seed's value.
    assert _keys(client) == [(stage, task, 0, 0) for stage, task in TASKS]
    assert "Solve the item." in _prompt(client, "research", 1)
    for task in (4, 6):
        assert _call(client, "build", task)["files"]["instruction.txt"] == SEED_TEXT

    decisions = _decisions(root)
    assert [d["step_type"] for d in decisions] == [
        "start", "seed", "research", "strategize", "strategize", "judged", "review", "judged",
        "stop", "final_selection_eval", "test_eval", "test_eval", "test_eval"]
    seed, first, second, stop = (decisions[1], decisions[5], decisions[7], decisions[8])
    assert (seed["val"], first["val"], first["accepted"], first["best"]) == (0.0, 0.5, True, True)
    assert (second["val"], second["incumbent"], second["accepted"]) == (0.5, 0.5, False)
    assert [(d["mode"], d["parents"], d["strategy"]) for d in (first, second)] == [
        ("fresh", [seed["candidate"]], "s1"), ("fresh", [seed["candidate"]], "s2")]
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
    assert team["build_modes"] == {"fresh": [2, 1.0], "refine": [0, 0.0], "crossover": [0, 0.0]}
    assert json.loads(out)["exit_ok"] is True


def test_optimize_refuses_an_option_team_does_not_read_before_anything_runs(tmp_path, monkeypatch):
    client = Team(ALPHA)
    code, _out, err = _cli(tmp_path, client, monkeypatch, "--strategy-option", "rounds=9")
    assert code == 2 and "the team strategy has no option rounds" in err
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


def test_a_profile_routes_each_stage_by_its_node_and_seals_only_the_build(tmp_path, monkeypatch):
    """A profile's ``node_routes`` name the stage nodes (``team_research``, ...): each
    stage's calls run on its node's route, over the run's optimizer route (``role_routes``
    ``optimizer``); a stage with no node route keeps that one. Research, strategize and
    review run with tool policy ``none`` (a prompt in and JSON out); a build is a session
    with tools, on the sealed route, under the build wall, in its folder with the seal."""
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
    assert [(c["call_key"][0], c["node"], c["model"], c["effort"], c["tool_policy"],
             c["sealed"], c["wall"]) for c in client.calls] == [
        ("research", "team_research", "m-research", "high", "none", False, None),
        ("strategize", "team_strategize", "m-optimizer", "low", "none", False, None),
        ("strategize", "team_strategize", "m-optimizer", "low", "none", False, None),
        ("build", "team_build", "m-optimizer", "medium", "", True, BUILD_WALL_S),
        ("review", "team_review", "m-review", "low", "none", False, None),
        ("build", "team_build", "m-optimizer", "medium", "", True, BUILD_WALL_S)]
    for call in client.calls:
        if call["call_key"][0] == "build":
            assert call["confine"] is True
            # The seal's runner (here its stand-in), then HOME and TMPDIR set in the
            # folder's .refactory/ (`sealed_shell`).
            assert call["seal"] == {"tools": ["bash"],
                                    "runner": sealed_shell.runner(call["cwd"])}
            assert call["seal"]["runner"][:2] == ["seal-runner", str(call["cwd"])]
        else:
            assert "cwd" not in call and "seal" not in call


def test_a_build_session_has_its_tools_though_the_strategys_client_has_none(tmp_path,
                                                                           monkeypatch):
    """Core hands a strategy a client whose calls have no tools (tool policy ``none``,
    ``Loop.bind_budget`` through ``OuterLoop.bind_model``); a build session still has the
    route's own tools back (``with_tool_policy("")``), which the seal confines, and the
    stage calls stay without."""
    client = Team(ALPHA, BETA)
    code, _out, err = _cli(tmp_path, client, monkeypatch, routed=True)
    assert code == 0, err
    policies = {(c["call_key"][0], c["tool_policy"], c["sealed"]) for c in client.calls}
    assert policies == {("research", "none", False), ("strategize", "none", False),
                        ("review", "none", False), ("build", "", True)}


def test_a_reply_that_writes_a_tool_call_is_corrected_within_the_same_call(tmp_path):
    """A stage call has no tools; a research reply that writes a tool call instead of its
    JSON is answered at once, within the same call and key, with the correction that it
    has none, and the corrected reply's notes land."""
    team = Team(ALPHA, BETA)

    def answer(prompt: str, key: tuple, folder: Path | None) -> str:
        if key[0] == "research" and "You have no tools in this call" not in prompt:
            return '<tool_call>{"name": "read_file", "arguments": {"path": "data"}}</tool_call>'
        return team.answer(prompt, key, folder)

    client = Scripted(answer)
    _run(tmp_path, client)
    assert _keys(client)[:2] == [("research", 1, 0, 0), ("research", 1, 0, 0)]
    assert client.calls[1]["prompt"].startswith(client.calls[0]["prompt"])
    assert "You have no tools in this call" in client.calls[1]["prompt"]
    research = next(d for d in _decisions(tmp_path / "run") if d.get("task") == 1)
    assert (research["step_type"], research["landed"]) == ("research", ["n1", "n2"])


# ── the stages on the board ────────────────────────────────────────────────


def test_each_stage_lands_on_the_board_and_reaches_the_builds(tmp_path):
    """The research notes, both strategies and the review land on the board, each with its
    decision naming what it landed; the first fresh build follows s1, the second s2; the
    review is shown the child's value and train feedback."""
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

    board = _board(root)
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

    assert all(c["system"] == (build.SYSTEM if c["call_key"][0] == "build" else stages.SYSTEM)
               for c in client.calls)
    research = _prompt(client, "research", 1)
    assert "TASK: RESEARCH" in research and "Notes already on the board:\n(none yet)" in research
    assert "- t1: score 0: a category A item: the instruction must say ALPHA" in research
    assert "Notes:\n- n1 [research] Labels: Each item wants" in _prompt(client, "strategize", 2)
    assert "- s1 [open; not built yet] Strategy of task 2" in _prompt(client, "strategize", 3)
    first = _prompt(client, "build", 4)
    assert first.startswith("TASK: BUILD (fresh)")
    assert "Start a new line of attack from the strategy below" in first
    assert ("The strategy to follow:\ns1 (by strategist-1): Strategy of task 2\nApproach: "
            "Approach of task 2.\nRationale: Graders read words.") in first
    assert "so the pipeline carries out strategy s1 and scores higher" in first
    assert "Notes:\n- n1 [research] Labels" in first
    assert "review" not in first
    review = _prompt(client, "review", 5)
    assert f"```\n{ALPHA}\n```" in review
    assert (f"{child}: train score 0.5 (the board's best: 0.5); fresh by builder-1 from "
            f"{seed} on strategy s1") in review
    assert "Why it was built: why build 1" in review
    assert "- t2: score 0: a category B item: the instruction must say BETA" in review
    second = _prompt(client, "build", 6)
    assert "The strategy to follow:\ns2 (by strategist-1): Strategy of task 3" in second


def test_the_seed_and_every_judged_child_go_on_the_board_and_feed_the_next_build(tmp_path):
    """The first build's child (accepted) and the second's (rejected) both go on the
    board, with their mode and parents, and both are kept by the run, which holds their
    train scores; the second build is shown the seed and the first child with their train
    scores and the first build's rationale."""
    client = Team(ALPHA, BETA)
    _run(tmp_path, client)
    root = tmp_path / "run"
    seed, first, second = [d for d in _decisions(root) if d["step_type"] in ("seed", "judged")]
    assert (first["accepted"], second["accepted"]) == (True, False)
    board = _board(root)
    assert [(c["id"], c["author"], c["mode"], c["parents"], c["rationale"])
            for c in board["candidates"]] == [
        (seed["candidate"], "seed", "seed", [], ""),
        (first["child"], "builder-1", "fresh", [seed["candidate"]], "why build 1"),
        (second["child"], "builder-1", "fresh", [seed["candidate"]], "why build 2")]
    assert "score" not in json.dumps(board), "the board holds no score; the run does"
    kept = {e["id"] for e in _journal(root) if e.get("event") == "candidate"}
    assert {seed["candidate"], first["child"], second["child"]} <= kept, "rejected, yet kept"

    before, after = _prompt(client, "build", 4), _prompt(client, "build", 6)
    assert f"- {seed['candidate']} (this build's parent): train 0, the seed" in before
    assert first["child"] not in before
    assert (f"- {first['child']}: train 0.5, fresh by builder-1 from {seed['candidate']} on "
            "strategy s1; why: why build 1") in after
    assert f"- {seed['candidate']} (this build's parent): train 0, the seed" in after


def test_no_request_or_build_folder_shows_a_val_score_an_item_or_the_run(tmp_path):
    """On a val part of three A items and one B item, ALPHA scores 0.75 on val and 0.5 on
    train: the gate decides on 0.75 and the review takes its child, chosen by val; no
    request of any stage, and no file of a build's folder, shows 0.75, a val or test item,
    the word val, or a path into the run."""
    client = Team(ALPHA, BETA)
    _run(tmp_path, client, val_ids=["v1", "v3", "v5", "v2"])
    first = next(d for d in _decisions(tmp_path / "run") if d["step_type"] == "judged")
    assert (first["train"], first["val"], first["accepted"]) == (0.5, 0.75, True)
    assert {c["call_key"][0] for c in client.calls} == {"research", "strategize", "build", "review"}
    assert f"{first['child']}: train score 0.5" in _prompt(client, "review", 5)
    assert f"- {first['child']}: train 0.5," in _prompt(client, "build", 6)
    run_root = str((tmp_path / "run").resolve())
    for call in client.calls:
        texts = [call["system"], call["prompt"], *(call["files"] or {}).values()]
        for text in texts:
            assert "0.75" not in text, call["call_key"]
            assert not re.search(r"\bval(idation)?\b", text, re.I), call["call_key"]
            assert not re.search(r"\b[vx]\d+\b", text), call["call_key"]
            assert run_root not in text and str(tmp_path) not in text, call["call_key"]


# ── build sessions ─────────────────────────────────────────────────────────


def test_a_build_session_works_in_a_fresh_folder_outside_the_run_removed_after(tmp_path):
    """Each build's folder is a fresh temporary one, outside the run's directory, holding
    the knob file with the parent's value byte-exact, the task (the request itself) and
    the parent's train items in full, train only; it is gone once the build is read."""
    client = Team(ALPHA, BETA)
    _run(tmp_path, client)
    builds = [c for c in client.calls if c["call_key"][0] == "build"]
    assert len(builds) == 2 and builds[0]["cwd"] != builds[1]["cwd"]
    for call in builds:
        folder = Path(call["cwd"])
        assert folder.name.startswith(workdir.PREFIX) and not folder.exists()
        assert not folder.is_relative_to((tmp_path / "run").resolve())
        assert sorted(call["files"]) == sorted(["instruction.txt", workdir.TASK_FILE,
                                                workdir.ITEMS_FILE])
        assert call["files"]["instruction.txt"] == SEED_TEXT
        assert call["files"][workdir.TASK_FILE] == call["prompt"]
        items = call["files"][workdir.ITEMS_FILE]
        assert "### Item t1 — answered wrong (score 0)" in items
        assert "Grader: a category A item: the instruction must say ALPHA" in items
        assert sorted(re.findall(r"### Item (\S+)", items)) == sorted(gepa_ops.TRAIN_IDS)


def test_refine_and_crossover_builds_land_on_the_board_with_their_lineage(tmp_path, monkeypatch):
    """After two fresh lines (ALPHA, BETA), a refinement of the best and a crossover of the
    two: each session is given its parents' files -- a crossover the second parent's under
    ``parent_b/`` -- and its child lands on the board with its mode and parents (both of a
    crossover's); the run's own lineage holds both too: the first parent as ``parent``,
    the one its files hold, and the second in ``parents`` (``Proposal.parents``)."""
    _forcing(monkeypatch, {
        8: lambda loop: Pick("refine", (loop.gate.best_id,)),
        9: lambda loop: Pick("crossover", tuple(c.id for c in loop.islands[0].board.candidates
                                                if c.mode == "fresh"))})
    client = Team(ALPHA, BETA, "ALPHA only.", "ALPHA, then BETA.")
    report = _run(tmp_path, client, max_evaluations=5)
    root = tmp_path / "run"
    assert [k[:2] for k in _keys(client)][-3:] == [("review", 7), ("build", 8), ("build", 9)]
    seed = _decisions(root)[1]["candidate"]
    alpha, beta = _task(root, 4)["child"], _task(root, 6)["child"]

    refine = _call(client, "build", 8)
    assert refine["files"]["instruction.txt"] == ALPHA and not any(
        name.startswith(workdir.OTHER) for name in refine["files"])
    assert refine["prompt"].startswith("TASK: BUILD (refine)")
    assert f"They hold the parent candidate {alpha}'s values (train score 0.5)." in refine["prompt"]
    assert f"The latest review of the parent:\nr1 of {alpha}" in refine["prompt"]
    crossover = _call(client, "build", 9)
    assert crossover["files"]["instruction.txt"] == ALPHA
    assert crossover["files"][f"{workdir.OTHER}/instruction.txt"] == BETA
    assert crossover["prompt"].startswith("TASK: BUILD (crossover)")
    assert (f"They hold parent A, candidate {alpha} (train score 0.5). Parent B, candidate "
            f"{beta} (train score 0.5), is in `{workdir.OTHER}/`") in crossover["prompt"]
    assert "Parent B's results on the training items" in crossover["prompt"]

    judged = {task: _task(root, task) for task in (8, 9)}
    assert [(d["step_type"], d["mode"], d["parents"], d["strategy"]) for d in judged.values()] == [
        ("judged", "refine", [alpha], None), ("judged", "crossover", [alpha, beta], None)]
    board = _board(root)
    assert [(c["id"], c["mode"], c["parents"], c["strategy"]) for c in board["candidates"]] == [
        (seed, "seed", [], None), (alpha, "fresh", [seed], "s1"), (beta, "fresh", [seed], "s2"),
        (judged[8]["child"], "refine", [alpha], None),
        (judged[9]["child"], "crossover", [alpha, beta], None)]
    journaled = {e["id"]: e for e in _journal(root) if e.get("event") == "candidate"}
    crossed = journaled[judged[9]["child"]]
    assert (crossed["parent"], crossed["parents"]) == (alpha, [beta])
    assert "parents" not in journaled[judged[8]["child"]], "a refinement has one parent"
    assert crossed["edits"] == [*journaled[alpha]["edits"], {
        "op": "set_knob", "name": "instruction", "value": "ALPHA, then BETA."}]
    assert report["strategy_report"]["build_modes"] == {
        "fresh": [2, 1.0], "refine": [1, 0.0], "crossover": [1, 0.0]}


def test_two_changed_knobs_make_one_compound_proposal_and_one_candidate(tmp_path):
    def rules(_prompt: str, _key: tuple, folder: Path | None) -> str:
        assert folder is not None
        (folder / "alpha_rule.txt").write_text("Say ALPHA.")
        (folder / "beta_rule.txt").write_text("Say BETA.")
        return "both rules"

    client = _also(Team(), t4=rules)
    _run(tmp_path, client, mode=TwoKnobs, max_evaluations=2)
    root = tmp_path / "run"
    judged = _task(root, 4)
    assert (judged["step_type"], judged["val"], judged["accepted"]) == ("judged", 1.0, True)
    assert [(c["knob"], c["file"], c["bytes"]) for c in judged["changed"]] == [
        ("alpha_rule", "alpha_rule.txt", 10), ("beta_rule", "beta_rule.txt", 9)]
    assert judged["changed"][1]["sha256"] == hashlib.sha256(b"Say BETA.").hexdigest()
    child = next(e for e in _journal(root) if e.get("event") == "candidate"
                 and e["id"] == judged["child"])
    assert child["edits"] == [{"op": "set_knob", "name": "alpha_rule", "value": "Say ALPHA."},
                              {"op": "set_knob", "name": "beta_rule", "value": "Say BETA."}]


@pytest.mark.parametrize("value, says", [
    ("Answer {{secret}} now.", "V20 [work]: knob 'instruction' holds {{secret}}"),
    ("x" * (workdir.MAX_VALUE_BYTES + 1), "holding 262,145 bytes; a knob's value is at most"),
])
def test_a_refused_build_lands_on_the_board_with_its_reasons_and_the_next_build_sees_it(
        tmp_path, value, says):
    """A build ``Run.attempt`` refuses (or whose knob file cannot be a value) costs no
    evaluation: it goes on the board as a refusal note naming what it changed and why it
    was refused, and the next build's request shows it."""
    client = Team(value, ALPHA, BETA)
    report = _run(tmp_path, client)
    root = tmp_path / "run"
    refused = _task(root, 4)
    assert refused["step_type"] == "refused" and refused["landed"] == ["n3"]
    assert says in refused["reasons"][0]
    note = _board(root)["notes"][2]
    assert (note["id"], note["kind"], note["author"]) == ("n3", "refusal", "builder-1")
    assert note["title"].startswith("fresh build from ") and note["title"].endswith("(task 4)")
    assert note["body"].startswith(
        "Changed instruction; why: why build 1. Refused: " if "V20" in says
        else "Changed no setting; why: why build 1. Refused: the session left `instruction.txt`")
    later = _prompt(client, "build", 5)
    assert "Builds the validator refused, the latest last (each made no candidate):\n- n3 " in later
    assert says.split(":")[0][:20] in later
    assert report["strategy_report"]["count_refused"] == 1
    assert _task(root, 5)["step_type"] == "judged", "the refused build spent no evaluation"


def test_a_session_that_changes_no_knob_file_is_a_failed_build(tmp_path):
    """A session that writes no knob file builds nothing: ``build_unchanged``, a failed
    build that lands nothing; ``IDLE_BUILDS`` of them in a row fail the run."""
    def idle(_prompt: str, _key: tuple, folder: Path | None) -> str:
        return "I looked and changed nothing."

    team = Team()
    client = Scripted(lambda p, k, f: idle(p, k, f) if k[0] == "build" else team.answer(p, k, f))
    report = _run(tmp_path, client, max_evaluations=10)
    root = tmp_path / "run"
    unchanged = _task(root, 4)
    assert (unchanged["step_type"], unchanged["landed"], unchanged["changed"]) == (
        "build_unchanged", [], [])
    assert unchanged["error"] == ("the session changed none of the knob files, so the build "
                                  "made nothing")
    assert unchanged["reply"] == "I looked and changed nothing."
    assert report["exit_ok"] is False and report["evaluations"] == 1
    assert (f"the model failed {IDLE_BUILDS} builds in a row: build_unchanged: the session "
            "changed none of the knob files") in report["error"]
    assert report["strategy_report"]["count_build_unchanged"] == IDLE_BUILDS


def test_files_a_session_writes_besides_the_knob_files_are_ignored_and_named(tmp_path):
    def busy(_prompt: str, _key: tuple, folder: Path | None) -> str:
        assert folder is not None
        (folder / "instruction.txt").write_text(ALPHA)
        (folder / "plan.md").write_text("first ALPHA, then see")
        (folder / workdir.TASK_FILE).write_text("my own task")
        return "said ALPHA"

    client = _also(Team(ALPHA, BETA), t4=busy)
    _run(tmp_path, client)
    judged = _task(tmp_path / "run", 4)
    assert judged["step_type"] == "judged" and judged["accepted"] is True
    assert judged["ignored"] == [workdir.TASK_FILE, "plan.md"]
    assert [c["knob"] for c in judged["changed"]] == ["instruction"]


def test_a_session_that_fails_or_times_out_is_a_failed_build_and_the_run_goes_on(tmp_path):
    """A session that reaches its wall is one attempt, recorded as ``build_failed`` with
    its error, its folder removed; the next build runs and the run ends as usual."""
    def late(_prompt: str, _key: tuple, folder: Path | None) -> str:
        raise model_module.DeclaredTimeout(
            f"{model_module.DECLARED_TIMEOUT_TEXT} ({BUILD_WALL_S}s) after {BUILD_WALL_S}s")

    team = Team(ALPHA, BETA)
    client = _also(team, t4=late)
    report = _run(tmp_path, client)
    root = tmp_path / "run"
    assert _keys(client).count(("build", 4, 0, 0)) == 1, "a session is attempted once"
    failed = _task(root, 4)
    assert (failed["step_type"], failed["landed"], failed["mode"]) == ("build_failed", [], "fresh")
    assert failed["error"].startswith("DeclaredTimeout: model session timed out")
    assert not Path(_call(client, "build", 4)["cwd"]).exists()
    assert _task(root, 5)["step_type"] == "judged"
    assert report["exit_ok"] is True and report["strategy_report"]["count_build_failed"] == 1


# ── failures, stops and refusals ───────────────────────────────────────────


def test_a_malformed_reply_is_asked_for_again_then_recorded_and_the_run_goes_on(tmp_path):
    """Research's first reply cannot be read: it is asked for again (read 1) and its notes
    land. Strategize's replies in task 2 cannot be read twice: the task is recorded as
    ``strategize_unreadable`` and the run goes on to the next task, and to its end."""
    team = Team(ALPHA, BETA)

    def answer(prompt: str, key: tuple, folder: Path | None) -> str:
        if key[0] == "research" and key[2] == 0 or tuple(key[:2]) == ("strategize", 2):
            return UNREADABLE
        return team.answer(prompt, key, folder)

    client = Scripted(answer)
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
    def down(_prompt: str, _key: tuple, _folder: Path | None) -> str:
        raise RuntimeError("provider down")

    client = Scripted(down)
    report = _run(tmp_path, client, max_evaluations=10)
    assert FAILED_TASKS == MOST_BETWEEN_BUILDS + 1
    tasks = list(dict.fromkeys(k[:2] for k in _keys(client)))
    assert tasks == [("research", 1), ("strategize", 2), ("strategize", 3), ("build", 4),
                     ("strategize", 5)]
    assert len(client.calls) == (FAILED_TASKS - 1) * 3 + 1, (
        "three attempts a text call, one a session, never read again")
    assert report["evaluations"] == 1, "only the seed was rolled out"
    assert report["exit_ok"] is False
    assert (f"the model failed {FAILED_TASKS} tasks in a row: strategize_failed: "
            "RuntimeError: provider down") in report["error"]
    team = report["strategy_report"]
    assert team["test_eval"] == "skipped" and "the search failed" in team["test_eval_reason"]


def test_a_model_whose_other_replies_never_read_still_builds_and_is_scored(tmp_path):
    """Every research, strategize and review reply is unreadable; the builds work (with no
    strategy open, the first refines the seed). The policy builds after at most three such
    tasks, fewer than ``FAILED_TASKS``, so the run builds, is not failed, and is scored on
    test."""
    team = Team(ALPHA, BETA)
    client = Scripted(lambda prompt, key, folder: team.answer(prompt, key, folder)
                      if key[0] == "build" else UNREADABLE)
    report = _run(tmp_path, client)
    assert [k[:2] for k in _keys(client) if k[2] == 0] == [
        ("research", 1), ("strategize", 2), ("strategize", 3), ("build", 4),
        ("strategize", 5), ("strategize", 6), ("review", 7), ("build", 8)]
    assert report["exit_ok"] is True and report["evaluations"] == 3
    team_report = report["strategy_report"]
    assert (team_report["count_accepted"], team_report["count_rejected"]) == (1, 1)
    assert team_report["test_eval"] == "done" and team_report["stopped_by"] == "evaluations"
    assert team_report["board"] == {"notes": 0, "strategies": 0, "candidates": 3, "reviews": 0}
    assert [_task(tmp_path / "run", t)["mode"] for t in (4, 8)] == ["refine", "refine"]


def test_a_model_whose_builds_always_fail_fails_the_run(tmp_path):
    """Research and strategize answer; every build session fails. The other stages' answers
    do not hide it: ``IDLE_BUILDS`` failed builds in a row fail the run."""
    team = Team()

    def answer(prompt: str, key: tuple, folder: Path | None) -> str:
        if key[0] == "build":
            raise RuntimeError("build route down")
        return team.answer(prompt, key, folder)

    report = _run(tmp_path, Scripted(answer), max_evaluations=10)
    assert report["exit_ok"] is False and report["evaluations"] == 1
    assert (f"the model failed {IDLE_BUILDS} builds in a row: build_failed: RuntimeError: "
            "build route down") in report["error"]
    team_report = report["strategy_report"]
    assert team_report["stage_tasks"] == {"research": 1, "strategize": 2, "review": 0,
                                          "build": IDLE_BUILDS}
    assert team_report["test_eval"] == "skipped"


def test_a_strategy_closes_after_the_fresh_builds_taken_though_they_failed(tmp_path):
    """A fresh build is one of its strategy's builds from when it is taken, whatever comes
    of it, as the swarm counts them (``Strategy.builds``, in ``Island._build_task``). Builds
    4 and 5 follow s1 and s2 and fail; build 6 follows s1 again and lands. s1 has had its
    two builds, though one landed: only s2 is open, so the rules strategize next to keep
    two open, shown s1 tried and s2 open with the builds each has taken, as the swarm's."""
    def down(_prompt: str, _key: tuple, _folder: Path | None) -> str:
        raise RuntimeError("build route down")

    client = _also(Team(ALPHA, BETA), t4=down, t5=down)
    _run(tmp_path, client, max_evaluations=4)
    root = tmp_path / "run"
    builds = [(d["task"], d["step_type"], d["mode"], d["strategy"]) for d in _decisions(root)
              if d.get("stage") == "build"]
    assert builds[:3] == [(4, "build_failed", "fresh", "s1"), (5, "build_failed", "fresh", "s2"),
                          (6, "judged", "fresh", "s1")]
    assert _task(root, 7)["stage"] == "strategize"
    board = _board(root)
    assert [c["id"] for c in board["candidates"] if c["strategy"] == "s1"] == [
        _task(root, 6)["child"]], "one build of s1 landed"
    assert _island(root)["strategy_builds"]["s1"] == 2
    strategize = _prompt(client, "strategize", 7)
    assert "- s1 [tried; 2 build(s), best train score 0.5] Strategy of task 2" in strategize
    assert "- s2 [open; 1 build(s), no valid candidate] Strategy of task 3" in strategize


REFUSED = "Answer {{secret}} now."


def test_refused_builds_end_the_search_and_the_other_stages_neither_count_nor_reset(tmp_path):
    """A build ``Run.attempt`` refuses costs no evaluation and is recorded with its
    reasons; the search stops after ``IDLE_BUILDS`` of them in a row, and the final
    evaluation still runs. The research and strategize tasks before them make no
    candidate either, yet do not count; two that land strategies between refused builds
    do not start the count again."""
    client = Team(*[REFUSED] * IDLE_BUILDS)
    report = _run(tmp_path / "plain", client, max_evaluations=10)
    refused = [d for d in _decisions(tmp_path / "plain" / "run") if d["step_type"] == "refused"]
    assert len(refused) == IDLE_BUILDS and all(d["reasons"] for d in refused)
    assert report["evaluations"] == 1
    team = report["strategy_report"]
    assert team["stopped_by"] == f"no new candidate in {IDLE_BUILDS} builds in a row"
    assert team["test_eval"] == "done" and team["count_refused"] == IDLE_BUILDS
    assert team["tasks"] == 3 + IDLE_BUILDS

    same = Team(*[REFUSED] * IDLE_BUILDS)

    def answer(prompt: str, key: tuple, folder: Path | None) -> str:
        return UNREADABLE if tuple(key[:2]) in (("strategize", 2), ("strategize", 3)) else (
            same.answer(prompt, key, folder))

    report = _run(tmp_path / "between", Scripted(answer), max_evaluations=10)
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
    # The second build is made again, a fresh one on s2 as before; the seed is not rolled
    # out again.
    assert _keys(resumed)[0] == ("build", 6, 0, 0)
    assert "carries out strategy s2" in resumed.calls[0]["prompt"]
    root = tmp_path / "run"
    assert _steps(root).count("seed") == 1 and report["evaluations"] == 4
    assert report["strategy_report"]["test_eval"] == "done"
    # Resumed after the search ended, it only finishes: no call, no new decision.
    again = Team()
    before = _steps(root)
    _run(tmp_path, again, resume=True, max_evaluations=4)
    assert again.calls == [] and _steps(root) == before


#: The texts the resume runs build: fresh ALPHA and BETA lines, then the bandit's own
#: choices -- a crossover at task 8, a fresh line at 9, a refinement at 12.
TEXTS = (ALPHA, BETA, "Answer ALPHA.", "ALPHA only.", "BETA, never ALPHA.", "Say ALPHA now.",
         "ALPHA!")


@pytest.mark.parametrize("stage, task", [("review", 5), ("build", 8), ("build", 12)])
def test_a_resume_mid_task_makes_the_same_next_request_and_build_as_an_uninterrupted_run(
        tmp_path, stage, task):
    """A run that dies in a task's call, resumed, makes that task with the same request
    and call key as a run that never stopped -- the board, the task counter, the per-stage
    counts and the bandit's windows come back from the journal -- so every later build is
    in the same mode from the same parents, and it ends the same."""
    whole = Team(*TEXTS)
    whole_report = _run(tmp_path / "whole", whole, max_evaluations=7)
    whole_root = tmp_path / "whole" / "run"
    keys = _keys(whole)
    assert (stage, task, 0, 0) in keys
    modes = [d["mode"] for d in _decisions(whole_root) if d.get("stage") == "build"]
    assert set(modes) == {"fresh", "refine", "crossover"}, modes

    done = sum(1 for k in keys[:keys.index((stage, task, 0, 0))] if k[0] == "build")
    with pytest.raises(_Crash):
        _run(tmp_path / "cut", _dies_at(stage, task, Team(*TEXTS)), max_evaluations=7)
    resumed = Team(*TEXTS, done=done)
    report = _run(tmp_path / "cut", resumed, resume=True, max_evaluations=7)
    cut_root = tmp_path / "cut" / "run"

    assert _keys(resumed) == keys[keys.index((stage, task, 0, 0)):]
    assert resumed.calls[0]["prompt"] == whole.calls[keys.index((stage, task, 0, 0))]["prompt"]

    def builds(root: Path) -> list[tuple]:
        return [(d["task"], d["step_type"], d["mode"], d["parents"])
                for d in _decisions(root) if d.get("stage") == "build"]

    assert builds(cut_root) == builds(whole_root)
    assert _board(cut_root) == _board(whole_root)
    assert _island(cut_root)["bandit"] == _island(whole_root)["bandit"]
    assert report["evaluations"] == whole_report["evaluations"]
    assert report["best"]["id"] == whole_report["best"]["id"]
    assert report["strategy_report"]["stage_tasks"] == whole_report["strategy_report"]["stage_tasks"]


def test_a_strategy_state_of_another_version_or_malformed_is_refused(tmp_path):
    _run(tmp_path, Team(ALPHA, BETA))
    state = _strategy_state(tmp_path / "run")
    assert state["team_state_version"] == STATE_VERSION == 6
    # The keys in the order the team has always journaled them, so its journal reads byte
    # for byte as before the engine's part moved to engine_state.
    assert list(state) == [
        "team_state_version", "base_seed", "knobs", "shape", "task", "idle", "failed",
        "failed_builds", "last_failure", "rollout_cost", "started", "opened", "searched",
        "ending", "stopped_by", "stats", "run_error", "islands", "inflight", "val_cache",
        "current_candidate_id", "current_score", "best_candidate_id", "best_score",
        "final_eval", "completed_phases", "traced_phases"]
    assert state["shape"] == {"agents": 1, "layout": "flat", "islands": 1, "policy": "rules",
                              "shares": None}
    assert state["inflight"] == [] and len(state["islands"]) == 1

    def load(data: dict[str, Any]) -> TeamLoop:
        loop = TeamLoop()
        loop.configure(model=object())
        loop.load_strategy_state(data)
        return loop

    def island(**changes: Any) -> dict[str, Any]:
        return {**state, "islands": [{**state["islands"][0], **changes}]}

    loaded = load(state)
    [only] = loaded.islands
    assert only.board.state_dict() == state["islands"][0]["board"]
    assert only.bandit.state_dict() == state["islands"][0]["bandit"] == {
        "fresh": [1.0, 0.0], "refine": [], "crossover": []}
    assert (loaded.task, only.stage_tasks) == (6, {"research": 1, "strategize": 2, "build": 2,
                                                   "review": 1})
    assert only.strategy_builds == state["islands"][0]["strategy_builds"] == {"s1": 1, "s2": 1}
    with pytest.raises(ValueError, match=r"cannot resume strategy state version 5; this code "
                                         r"reads 6 \(version 5 was written before the "
                                         r"strategies' builds taken, akashgit/refactory#7: start "
                                         r"a new run\)"):
        load({**state, "team_state_version": 5})
    with pytest.raises(ValueError, match=r"version 4 was written before the scheduler"):
        load({**state, "team_state_version": 4})
    with pytest.raises(ValueError, match=r"version 3 was written before the build sessions"):
        load({**state, "team_state_version": 3})
    with pytest.raises(ValueError, match=r"version 1 was written before the board"):
        load({**state, "team_state_version": 1})
    with pytest.raises(ValueError, match=r"team: the strategy state holds 1 island\(s\), not "
                                         r"None"):
        load({k: v for k, v in state.items() if k != "islands"})
    with pytest.raises(ValueError, match="team: the strategy state's team is its agents"):
        load({**state, "shape": {"agents": 1}})
    with pytest.raises(ValueError, match="team: the agents option is a whole number"):
        load({**state, "shape": {**state["shape"], "agents": 99}})
    with pytest.raises(ValueError, match="team: island 0: cannot resume the strategy state's "
                                         "stage_tasks"):
        load(island(stage_tasks={"brainstorm": 1}))
    with pytest.raises(ValueError, match="team: island 0: cannot resume the strategy state's "
                                         "strategy_builds"):
        load(island(strategy_builds={"s9": 1}))
    with pytest.raises(ValueError, match="team: island 0: cannot resume the bandit: bandit: "
                                         "its state"):
        load(island(bandit={"fresh": [2.0], "refine": [], "crossover": []}))
    malformed = json.loads(json.dumps(state))
    malformed["islands"][0]["board"]["candidates"][1]["score"] = 0.5
    with pytest.raises(ValueError, match=r"team: island 0: cannot resume the board: board: "
                                         r"candidates\[1\] has fields .* \(unknown \['score'\]\)"):
        load(malformed)
    ticket = {"task": 7, "stage": "build", "agent": 1, "island": 0,
              "mark": only.board.snapshot(), "current": None, "target": None,
              "mode": "fresh", "parents": ["c0"], "strategy": "s1", "best": 0.5,
              "strategy_builds": {}}
    assert load({**state, "inflight": [ticket]}).inflight[0].parents == ("c0",)
    strategize = {**ticket, "stage": "strategize", "current": "c0", "mode": None, "parents": [],
                  "strategy": None, "best": None, "strategy_builds": {"s1": 2}}
    assert load({**state, "inflight": [strategize]}).inflight[0].strategy_builds == {"s1": 2}
    with pytest.raises(ValueError, match="team: task 7 in flight: cannot resume the strategy "
                                         "state's strategy_builds"):
        load({**state, "inflight": [{**strategize, "mark": {**ticket["mark"], "strategies": 1},
                                     "strategy_builds": {"s2": 1}}]})
    with pytest.raises(ValueError, match="team: task 7 in flight is not a stage's task on an "
                                         "agent and island of this team"):
        load({**state, "inflight": [{**ticket, "agent": 2}]})
    with pytest.raises(ValueError, match="team: a task in flight is task, stage, agent"):
        load({**state, "inflight": [{**ticket, "best": "high"}]})
    with pytest.raises(ValueError, match="team: board: a mark is a count of each of"):
        load({**state, "inflight": [{**ticket, "mark": {**ticket["mark"], "notes": 99}}]})
