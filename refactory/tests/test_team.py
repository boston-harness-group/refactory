"""The team strategy's skeleton (``refactory_packages/team``).

``team`` is found by package discovery and selected by name; its planned options are
accepted (and change nothing yet) and any other is refused. End to end, through
``refactory optimize`` on the walker with a scripted model: each round's build call
becomes a ``set_knob`` proposal, the validation gate decides, and the final evaluation
scores the seed and the best on test. The board records the seed and every judged child,
feeds each build its candidates' train scores and rationales (never a val score), and is
journaled, so a resumed run makes the same next build request. The toy mode is GEPA's
planted task (``tests/gepa_ops.py``): an instruction that says ALPHA passes the A items,
one that says BETA the B items. Each test fails when the behaviour it names is reverted.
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

from refactory_packages.team.loop import IDLE_ROUNDS, STATE_VERSION, TRACE, TeamLoop
from test_gepa import MODE_ID, FakeClient, OneKnob, _patch_mode

ALPHA, BETA = "Always answer ALPHA.", "Say BETA."


@pytest.fixture(autouse=True)
def _no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("refactory_dsh.strategy_trace._sleep", lambda _s: None)


def _writes(*texts: str) -> FakeClient:
    """A build model that writes ``texts`` in turn, one per round, keyed by the round, with
    the rationale ``why round <n>``."""
    return FakeClient(lambda _prompt, key: json.dumps(
        {"value": texts[key[1] - 1], "rationale": f"why round {key[1]}"}))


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
    plain, optioned = _writes(ALPHA, BETA), _writes(ALPHA, BETA)
    _run(tmp_path / "plain", plain)
    options = {"agents": 4, "layout": "ring", "stages": "build", "knobs": "instruction"}
    report = _run(tmp_path / "optioned", optioned, options=options)
    assert report["strategy_report"]["options"] == options
    assert _decisions(tmp_path / "optioned" / "run")[0]["options"] == options
    assert [c["prompt"] for c in optioned.calls] == [c["prompt"] for c in plain.calls]
    assert _steps(tmp_path / "optioned" / "run") == _steps(tmp_path / "plain" / "run")


# ── end to end, as a person runs it ────────────────────────────────────────


def _cli(tmp_path: Path, client: Any, monkeypatch: pytest.MonkeyPatch, *extra: str
         ) -> tuple[int, str, str]:
    """``refactory optimize <toy>/<mode> --strategy team`` on the walker, in-process, with
    ``client`` as the model; the parts manifest comes from a profile, as only a profile
    sets one."""

    class ScriptedRoute:
        def __new__(cls, **_kwargs: Any) -> Any:
            return client

    monkeypatch.setattr(model_module, "DshModelClient", ScriptedRoute)
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    profiles.save(project, "parts", {"settings": {"parts_manifest": str(_parts(tmp_path)),
                                                  "holdout": 0.0}})
    out, err = io.StringIO(), io.StringIO()
    with _patch_mode(OneKnob), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["optimize", MODE_ID, "--strategy", "team", "--evaluator", "walker",
                         "--optimizer", "random", "--max-evaluations", "3", "--seed", "1",
                         "--project", str(project), "--profile", "parts",
                         "--runs-root", str(tmp_path / "run"), *extra])
    return code, out.getvalue(), err.getvalue()


def test_optimize_with_strategy_team_gates_each_build_then_scores_on_test(tmp_path, monkeypatch):
    """Round 1 writes ALPHA (val 0 -> 0.5, accepted); round 2 writes BETA (0.5, not a strict
    improvement, rejected); the evaluation budget ends the search; the final evaluation
    scores the seed and the best on test."""
    client = _writes(ALPHA, BETA)
    code, out, err = _cli(tmp_path, client, monkeypatch, "--strategy-option", "agents=4")
    assert code == 0, err
    root = tmp_path / "run"
    config = json.loads((root / "config.json").read_text())
    assert (config["strategy"], config["strategy_options"]) == ("team", {"agents": 4})
    assert {k: config["package_sources"]["strategy"][k] for k in ("name", "package")} == {
        "name": "team", "package": "team"}

    # One build call a round, keyed by the round; the second edits the accepted child.
    assert [c["call_key"] for c in client.calls] == [("build", 1, 0, 0), ("build", 2, 0, 0)]
    assert "Solve the item." in client.calls[0]["prompt"]
    assert ALPHA in client.calls[1]["prompt"] and "Solve the item." not in client.calls[1]["prompt"]

    decisions = _decisions(root)
    assert [d["step_type"] for d in decisions] == [
        "start", "seed", "judged", "judged", "stop",
        "final_selection_eval", "test_eval", "test_eval", "test_eval"]
    seed, first, second, stop = decisions[1:5]
    assert (seed["val"], first["val"], first["accepted"], first["best"]) == (0.0, 0.5, True, True)
    assert (second["val"], second["incumbent"], second["accepted"]) == (0.5, 0.5, False)
    assert second["parent"] == first["child"] != seed["candidate"]
    assert stop["reason"] == "evaluations"
    assert [d.get("action") for d in decisions[5:]] == [
        "reused", "baseline_test", "best_test", "final_test_reused"]

    report = json.loads((root / "report.json").read_text())
    assert report["best"]["id"] == first["child"]
    team = report["strategy_report"]
    assert (team["test_eval"], team["baseline_test"], team["best_test"], team["best_test_delta"]) == (
        "done", 0.0, 0.5, 0.5)
    assert (team["count_accepted"], team["count_rejected"], team["rounds"]) == (1, 1, 2)
    assert json.loads(out)["exit_ok"] is True


def test_optimize_refuses_an_option_team_does_not_read_before_anything_runs(tmp_path, monkeypatch):
    client = _writes(ALPHA)
    code, _out, err = _cli(tmp_path, client, monkeypatch, "--strategy-option", "rounds=9")
    assert code == 2 and "the team strategy has no option rounds" in err
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


# ── resume, stops and refusals ─────────────────────────────────────────────


class _Crash(BaseException):
    """A process dying mid-round: not an error a strategy or the loop catches."""


def test_a_resumed_run_makes_the_unfinished_round_again_from_the_saved_gate(tmp_path):
    def dies_in_round_two(_prompt: str, key: tuple) -> str:
        if key[1] == 2:
            raise _Crash
        return json.dumps({"value": ALPHA})

    with pytest.raises(_Crash):
        _run(tmp_path, FakeClient(dies_in_round_two), max_evaluations=4)
    resumed = _writes(ALPHA, BETA, "Answer ALPHA, or BETA when unsure.")
    report = _run(tmp_path, resumed, resume=True, max_evaluations=4)
    # Round 2 is asked again, of the child round 1 accepted; the seed is not rolled out again.
    assert [c["call_key"][1] for c in resumed.calls] == [2, 3]
    assert ALPHA in resumed.calls[0]["prompt"]
    root = tmp_path / "run"
    assert _steps(root).count("seed") == 1 and report["evaluations"] == 4
    assert report["strategy_report"]["test_eval"] == "done"
    # Resumed after the search ended, it only finishes: no build call, no new decision.
    again = _writes()
    before = _steps(root)
    _run(tmp_path, again, resume=True, max_evaluations=4)
    assert again.calls == [] and _steps(root) == before


def test_a_model_that_never_answers_fails_the_run_without_spending_or_scoring_test(tmp_path):
    def down(_prompt: str, _key: tuple) -> str:
        raise RuntimeError("provider down")

    client = FakeClient(down)
    report = _run(tmp_path, client, max_evaluations=10)
    assert len(client.calls) == IDLE_ROUNDS * 3, "three attempts a round"
    assert report["evaluations"] == 1, "only the seed was rolled out"
    assert report["exit_ok"] is False
    assert f"every build call failed in {IDLE_ROUNDS} rounds in a row" in report["error"]
    team = report["strategy_report"]
    assert team["test_eval"] == "skipped" and "the search failed" in team["test_eval_reason"]


def test_refused_proposals_end_the_search_after_idle_rounds_and_the_seed_is_scored(tmp_path):
    """A build that rewrites the value it was shown is refused by ``Run.attempt``, costs
    no evaluation, and is recorded with its reasons; the search stops after
    ``IDLE_ROUNDS`` of them and the final evaluation still runs."""
    client = _writes(*["Solve the item."] * IDLE_ROUNDS)
    report = _run(tmp_path, client, max_evaluations=10)
    root = tmp_path / "run"
    refused = [d for d in _decisions(root) if d["step_type"] == "refused"]
    assert len(refused) == IDLE_ROUNDS and all(d["reasons"] for d in refused)
    assert report["evaluations"] == 1
    team = report["strategy_report"]
    assert team["stopped_by"] == f"no new candidate in {IDLE_ROUNDS} rounds in a row"
    assert team["test_eval"] == "done" and team["count_refused"] == IDLE_ROUNDS


def test_a_run_without_val_items_is_refused_before_any_call_or_rollout(tmp_path):
    client = _writes(ALPHA)
    with pytest.raises(ValueError, match="team: the validation gate needs val items"):
        _run(tmp_path, client, val=False)
    assert client.calls == [] and not (tmp_path / "run" / TRACE).exists()


# ── the board ──────────────────────────────────────────────────────────────


def test_the_seed_and_every_judged_child_go_on_the_board_and_feed_the_next_build(tmp_path):
    """Round 1's child (accepted) and round 2's (rejected) both go on the board, and both
    are kept by the run, which holds their train scores; the second build is shown the
    seed and the first child with their train scores and the first build's rationale."""
    client = _writes(ALPHA, BETA)
    report = _run(tmp_path, client)
    root = tmp_path / "run"
    seed, first, second = [d for d in _decisions(root) if d["step_type"] in ("seed", "judged")]
    assert (first["accepted"], second["accepted"]) == (True, False)
    board = _strategy_state(root)["board"]
    assert [(c["id"], c["author"], c["mode"], c["parents"], c["rationale"])
            for c in board["candidates"]] == [
        (seed["candidate"], "seed", "seed", [], ""),
        (first["child"], "builder-1", "refine", [seed["candidate"]], "why round 1"),
        (second["child"], "builder-1", "refine", [first["child"]], "why round 2")]
    assert "score" not in json.dumps(board), "the board holds no score; the run does"
    kept = {e["id"] for e in _journal(root) if e.get("event") == "candidate"}
    assert {seed["candidate"], first["child"], second["child"]} <= kept, "rejected, yet kept"
    assert report["strategy_report"]["board"] == {
        "notes": 0, "strategies": 0, "candidates": 3, "reviews": 0}

    before, after = (call["prompt"] for call in client.calls)
    assert f"- {seed['candidate']} (this build's parent): train 0, the seed" in before
    assert first["child"] not in before
    assert (f"- {first['child']} (this build's parent): train 0.5, refine by builder-1 from "
            f"{seed['candidate']}; why: why round 1") in after
    assert f"- {seed['candidate']}: train 0, the seed" in after


def test_the_build_request_shows_train_scores_and_never_a_val_score(tmp_path):
    """On a val part of three A items and one B item, ALPHA scores 0.75 on val and 0.5 on
    train: the gate decides on 0.75, the next build is shown 0.5 only."""
    client = _writes(ALPHA, BETA)
    _run(tmp_path, client, val_ids=["v1", "v3", "v5", "v2"])
    first = next(d for d in _decisions(tmp_path / "run") if d["step_type"] == "judged")
    assert (first["train"], first["val"], first["accepted"]) == (0.5, 0.75, True)
    prompt = client.calls[1]["prompt"]
    assert f"- {first['child']} (this build's parent): train 0.5," in prompt
    assert "0.75" not in prompt and not re.search(r"\bval(idation)?\b", prompt, re.I)


def test_a_resume_mid_run_makes_the_same_next_build_request_as_an_uninterrupted_run(tmp_path):
    """A run that dies in round 3's build call, resumed, asks round 3 with the same request
    and call key as a run that never stopped -- the board, with round 2's rejected child,
    comes back from the journal -- and ends the same."""
    texts = (ALPHA, BETA, "Answer ALPHA.")
    whole = _writes(*texts)
    whole_report = _run(tmp_path / "whole", whole, max_evaluations=4)

    def dies_in_round_three(prompt: str, key: tuple) -> str:
        if key[1] == 3:
            raise _Crash
        return _writes(*texts).policy(prompt, key)

    with pytest.raises(_Crash):
        _run(tmp_path / "cut", FakeClient(dies_in_round_three), max_evaluations=4)
    resumed = _writes(*texts)
    report = _run(tmp_path / "cut", resumed, resume=True, max_evaluations=4)

    assert [c["call_key"] for c in resumed.calls] == [("build", 3, 0, 0)]
    assert whole.calls[2]["call_key"] == ("build", 3, 0, 0)
    assert resumed.calls[0]["prompt"] == whole.calls[2]["prompt"]
    assert "why round 2" in resumed.calls[0]["prompt"], "the rejected child is on the board"
    assert _strategy_state(tmp_path / "cut" / "run")["board"] == _strategy_state(
        tmp_path / "whole" / "run")["board"]
    assert report["evaluations"] == whole_report["evaluations"] == 4
    assert report["best"]["id"] == whole_report["best"]["id"]


def test_a_strategy_state_without_a_well_formed_board_is_refused(tmp_path):
    _run(tmp_path, _writes(ALPHA, BETA))
    state = _strategy_state(tmp_path / "run")
    assert state["team_state_version"] == STATE_VERSION == 2

    def load(data: dict[str, Any]) -> TeamLoop:
        loop = TeamLoop()
        loop.configure(model=object())
        loop.load_strategy_state(data)
        return loop

    assert load(state).board.state_dict() == state["board"]
    with pytest.raises(ValueError, match=r"cannot resume strategy state version 1; this code "
                                         r"reads 2 \(version 1 was written before the board"):
        load({**state, "team_state_version": 1})
    with pytest.raises(ValueError, match="cannot resume a strategy state without its board"):
        load({k: v for k, v in state.items() if k != "board"})
    malformed = json.loads(json.dumps(state))
    malformed["board"]["candidates"][1]["score"] = 0.5
    with pytest.raises(ValueError, match=r"team: cannot resume the board: board: candidates\[1\] "
                                         r"has fields .* \(unknown \['score'\]\)"):
        load(malformed)
