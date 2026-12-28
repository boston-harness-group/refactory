"""A search killed after any event of its journal, and resumed, is the search that was
not killed: the same winner, candidates, train and val results, and as many of each.

The searches are a clean run's own (`scripts/clean_run.py` on the dry package of
`test_clean_run`): its propose search and a tuning search. The kill is a process that
ends at once (``os._exit`` in a forked child, right after the event is written), as a
SIGKILL ends it: nothing after the event runs, no handler, no clean-up.
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import test_clean_run as dry
from test_clean_run import world  # noqa: F401 - fixture

clean_run = dry.clean_run
SLICES = 8  # the kills of a search are spread over this many tests


def begun(world, root, *more):  # noqa: F811
    """Round 1 of the structure arm up to its first scoring, nothing killed: the run's
    root and its commands."""
    harness = dry.Harness()
    harness.kills = [("at the first scoring", dry.is_cmd("rescore"), "before")]
    with pytest.raises(dry.Killed):
        clean_run.main([*dry.argv(root, world, "structure", rounds=1), "--at-once", "1", *more], harness)
    return harness.log


@pytest.fixture(scope="module")
def searches(world, tmp_path_factory):  # noqa: F811
    """The searches that are killed, each with its command, its folder as it ended
    unkilled, and the root of its run: the propose search and a tuning search of a
    run on the base profile's proposer, and the propose search of a run whose proposer
    is agentic and whose first session ends without a change, and of one that also has
    the analysts on."""
    found = {}
    root = tmp_path_factory.mktemp("ref") / "R"
    log = begun(world, root)
    for kind, folder in (("propose", "round-1/propose"), ("tune", "round-1/tune/start")):
        [args] = [a for a in log if a[0] == "optimize" and str(root / folder) in a]
        found[kind] = (args, root / folder, root)
    root = tmp_path_factory.mktemp("agentic") / "R"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dry.Model, "proposer_ends", "first nothing")
        log = begun(world, root, "--proposer", "agentic")
    [args] = [a for a in log if a[0] == "optimize" and str(root / "round-1/propose") in a]
    found["sessions"] = (args, root / "round-1/propose", root)
    sessions = [e for e in clean_run.journal(root / "round-1/propose") if e["event"] == "agentic_session"]
    assert [s["outcome"] for s in sessions] == ["none", "proposal", "proposal"]
    root = tmp_path_factory.mktemp("analysed") / "R"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dry.Model, "proposer_ends", "first nothing")
        log = begun(world, root, "--proposer", "agentic", "--analysts")
    [args] = [a for a in log if a[0] == "optimize" and str(root / "round-1/propose") in a]
    found["analysed"] = (args, root / "round-1/propose", root)
    return found


#: What a search told, event by event, with the fields that do not say when or where it
#: ran. A resumed search holds each of these records, and no other.
KEPT = {"candidate": ("id", "parent"), "score": ("id", "score", "exit_ok"),
        "part_result": ("id", "part", "seed", "score"),
        "checkpoint": ("epoch", "parent", "applied", "not_applied", "val", "new_best", "best", "best_val"),
        "proposal": ("id", "epoch"), "agentic_session": ("outcome", "ended"), "epoch_end": ("epoch",),
        "analyst_findings": ("failed_items", "passed_items"),
        "final_evaluation": None, "holdout": None}
#: Of these it holds exactly as many, too: what was rolled out and scored. (A proposal
#: round the kill cut off is made again, and a record written just before the kill, whose
#: state was not yet saved, is written again: those may be there twice.)
COUNTED = ("score", "part_result", "agentic_session", "epoch_end")


def told(run: Path) -> dict[str, Any]:
    events = clean_run.journal(run)
    report = json.loads((run / "report.json").read_text())
    counts: dict[str, Any] = {}
    for name, fields in KEPT.items():
        counts[name] = collections.Counter(
            json.dumps({k: e.get(k) for k in fields} if fields else
                       {k: v for k, v in e.items() if "time" not in k and not k.endswith("_s")},
                       sort_keys=True, default=str)
            for e in events if e.get("event") == name)
        if name not in COUNTED:
            counts[name] = collections.Counter(set(counts[name]))
    bounds = [e.get("bound") for e in events if e.get("event") == "bound"]
    states = [e["state"] for e in events if e.get("event") == "strategy_state"]
    return {"events": counts, "bound": bounds[-1],
            # The analysts' calls that were paid: none twice after a stop.
            "analyst_calls": clean_run.used(run)["analyst_model_calls"],
            # How far the proposal stream got: a round made again is not a round more.
            "generation": max((e["generation"] for e in events if e.get("event") == "step"),
                              default=None),
            "report": {k: report.get(k) for k in ("exit_ok", "error", "winner", "best_score", "bound")},
            # How often the proposer was asked, and what failed. (The tuning loop counts
            # its rounds per process; the structure step counts them with its slots.)
            "proposer": {k: v for k, v in (report.get("proposer") or {}).items()
                         if k != "rounds" or report.get("bound") == "structure_complete"},
            "kept": (states[-1] if states else {}).get("kept"),
            "gate": {k: v for k, v in ((states[-1] if states else {}).get("val_gate") or {}).items()
                     if k in ("accepted", "rejected", "best_id", "best_score", "current_id")}}


def killed_after(n: int, args: list[str], env: dict[str, str], cwd: Path) -> bool:
    """Run the command in a process of its own that ends right after its ``n``-th journal
    event. ``False`` when the search ended before it got that far."""
    done = subprocess.run(
        [sys.executable, "-c", "import test_search_killed_anywhere as t; t.child()",
         json.dumps({"n": n, "args": args, "env": env, "cwd": str(cwd),
                     "proposer_ends": dry.Model.proposer_ends})],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True,
        timeout=300)
    assert done.returncode in (0, 9), f"the search failed before its event {n}: {done.stderr[-2000:]}"
    return done.returncode == 9


def child() -> None:
    """The killed process: the command of ``sys.argv[1]``, with the scripted model, ended
    by ``os._exit`` right after the journal's ``n``-th event is written."""
    import refactory_dsh.model as model_module
    from refactory_dsh.loop import Loop

    asked = json.loads(sys.argv[1])
    model_module.DshModelClient = dry.Model
    dry.Model.proposer_ends = asked["proposer_ends"]
    written, journal = [0], Loop._journal

    def counting(self, event, **payload):
        journal(self, event, **payload)
        written[0] += 1
        if written[0] == asked["n"]:
            os._exit(9)
    Loop._journal = counting
    dry.Harness().run(asked["args"], asked["env"], asked["cwd"])


@pytest.mark.parametrize("part", range(SLICES))
@pytest.mark.parametrize("kind", ["propose", "tune", "sessions", "analysed"])
def test_a_search_killed_after_any_event_resumes_to_the_same_search(searches, tmp_path, monkeypatch,
                                                                    kind, part):
    args, reference, root = searches[kind]
    if kind in ("sessions", "analysed"):
        monkeypatch.setattr(dry.Model, "proposer_ends", "first nothing")
    harness = dry.Harness()
    driver = clean_run.Driver(root, harness)  # the commands' environment, as the run sets it
    driver.s = json.loads((root / clean_run.SETTINGS).read_text())
    env, cwd = driver.env(), driver.project
    expected, total = told(reference), len(clean_run.journal(reference))
    assert total > SLICES
    differ = {}
    for n in range(1 + part, total, SLICES):
        run = tmp_path / str(n)
        mine = [str(run) if a == str(reference) else a for a in args]
        assert killed_after(n, mine, env, cwd), f"no kill at event {n} of {total}"
        last = clean_run.journal(run)[-1]["event"]
        # Resumed as the driver resumes it (`Driver.search`): one killed before its
        # first candidate starts again.
        begun = bool(clean_run.candidates(run))
        if not begun:
            os.rename(run, tmp_path / f"{n}-not-begun")
        said = ""
        try:
            harness.run([*mine, *(["--resume"] if begun else [])], env, cwd)
        except SystemExit as exc:  # a search that ends without a result says so in its report
            said = str(exc)
        assert clean_run.search_ended(run), f"killed after event {n} ({last}): it does not end: {said}"
        got = told(run)
        if got != expected:
            differ[f"{n} ({last})"] = {
                key: (got[key], expected[key]) if key != "events" else {
                    name: (dict(got["events"][name] - expected["events"][name]),
                           dict(expected["events"][name] - got["events"][name]))
                    for name in KEPT if got["events"][name] != expected["events"][name]}
                for key in got if got[key] != expected[key]}
    assert not differ, json.dumps(differ, indent=1, default=str)[:6000]


def test_the_analysts_of_a_propose_search_read_its_train_items_and_no_other(searches):
    """With `--analysts` the stage ran once before the first session of the propose
    search, for its three sessions: every train item, no val or test item in any analyst
    or merge call, and its calls are what result.json counts. Without it, none."""
    _args, run, _root = searches["analysed"]
    calls = [call for call in map(json.loads, (run / "optimizer_trace.jsonl").read_text().splitlines())
             if str(call.get("kind")).startswith("analyst_")]
    read = sorted(item for call in calls if call["kind"] in ("analyst_failure", "analyst_success")
                  for item in call["items"])
    assert read == sorted(dry.PARTS["train"])
    for call in calls:
        for part in ("val", "test"):
            for item in dry.PARTS[part]:
                assert f"Item {item}" not in call["prompt"] and f'"{item}"' not in call["prompt"], item
    (stage,) = [e for e in clean_run.journal(run) if e["event"] == "analyst_findings"]
    assert clean_run.used(run)["analyst_model_calls"] == len(calls) == stage["calls"] > 0
    assert len([e for e in clean_run.journal(run) if e["event"] == "agentic_session"]) == 3
    assert clean_run.used(searches["sessions"][1])["analyst_model_calls"] == 0
