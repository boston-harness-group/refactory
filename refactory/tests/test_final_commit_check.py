"""The whole package check runs on the commit that is delivered, on each runtime.

A narrow fix round (`fix_tier`) keeps the builder's own self-check to the package's
structure. That is safe only because the whole check (the structure, the mode run on the
brief's sample, the empty-input run and the cases) then runs beside the reviews on that
round's commit and stays binding. This pins that shape through each runtime's real entry
point, the walker (``python -m refactory_dsh.create``) and the spine (``refactory run
--mode create``), with the same scripted agents (`parity_dsh.py`):

1. the first build passes every check and the judge sends back one exact defect;
2. the fix round fixes it and breaks something no finding named: the mode no longer
   runs. Its self-check (structure only) passes, and the whole check beside the reviews
   catches the break in that same round, before any judge sees the build;
3. the full round after it repairs the run, and the judge sends back another exact defect;
4. that fix round is clean, the judge passes, and the package is delivered.

So the delivered commit comes straight out of a narrow round, and it carries a whole
package check of its own. A narrow round that skipped the check beside the reviews, or
ran only the gate that had failed, would deliver step 2's package unrun.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

import test_create_runtimes as runtimes
from refactory_dsh import design_ops, fix_tier
from refactory_dsh.invocations import CHECK_PREP, CHECK_VERDICT
from test_create_runtimes import BRIEF, FILES, NAME, RUNTIMES, World
from tests_support import overwatch_judgment, render

pytestmark = runtimes.pytestmark

#: What the broken fix raises when the mode runs: nothing in the structure sees it.
BROKEN = "the counter no longer finishes"


def _defect(where: str, what: str) -> dict[str, str]:
    """One exact defect, as a judge names it: a file of the attempt and what is wrong."""
    return {"source": "code_reviewer", "where": where, "what": what,
            "why": "the brief asks for a count to the target", "kind": "defect", "severity": "high"}


FIRST_DEFECT = _defect("ops.py:1", "reports the wrong word")
SECOND_DEFECT = _defect("mode.py:1", "describes the mode in the wrong words")
assert "def finish(ctx):\n" in FILES["ops.py"]
#: Round 2: the named defect fixed, and `finish` broken, which only a run of the mode shows.
BREAKS_THE_RUN = {"ops.py": FILES["ops.py"].replace(
    "def finish(ctx):\n", f"def finish(ctx):\n    raise RuntimeError({BROKEN!r})\n")
    + "\n# the wrong word, fixed\n"}
REPAIRED = {"ops.py": FILES["ops.py"] + "\n# the wrong word, fixed\n"}
DELIVERED = {"mode.py": FILES["mode.py"] + "\n# the wrong words, fixed\n"}


def _judge(text: str) -> dict[str, Any]:
    return {"text": text, "judge": "intent_audit"}


SCRIPT: dict[str, list[Any]] = {
    **runtimes.SCRIPT,
    "emit": [render(FILES), render(BREAKS_THE_RUN), render(REPAIRED), render(DELIVERED)],
    # The judge is asked after rounds 1, 3 and 4: round 2 never reaches it.
    "overwatch": [_judge(overwatch_judgment("redo", must_fix=[FIRST_DEFECT])),
                  _judge(overwatch_judgment("redo", must_fix=[SECOND_DEFECT])),
                  _judge(overwatch_judgment("pass"))],
}


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    root = tmp_path_factory.mktemp("final-commit")
    made, failures = {}, []
    for runtime in RUNTIMES:
        world = made[runtime] = World(root / runtime)
        (world.dsh / "scenario.json").write_text(json.dumps(SCRIPT))
        flags = ["--name", NAME, "--single", "--workdir", str(world.run), "--omit-steering"]
        if runtime == "walker":
            done = world.call([runtimes.PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                               *flags, "--verdict", "gate_strategy=proceed"], timeout=1800)
        else:
            done = world.call([runtimes.REFACTORY, "run", BRIEF, "--mode", "create",
                               "--headless", *flags], timeout=1800)
        if done.returncode != 0:
            log = world.base / "commands.log"
            failures.append(f"{runtime}: exit {done.returncode}\n"
                            f"{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


def _calls(world: World, node: str) -> list[dict[str, Any]]:
    return [call for call in world.calls() if call["node"] == node]


def _self_checks(world: World) -> list[dict[str, Any]]:
    return [json.loads(line) for line in
            (world.run / "self-check-record.jsonl").read_text().splitlines()]


def _facts(world: World, runtime: str) -> dict[str, Any]:
    if runtime == "walker":
        return json.loads((world.run / ".refactory/progress.json").read_text())["facts"]
    return json.loads((world.run / "facts.json").read_text())


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_the_rounds_are_two_narrow_ones_each_after_a_full_one(worlds, runtime):
    """The scenario ran as written: four builds, the second and fourth as fix rounds whose
    self-check was the structure alone."""
    world = worlds[runtime]
    builds = _calls(world, "emit")
    assert [fix_tier.FIX_MARK in build["prompt"] for build in builds] == [False, True, False, True]
    assert "reports the wrong word" in builds[1]["prompt"]
    assert "describes the mode in the wrong words" in builds[3]["prompt"]
    narrow = [design_ops.FIX_ROUND_STRUCTURE in check.get("notes", [])
              for check in _self_checks(world)]
    assert narrow == [False, True, False, True], _self_checks(world)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_fix_that_breaks_another_gate_is_caught_in_its_own_narrow_round(worlds, runtime):
    """Round 2's fix settles the named defect and stops the mode from running. Its own
    self-check passes, because a narrow round checks only the structure there; the whole
    check beside that round's reviews runs the mode, fails, and sends the build back
    before a judge is asked.

    Mutation: let a narrow round skip the check beside the reviews (or run the structure
    alone there) → the broken package reaches the judge and this fails."""
    world = worlds[runtime]
    second = _self_checks(world)[1]
    assert second["outcome"] == "pass" and second["stage"] == "pass", second
    # The whole check found it, in that round: the next build is told what the run said.
    third = _calls(world, "emit")[2]["prompt"]
    assert BROKEN in third, third[-3000:]
    # The judge was asked three times, never about round 2's build.
    judged = _calls(world, "overwatch")
    assert len(judged) == 3, [call["visit"] for call in judged]
    reviewed = _calls(world, "code_reviewer")
    assert len(reviewed) == 4, [call["visit"] for call in reviewed]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_the_commit_delivered_from_a_narrow_round_has_its_own_whole_package_check(worlds, runtime):
    """Round 4 is a fix round, and its commit is what is installed. The check on record for
    that commit is the whole package check, run on it beside the reviews: it passed, it
    stood on no self-check's run (the narrow self-check made none), and it ran the mode in
    that attempt's own window.

    Mutation: as above → the delivered commit has no run of its own, and this fails."""
    world = worlds[runtime]
    facts = _facts(world, runtime)
    # The attempt the check was prepared for is the delivered commit ...
    prepared = json.loads((world.run / CHECK_PREP).read_text())
    assert prepared["commit"] == facts["commit"], (prepared, facts["commit"])
    attempt = prepared["attempt"]
    # ... the check beside the reviews decided on that attempt, and passed ...
    decided = json.loads((world.run / CHECK_VERDICT).read_text())
    assert (decided["attempt"], decided["verdict"]) == (attempt, "proceed"), decided
    record = json.loads((world.run / "check-record.json").read_text())
    assert (record["status"], record["check_mode"]) == ("pass", "full"), record
    evidence = json.loads((world.run / "authoring-evidence.json").read_text())["validation"]
    assert (evidence["check_attempt"], evidence["status"]) == (attempt, "pass"), evidence
    # ... as the whole package check, every stage of it ...
    for stage in ("the structure is sound", "the smoke of", "the empty-input check",
                  "the adversarial cases"):
        assert stage in record["validation"], (stage, record["validation"])
    # ... which stood on no self-check's run: this attempt's self-check ran none ...
    assert not record.get("reused_from") and not evidence.get("reused_from"), record
    accept = world.run / "accept"
    assert not (accept / f"{attempt}.self.guard").exists(), sorted(p.name for p in accept.iterdir())
    # ... and ran the mode itself, in the attempt's own input window.
    assert (accept / f"{attempt}.guard" / "smoke").is_dir(), sorted(p.name for p in accept.iterdir())
    smoke = json.loads((world.run / "smoke.json").read_text())
    assert smoke["ok"] is True and smoke["status"] == "pass", smoke
    # What was checked is what was installed.
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True and created["install_result"] == "installed"
    installed = world.project / ".factory" / "packages" / NAME
    for relative, text in {**FILES, **REPAIRED, **DELIVERED}.items():
        assert (installed / relative).read_text() == text, relative
    assert BROKEN not in (installed / "ops.py").read_text()
