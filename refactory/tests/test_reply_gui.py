"""Plain words from the panel, through the GUI's own request path, on the spine.

The panel calls the Host's ``refactoryConsole.steer(request)``; here a small driver
(``packages/refactory/refactory-console/tests/fixtures/panel-steer.mjs``) runs that same
service, built, over the real local subprocess runtime, so each request goes through the
argv the service builds, the real console, the reply reader and the run's own spine owner
(the create run of `test_create_runtimes.py`, its agents scripted by `parity_dsh.py`). What
the driver prints is the ``RefactorySteering`` the panel draws. Only the browser itself is
left out: the panel's buttons and lines over this answer are `body.client.spec.tsx`'s.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from refactory_dsh.paths import REPO_ROOT
from test_create_runtimes import BRIEF, FILES, NAME, PYTHON, REFACTORY, SCRIPT, World, pytestmark  # noqa: F401
from test_reply_runtimes import _say, _until
from tests_support import DESIGN_ANSWER, render

DRIVER = REPO_ROOT / "packages/refactory/refactory-console/tests/fixtures/panel-steer.mjs"
BUILT = REPO_ROOT / "packages/refactory/refactory-console/lib/index.js"
NODE = shutil.which("node")

pytestmark = [*pytestmark, pytest.mark.skipif(not BUILT.exists(), reason="the console service is not built")]

CORRECTION = "PROBE count in steps of two"


def reading(action: str, *corrections: str, confidence: str = "high", mixed: bool = False,
            question: str = "") -> str:
    return json.dumps({"action": action, "corrections": list(corrections), "question": question,
                       "confidence": confidence, "mixed": mixed, "understood": action})


def _world(base: Path, script: dict, answers: list) -> World:
    """A create run whose owner stays, as a driven one does: its question waits for the
    panel (``{"wait": true}``), and a pause holds it until the panel's resume. The Host
    scrubs ``DSH_*`` from what the panel's console runs, so a run it continued would start
    the installed DSH: the owner the run already has does the work instead."""
    world = World(base)
    (world.dsh / "scenario.json").write_text(json.dumps({**SCRIPT, **script}))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": answers, "hold_on_pause": True}))
    return world


def _panel(world: World, **request) -> dict:
    """One panel steer: the service's answer, as the panel receives it.

    The Host's subprocess provider scrubs every ``DSH_*`` variable but ``DSH_HOME``, so a
    run the panel continues finds DSH on the ``PATH``, as an installed Host does: the
    stand-in DSH leads it here."""
    import os

    env = {**world.env, "PATH": os.pathsep.join([str(world.dsh), world.env.get("PATH", "")])}
    done = subprocess.run([NODE, str(DRIVER), str(REPO_ROOT), json.dumps({"run": str(world.run), **request})],
                          env=env, cwd=world.project, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _ceo(world: World):
    flags = ["--name", NAME, "--single", "--workdir", str(world.run), "--omit-steering"]
    return subprocess.Popen([REFACTORY, "ceo", BRIEF, "--mode", "create", "--headless", *flags],
                            env=world.env, cwd=world.project, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _asking(world: World):
    """The run started, and asking its approval question, which waits for the panel."""
    started = _ceo(world)

    def asking() -> bool:
        try:
            status = json.loads((world.run / ".refactory/spine-status.json").read_text())
        except (OSError, ValueError):
            return False
        return status.get("status") == "waiting_user" and "gate_strategy" in (status.get("nodes") or [])

    _until(asking, "the approval question")
    return started


def _finished(started) -> None:
    out, err = started.communicate(timeout=1800)
    assert started.returncode == 0, err[-4000:]


def _installed_with(world: World, correction: str) -> None:
    facts = json.loads((world.run / "facts.json").read_text())
    assert correction in facts["gate_corrections"]
    assert json.loads((world.run / "create.json").read_text())["installed"] is True


def test_the_panel_approves_with_a_correction_and_the_run_goes_on(tmp_path):
    world = _world(tmp_path / "w", {
        "read_reply": [reading("approve", CORRECTION)],
        "apply_corrections": [f"{DESIGN_ANSWER}\n\nAlso: {CORRECTION}.\n"],
        "overwatch": [{"judge": "corrections_met"}]}, [{"wait": True}])
    started = _asking(world)
    steering = _panel(world, text=f"Looks good, but {CORRECTION}.")
    assert steering["reply"] == {"id": steering["reply"]["id"], "status": "applied", "action": "approve",
                                 "echo": f'Understood: approve, with 1 correction ("{CORRECTION}"). Going ahead.'}
    _finished(started)
    _installed_with(world, CORRECTION)


def test_the_panel_holds_a_mixed_reply_for_its_own_yes_or_no(tmp_path):
    world = _world(tmp_path / "w", {
        "read_reply": [reading("approve", confidence="medium"), reading("approve", mixed=True),
                       reading("question", question="yes")],
        "overwatch": [{"judge": "corrections_met"}]}, [{"wait": True}])
    started = _asking(world)
    first = _panel(world, text="I guess it is fine?")
    assert first["reply"]["status"] == "pending" and first["reply"]["echo"].endswith("Do that? (yes/no)")
    assert _panel(world, decline=first["reply"]["id"])["reply"]["status"] == "declined"
    held = _panel(world, text="ok, I suppose")["reply"]
    assert held["status"] == "pending"
    # Not from the terminal command, the run's chat, or the CEO: only the panel answers it.
    assert _say(world, "yes")["reply"]["id"] != held["id"]
    refused = world.call([REFACTORY, "steer", "--run", str(world.run), "--confirm", held["id"], "--json"])
    assert refused.returncode != 0 and "said in the panel" in refused.stdout + refused.stderr
    ceo = world.call([REFACTORY, "steer", "--run", str(world.run), "--channel", "ceo", "--confirm", held["id"],
                      "--json"])
    assert ceo.returncode != 0 and "Only the person" in ceo.stdout + ceo.stderr
    ceo_yes = world.call([REFACTORY, "steer", "--run", str(world.run), "--source", "ceo", "yes", "--json"])
    assert ceo_yes.returncode != 0 and "Only the person" in ceo_yes.stdout + ceo_yes.stderr
    assert "verdict:" not in (world.run / "intent-ledger.md").read_text().split("gate-visit")[-1]
    # The panel's own yes does it, and the run goes on.
    done = _panel(world, confirm=held["id"])
    assert done["reply"]["status"] == "applied" and done["reply"]["echo"].startswith("Understood: approve.")
    _finished(started)


def test_a_correction_from_the_panel_mid_build_reaches_the_builders_next_round(tmp_path):
    world = _world(tmp_path / "w", {
        "read_reply": [reading("correct", CORRECTION)],
        "emit": [{"text": render(FILES), "hold_s": 20},
                 render({**FILES, "NOTES.md": f"{CORRECTION}.\n"})],
        "apply_corrections": [f"{DESIGN_ANSWER}\n\nAlso: {CORRECTION}.\n"],
        "overwatch": [{"judge": "corrections_met"}]}, ["proceed"])
    started = _ceo(world)
    try:
        _until(lambda: (world.dsh / "calls.jsonl").exists()
               and any(call["node"] == "emit" for call in world.calls()), "the build")
        said = _panel(world, text=CORRECTION)["reply"]
        assert said["status"] == "applied"
        assert said["echo"].endswith("goes into the design before the builder's next round, and the run "
                                     "does not finish until it is built.")
        started.communicate(timeout=1800)
    finally:
        if started.poll() is None:
            started.kill()
    builds = [call for call in world.calls() if call["node"] == "emit"]
    assert len(builds) == 2 and CORRECTION in (builds[1]["available_design"] or "")
    _installed_with(world, CORRECTION)


def test_the_panel_pauses_now_and_carries_on(tmp_path):
    world = _world(tmp_path / "w", {
        "read_reply": [reading("stop"), reading("resume")],
        "emit": [{"text": render(FILES), "hold_s": 60}, "Carried on: the package was already written."]},
        ["proceed"])
    started = _ceo(world)
    try:
        _until(lambda: (world.dsh / "calls.jsonl").exists()
               and any(call["node"] == "emit" for call in world.calls()), "the build")
        held = _panel(world, text="stop for now")["reply"]
        assert held["status"] == "pending"
        paused = _panel(world, confirm=held["id"])["reply"]
        assert paused["echo"].startswith("Understood: pause the run. Paused now:")
        _until(lambda: json.loads((world.run / ".refactory/spine-status.json").read_text())["status"]
               == "paused", "the pause")
        assert _panel(world, text="go on")["reply"]["echo"] == "Understood: carry on. Carrying on."
        _finished(started)
    finally:
        if started.poll() is None:
            started.kill()
    builds = [call for call in world.calls() if call["node"] == "emit"]
    assert len(builds) == 2 and "## You were interrupted" in builds[1]["prompt"]
