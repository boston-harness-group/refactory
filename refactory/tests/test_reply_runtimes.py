"""A person's plain words to a create run, through each runtime's real entry points.

The create run of `test_create_runtimes.py` (the same scripted agents, `parity_dsh.py`),
answered at its approval gate in words instead of a verdict: "Looks good, but <a
correction>". The reply judge (`refactory_dsh.reply`, node ``read_reply``) is scripted like
any agent, and the test checks what the code did with its reading on each runtime: the
gate went on, and the correction, in the person's words, reached the design and the builder.

- spine, at the question: `refactory ceo`, the person typing their answer where the spine
  asks it (the gate bridge's ``read``);
- spine, stopped: a headless run stops at the gate; ``refactory steer --run <run>
  "<words>"`` answers it and continues the run itself;
- walker: the walker's main stops at the gate; ``refactory steer`` answers it, and the
  main's ``--resume`` goes on.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from refactory_dsh.run_state import is_alive
from test_create_runtimes import BRIEF, NAME, PYTHON, REFACTORY, SCRIPT, World, _flags, pytestmark  # noqa: F401
from tests_support import DESIGN_ANSWER

CORRECTION = "PROBE count in steps of two"
WORDS = f"Looks good, but {CORRECTION}."
JUDGE = json.dumps({"action": "approve", "corrections": [CORRECTION], "question": "",
                    "confidence": "high", "mixed": False, "understood": "approve, with a correction"})


def _world(base: Path, answers: list) -> World:
    world = World(base)
    # The correction is written into the design before the build (`apply_corrections`).
    (world.dsh / "scenario.json").write_text(json.dumps({
        **SCRIPT, "read_reply": [JUDGE], "apply_corrections": [f"{DESIGN_ANSWER}\n\nAlso: {CORRECTION}.\n"],
        # The build is scripted, so no site of the correction can be measured in it: the
        # overwatch says it is met, and what is tested is that the correction got there.
        "overwatch": [{"judge": "corrections_met"}]}))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": answers}))
    return world


def _status(world: World) -> str:
    return json.loads((world.run / ".refactory/spine-status.json").read_text()).get("status", "")


def _ceo(world: World):
    return world.call([REFACTORY, "ceo", BRIEF, "--mode", "create", "--headless", *_flags(world)])


def _steer_words(world: World) -> dict:
    done = world.call([REFACTORY, "steer", "--run", str(world.run), WORDS, "--json"])
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    return json.loads(done.stdout)


def _wait(pid: int, world: World) -> None:
    started = time.monotonic()
    while is_alive(pid):
        assert time.monotonic() - started < 600, "the resumed owner did not finish"
        time.sleep(1)
    assert _status(world) == "done", (world.run / ".refactory/spine-status.json").read_text()


def _built_with_the_correction(world: World) -> None:
    calls = world.calls()
    judged = [call for call in calls if call["node"] == "read_reply"]
    assert len(judged) == 1 and WORDS in judged[0]["prompt"]
    # The builder's design (design.md as it was when the builder started) carries it.
    [emit] = [call for call in calls if call["node"] == "emit"]
    assert CORRECTION in (emit["available_design"] or "")
    facts = json.loads((world.run / "facts.json").read_text())
    assert facts["gate_corrections"] == f"- {CORRECTION}"
    [reading] = [json.loads(line) for line in (world.run / ".refactory/replies.jsonl").read_text().splitlines()]
    assert reading["status"] == "applied" and reading["action"] == "approve"
    assert reading["echo"] == f'Understood: approve, with 1 correction ("{CORRECTION}"). Going ahead.'
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True


def test_on_the_spine_words_typed_at_the_question(tmp_path):
    world = _world(tmp_path / "spine-card", [{"text": WORDS}])
    done = _ceo(world)
    assert done.returncode == 0 and _status(world) == "done", done.stderr[-5000:]
    _built_with_the_correction(world)


def test_on_the_spine_steer_in_words_answers_a_stopped_run_and_continues_it(tmp_path):
    world = _world(tmp_path / "spine-steer", [])
    first = _ceo(world)
    assert first.returncode != 0 and _status(world) == "refused", first.stderr[-5000:]
    assert "own words" in first.stderr
    payload = _steer_words(world)
    assert payload["text"].startswith(f'Understood: approve, with 1 correction ("{CORRECTION}")')
    resumed = payload["reply"]["applied"]["resumed"]
    _wait(int(resumed["pid"]), world)
    _built_with_the_correction(world)


def test_on_the_walker_steer_in_words_answers_and_the_main_resumes(tmp_path):
    world = _world(tmp_path / "walker", [])
    first = world.call([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF, *_flags(world)])
    assert first.returncode == 2 and "gate_strategy" in first.stderr, first.stderr[-3000:]
    payload = _steer_words(world)
    command = payload["reply"]["applied"]["resume_command"]
    assert "--resume" in command and command in payload["text"]
    resumed = world.call([PYTHON, "-m", "refactory_dsh.create", "--resume", str(world.run)])
    assert resumed.returncode == 0, resumed.stderr[-5000:]
    _built_with_the_correction(world)
