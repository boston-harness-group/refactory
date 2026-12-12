"""A person's plain words to a create run, through each runtime's real entry points.

The create run of `test_create_runtimes.py` (the same scripted agents, `parity_dsh.py`),
answered at its approval gate in words instead of a verdict: "Looks good, but <a
correction>". The reply judge (`refactory_dsh.reply`, node ``read_reply``) is scripted like
any agent, and the test checks what the code did with its reading on each runtime: the
gate went on, and the correction, in the person's words, reached the design and the builder.

- spine, at the question: `refactory run`, the person typing their answer where the spine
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
    """The run's status; "" while a starting owner has set the last one aside."""
    try:
        return json.loads((world.run / ".refactory/spine-status.json").read_text()).get("status", "")
    except (OSError, ValueError):
        return ""


def _ceo(world: World):
    return world.call([REFACTORY, "run", BRIEF, "--mode", "create", "--headless", *_flags(world)])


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
    assert "approval" in first.stderr
    payload = _steer_words(world)
    assert f'Understood: approve, with 1 correction ("{CORRECTION}")' in payload["text"]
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


MID_RUN = "PROBE keep it in one file"
MID_RUN_JUDGE = json.dumps({"action": "correct", "corrections": [MID_RUN], "question": "",
                            "confidence": "high", "mixed": False, "understood": "a correction"})


def _mid_run_world(base: Path) -> World:
    """A run whose research takes a while, so the person speaks while it works; with the
    steering in the agents' prompts (no --omit-steering), so a later step shows it."""
    world = World(base)
    # A walked run approved up front takes the correction as one to that approval too, so
    # it is written into the design before the build (`apply_corrections`).
    script = {**SCRIPT, "read_reply": [MID_RUN_JUDGE], "overwatch": [{"judge": "corrections_met"}],
              "apply_corrections": [f"{DESIGN_ANSWER}\n\nAlso: {MID_RUN}.\n"]}
    script["research_director"] = [{"text": SCRIPT["research_director"][0], "hold_s": 6}]
    (world.dsh / "scenario.json").write_text(json.dumps(script))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": ["proceed"]}))
    return world


def _speak_while_researching(world: World, started) -> dict:
    deadline = time.monotonic() + 300
    status = world.run / ".refactory/spine-status.json"
    while True:
        assert started.poll() is None, "the run ended before the person spoke"
        assert time.monotonic() < deadline, "research never started"
        try:
            record = json.loads(status.read_text())
        except (OSError, ValueError):
            record = {}
        running = [str(node.get("id") if isinstance(node, dict) else node)
                   for node in (record.get("running_nodes") or []) + (record.get("nodes") or [])]
        if "research_director" in running:
            break
        time.sleep(0.3)
    done = world.call([REFACTORY, "steer", "--run", str(world.run), f"oh, and {MID_RUN}", "--json"])
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    return json.loads(done.stdout)


@pytest.mark.parametrize("runtime", ("walker", "spine"))
def test_words_while_the_run_works_reach_every_later_step(tmp_path, runtime):
    import subprocess

    world = _mid_run_world(tmp_path / runtime)
    flags = ["--name", NAME, "--single", "--workdir", str(world.run)]
    argv = ([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF, *flags, "--verdict", "gate_strategy=proceed"]
            if runtime == "walker" else [REFACTORY, "run", BRIEF, "--mode", "create", "--headless", *flags])
    started = subprocess.Popen(argv, env=world.env, cwd=world.project, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        said = _speak_while_researching(world, started)
        out, err = started.communicate(timeout=900)
    finally:
        if started.poll() is None:
            started.kill()
    assert started.returncode == 0, err[-5000:]
    assert said["reply"]["status"] == "applied"
    assert said["text"].endswith(f'Understood: 1 correction ("{MID_RUN}"). Every step from here works with it.')
    calls = world.calls()
    later = [call for call in calls if call["node"] in ("synthesize_strategy", "design")]
    assert later and all(MID_RUN in call["prompt"] for call in later), [c["node"] for c in later]
    research = next(call for call in calls if call["node"] == "research_director")
    assert MID_RUN not in research["prompt"]


STOP = json.dumps({"action": "stop", "corrections": [], "question": "", "confidence": "high",
                   "mixed": False, "understood": "pause"})
GO_ON = json.dumps({"action": "resume", "corrections": [], "question": "", "confidence": "high",
                    "mixed": False, "understood": "carry on"})


#: How long a build that the person's words are to stop takes when nothing stops it. The
#: words take two `refactory steer` calls to land; on a loaded machine those outlasted a
#: 60 s build, which then finished and was checked before the stop arrived. Only a stop
#: ends it sooner, so the length costs a passing test nothing.
STOPPED_BUILD_S = 600


def _pause_world(base: Path) -> World:
    """A run whose builder writes the package and then takes a while: the pause lands
    with its work in its workspace. Started again, it is told so and only reports."""
    from test_create_runtimes import FILES
    from tests_support import render

    world = World(base)
    script = {**SCRIPT, "read_reply": [STOP, GO_ON],
              "emit": [{"text": render(FILES), "hold_s": STOPPED_BUILD_S}, "Carried on: the package was already written."]}
    (world.dsh / "scenario.json").write_text(json.dumps(script))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": ["proceed"]}))
    return world


def _until(check, what: str, timeout: float = 300) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, f"{what} did not happen"
        time.sleep(0.3)


def _building(world: World) -> bool:
    return any(call["node"] == "emit" for call in world.calls()) if (world.dsh / "calls.jsonl").exists() else False


def _say(world: World, words: str) -> dict:
    done = world.call([REFACTORY, "steer", "--run", str(world.run), words, "--json"])
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    return json.loads(done.stdout)


@pytest.mark.parametrize("runtime", ("walker", "spine"))
def test_pause_stops_the_builder_keeps_its_work_and_carry_on_tells_it(tmp_path, runtime):
    import subprocess

    world = _pause_world(tmp_path / runtime)
    flags = ["--name", NAME, "--single", "--workdir", str(world.run), "--omit-steering"]
    argv = ([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF, *flags, "--verdict", "gate_strategy=proceed"]
            if runtime == "walker" else [REFACTORY, "run", BRIEF, "--mode", "create", "--headless", *flags])
    started = subprocess.Popen(argv, env=world.env, cwd=world.project, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        _until(lambda: _building(world), "the build")
        held = _say(world, "stop for now")
        assert held["reply"]["status"] == "pending"
        paused = _say(world, "yes")
        assert paused["text"].endswith('Understood: pause the run. Paused now: the steps that were running '
                                       'are stopped and their work is kept. Say "go on" to carry on.')
        started.communicate(timeout=120)
    finally:
        if started.poll() is None:
            started.kill()
    assert _status(world) == "paused", (world.run / ".refactory/spine-status.json").read_text()
    # Stopped mid-work, not failed; its work is where it left it.
    assert json.loads((world.run / ".refactory/interrupted/emit.json").read_text())["by"] == "pause"
    workspace = world.run / ".refactory/workspaces/emit/repo"
    assert (workspace / "ops.py").is_file()
    carried = _say(world, "go on")
    assert "Understood: carry on. Carrying on." in carried["text"]
    applied = carried["reply"]["applied"]
    if runtime == "spine":
        _wait(int(applied["resumed"]["pid"]), world)
    else:
        resumed = world.call([PYTHON, "-m", "refactory_dsh.create", "--resume", str(world.run)])
        assert resumed.returncode == 0, resumed.stderr[-5000:]
    builds = [call for call in world.calls() if call["node"] == "emit"]
    assert len(builds) == 2
    told = builds[1]["prompt"]
    assert "## You were interrupted" in told and "- ops.py" in told
    created = json.loads((world.run / "create.json").read_text())
    assert created["installed"] is True


SEND_BACK_READING = json.dumps({"action": "send_back", "corrections": ["PROBE count with a queue"],
                                "question": "", "confidence": "high", "mixed": False,
                                "understood": "send it back"})
DRAFT_READING = json.dumps({"action": "deliver_draft", "corrections": [], "question": "",
                            "confidence": "high", "mixed": False, "understood": "a draft"})


def _started(world: World):
    import subprocess

    flags = ["--name", NAME, "--single", "--workdir", str(world.run), "--omit-steering"]
    return subprocess.Popen([REFACTORY, "run", BRIEF, "--mode", "create", "--headless", *flags],
                            env=world.env, cwd=world.project, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _asked(world: World, node: str) -> bool:
    return (world.dsh / "calls.jsonl").exists() and any(call["node"] == node for call in world.calls())


def test_on_the_spine_a_send_back_while_building_redoes_the_design_and_builds_it(tmp_path):
    from test_create_runtimes import FILES
    from tests_support import render

    world = World(tmp_path / "spine")
    (world.dsh / "scenario.json").write_text(json.dumps({
        **SCRIPT, "read_reply": [SEND_BACK_READING],
        "emit": [{"text": render(FILES), "hold_s": STOPPED_BUILD_S}, render(FILES)],
        "classify_reloop": ['{"scope": "document", "reason": "the counting"}'],
        "design": [SCRIPT["design"][0], SCRIPT["design"][0]],
        # The send-back's words are the person's correction: the scripted build cannot be
        # measured against them, so the overwatch says they are met.
        "overwatch": [{"judge": "corrections_met"}],
    }))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": ["proceed", "proceed"]}))
    started = _started(world)
    try:
        _until(lambda: _asked(world, "emit"), "the build")
        assert _say(world, "No, redo the design: PROBE count with a queue")["reply"]["status"] == "pending"
        done = _say(world, "yes")
        started.communicate(timeout=120)
    finally:
        if started.poll() is None:
            started.kill()
    assert ('Understood: send it back ("PROBE count with a queue"). '
            "The run stopped; the design is being redone.") in done["text"]
    _settled(world, "done")
    calls = world.calls()
    [classify] = [call for call in calls if call["node"] == "classify_reloop"]
    assert "PROBE count with a queue" in classify["prompt"]
    assert [call["node"] for call in calls].count("design") == 2
    # One build stopped by the send-back and one of the redone design; any more is a
    # build sent back for a fix, shown here with what it was asked to fix.
    builds = [call["prompt"] for call in calls if call["node"] == "emit"]
    assert len(builds) == 2, ([call["node"] for call in calls],
                              [prompt.partition("## What to fix")[2][:1500] for prompt in builds[2:]])
    assert json.loads((world.run / "create.json").read_text())["installed"] is True
    ledger = (world.run / "intent-ledger.md").read_text()
    assert "verdict: reloop" in ledger and "consumed: used" in ledger.split("verdict: reloop", 1)[1][:200]


def test_on_the_spine_a_draft_while_judging_keeps_the_checked_package(tmp_path):
    world = World(tmp_path / "spine")
    (world.dsh / "scenario.json").write_text(json.dumps({
        **SCRIPT, "read_reply": [DRAFT_READING],
        "overwatch": [{"judge": "correction_overwatch", "hold_s": 60}],
    }))
    (world.dsh / "owner-script.json").write_text(json.dumps({"answers": ["proceed"]}))
    started = _started(world)
    try:
        _until(lambda: _asked(world, "overwatch"), "the overwatch")
        assert _say(world, "just give me what you have")["reply"]["status"] == "pending"
        done = _say(world, "yes")
        started.communicate(timeout=120)
    finally:
        if started.poll() is None:
            started.kill()
    assert "Understood: deliver what exists now as a draft." in done["text"]
    _settled(world, "done")
    created = json.loads((world.run / "create.json").read_text())
    assert created["draft"] is True and created["installed"] is False
    assert created["draft_reason"].startswith("the person asked for what exists now")
    assert not (world.project / ".factory" / "packages" / NAME).exists()


def _settled(world: World, status: str) -> None:
    """Until the run's owner has gone and the run ended as ``status``."""
    from refactory_dsh.run_state import owner_pid

    def ended() -> bool:
        pid = owner_pid(world.run)
        return _status(world) in ("done", "halted", "failed") and (pid is None or not is_alive(pid))

    _until(ended, "the reopened run's end", timeout=600)
    assert _status(world) == status, (world.run / ".refactory/spine-status.json").read_text()
