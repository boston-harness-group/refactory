"""A headless run's narration: one short line per phase change, from the status records
both runtimes already journal (`refactory_dsh.narration`).

The records here are written as the spine writes them (``running_nodes`` as
``{id, kind}``) and as the walker does (plain ids, a gate stop as ``refused``), so one
narrator is checked against both shapes. `test_create_runtimes` checks the lines a real
create run prints on each runtime.
"""
from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import pytest

from refactory_dsh import live, narration
from refactory_dsh.invocations import SELF_CHECK_RECORD


def _spine(status: str, *nodes: str, minute: int = 0, **extra) -> dict:
    """A status record as the spine journals it (`recordStatus`)."""
    return {"kind": "graph_state", "status": status, "nodes": list(nodes),
            "running_nodes": [{"id": node, "kind": "agent"} for node in nodes],
            "at": f"2026-11-30T10:{minute:02d}:00.000Z", **extra}


def _run(workdir: Path, mode: str = "default_pack/create", runtime: str = "spine") -> Path:
    """A run folder whose `run-config.json` names its mode and how it resumes."""
    resume = (f"refactory graph-control resume --run {workdir}" if runtime == "spine"
              else f"python -m refactory_dsh.create --resume {workdir}")
    (workdir / ".refactory").mkdir(parents=True, exist_ok=True)
    (workdir / ".refactory" / "run-config.json").write_text(json.dumps(
        {"mode": mode, "runtime": runtime, "resume_command": resume}))
    return workdir


def _walker(status: str, *nodes: str, minute: int = 0, **extra) -> dict:
    """A status record as the walker journals it (`walker._write_status`)."""
    return {"kind": "graph_state", "status": status, "running_nodes": list(nodes),
            "at": f"2026-11-30T10:{minute:02d}:00+00:00", **extra}


def _said(narrator: narration.Narrator, records: list[dict]) -> list[str]:
    lines: list[str] = []
    for record in records:
        said = narrator.feed(record)
        assert len(said) <= 1, said  # never more than one line for one record
        lines.extend(said)
    return lines


@pytest.mark.parametrize("shape", [_spine, _walker], ids=["spine", "walker"])
def test_one_line_per_phase_change_with_how_long_the_last_one_took(tmp_path, shape):
    records = [
        shape("executing", "prepare", minute=0),
        shape("executing", "survey", minute=1),
        shape("executing", "research_director", minute=2),
        shape("executing", "record_findings", minute=5),
        shape("executing", "synthesize_strategy", minute=5),
        shape("executing", "design", minute=9),
        shape("executing", "gate_design_review", minute=12),
        shape("executing", "pick_corrections", minute=14),
        shape("executing", "emit", minute=14),
        shape("executing", "materialise", minute=20),
        shape("executing", "prepare_check", minute=20),
        shape("executing", "check", "code_reviewer", minute=22),
        shape("executing", "overwatch", minute=30),
        shape("executing", "report", minute=31),
        shape("done", minute=33),
    ]
    assert _said(narration.Narrator(_run(tmp_path)), records) == [
        "refactory: started: setup",
        "refactory: setup done (1 min) · now: research",
        "refactory: research done (4 min) · now: design",
        "refactory: design done (9 min) · now: building, attempt 1",
        "refactory: building done (8 min) · now: reviews, 2 running",
        "refactory: reviews done (9 min) · now: delivery",
    ]


def test_a_self_check_send_back_says_the_attempt_and_what_it_found(tmp_path):
    narrator = narration.Narrator(_run(tmp_path))
    first = _said(narrator, [_spine("executing", "emit", minute=0),
                             _spine("executing", "materialise", minute=4),
                             _spine("executing", "prepare_check", minute=5)])
    assert first == ["refactory: started: building, attempt 1"]
    (tmp_path / SELF_CHECK_RECORD).write_text(json.dumps(
        {"attempt": 1, "outcome": "fixup", "failing_ids": ["t.py::a", "t.py::b"]}) + "\n")
    again = _said(narrator, [_spine("executing", "pick_corrections", minute=6),
                             _spine("executing", "emit", minute=6),
                             _spine("executing", "materialise", minute=8)])
    assert again == ["refactory: building, attempt 2: the self-check found 2 failing tests, fixing"]
    # A package's self-check names the stage that failed.
    (tmp_path / SELF_CHECK_RECORD).write_text(json.dumps(
        {"attempt": 1, "outcome": "fixup", "failing_ids": [], "stage": "smoke"}) + "\n")
    third = _said(narrator, [_spine("executing", "prepare_check", minute=9),
                             _spine("executing", "emit", minute=10)])
    assert third == ["refactory: building, attempt 3: the mode failed when run on the brief's "
                     "samples, fixing"]


def test_the_self_check_line_says_what_the_platform_receipt_says(tmp_path):
    """The progress line quotes the receipt (a reach, a false success, a time-out), not the
    static stage text. Mutation: going back to `STAGE_SAYS.get` loses both specifics."""
    (tmp_path / SELF_CHECK_RECORD).write_text(json.dumps(
        {"attempt": 1, "outcome": "fixup", "failing_ids": [], "stage": "platform"}) + "\n")
    (tmp_path / "platform-cases.json").write_text(json.dumps({
        "status": "reached_outside", "advisory": True,
        "findings": ["read another run's files"],
        "cases": [{"family": "crash", "status": "finding",
                   "reason": "the mode reported success on a crashing input"}]}))
    said = narration.self_check_finding(tmp_path)
    assert "reached outside its run folder" in said
    assert "reported success on a crashing input" in said
    assert said != ("the mode reported a false success on one of the platform's own "
                    "cases: its input's code crashing, an unrelated failing test, or its "
                    "own result run again")
    (tmp_path / "platform-cases.json").write_text(json.dumps({
        "status": "timed_out", "advisory": True, "timeout_s": 500,
        "sample_elapsed_s": 100.0,
        "message": ("the platform case ran past 500 s (5× the sample run's 100 s); a mode "
                    "that takes this long on a broken input is looping or hunting, not "
                    "stopping")}))
    assert "ran past 500 s" in narration.self_check_finding(tmp_path)


def test_reviews_sending_the_build_back_is_a_new_attempt(tmp_path):
    import json
    (tmp_path / "check-verdict.json").write_text(
        json.dumps({"verdict": "proceed", "reason": "all tests passed"}))
    lines = _said(narration.Narrator(_run(tmp_path)), [
        _spine("executing", "emit", minute=0),
        _spine("executing", "fork_qa", minute=5),
        _spine("executing", "check", "code_reviewer", minute=5),
        _spine("executing", "gate_check", minute=9),
        _spine("executing", "pick_corrections", minute=9),
        _spine("executing", "emit", minute=10),
    ])
    assert lines == [
        "refactory: started: building, attempt 1",
        # The fork opened alone; the line waits for the reviews to run, to say how many.
        "refactory: building done (5 min) · now: reviews, 2 running",
        "refactory: reviews done (4 min) · now: building, attempt 2 (the reviews sent it back)",
    ]


def test_input_damage_sendback_says_the_check_not_the_reviews(tmp_path):
    """When gate_check sends back because the reviews damaged the input (check-verdict
    says proceed but sendback is true), the narration says 'the check sent it back'."""
    import json
    (tmp_path / "check-verdict.json").write_text(
        json.dumps({"verdict": "proceed", "sendback": True}))
    lines = _said(narration.Narrator(_run(tmp_path)), [
        _spine("executing", "emit", minute=0),
        _spine("executing", "fork_qa", minute=5),
        _spine("executing", "check", "code_reviewer", minute=5),
        _spine("executing", "gate_check", minute=9),
        _spine("executing", "pick_corrections", minute=9),
        _spine("executing", "emit", minute=10),
    ])
    assert lines[-1].endswith("(the check sent it back)")


def test_a_check_sendback_says_the_check_not_the_reviews(tmp_path):
    """When gate_check sends back (check-verdict.json says the check failed), the
    narration says 'the check sent it back', not 'the reviews sent it back'."""
    import json
    (tmp_path / "check-verdict.json").write_text(
        json.dumps({"verdict": "reloop", "reason": "tests failed"}))
    lines = _said(narration.Narrator(_run(tmp_path)), [
        _spine("executing", "emit", minute=0),
        _spine("executing", "fork_qa", minute=5),
        _spine("executing", "check", "code_reviewer", minute=5),
        _spine("executing", "gate_check", minute=9),
        _spine("executing", "pick_corrections", minute=9),
        _spine("executing", "emit", minute=10),
    ])
    assert lines[-1].endswith("(the check sent it back)")


@pytest.mark.parametrize("record, runtime", [
    (_spine("waiting_user", "gate_strategy", minute=12), "spine"),
    (_walker("refused", "gate_strategy", minute=12, error="gate 'gate_strategy' is waiting for a person"),
     "walker"),
], ids=["spine", "walker"])
def test_a_run_waiting_at_a_gate_says_so_once_with_its_runtimes_command(tmp_path, record, runtime):
    """The spine's run is answered and continued by one `steer --resume`; the walker's main
    refuses `--resume` (`console` says to use its own), so it is answered, then continued
    with its own resume command."""
    narrator = narration.Narrator(_run(tmp_path, runtime=runtime))
    _said(narrator, [_spine("executing", "design", minute=3)])
    lines = _said(narrator, [record, record])
    steer = f"refactory steer --run {tmp_path} --verdict gate_strategy=proceed"
    command = (f"{steer} --resume" if runtime == "spine"
               else f"{steer}`, then `python -m refactory_dsh.create --resume {tmp_path}")
    assert lines == [f"refactory: design done (9 min) · Waiting for your approval. "
                     f"Read: {tmp_path}/design.md · Approve: {command}"]


def test_a_gate_that_was_due_before_it_waited_is_one_change(tmp_path):
    """The spine records the approval gate as due, then as waiting for a person: one move
    into the approval, so the second line only says it waits."""
    lines = _said(narration.Narrator(_run(tmp_path)), [
        _spine("executing", "design", minute=0),
        _spine("ready", "gate_strategy", minute=5),
        _spine("waiting_user", "gate_strategy", minute=5),
    ])
    assert lines == [
        "refactory: started: design",
        "refactory: design done (5 min) · now: approval",
        f"refactory: Waiting for your approval. "
        f"Read: {tmp_path}/design.md · Approve: "
        f"refactory steer --run {tmp_path} --verdict gate_strategy=proceed --resume",
    ]


@pytest.mark.parametrize("record", [
    _spine("failed", "emit", minute=7, error="emit: the model timed out"),
    _spine("halted", "gate_check", minute=7, error="gate_check halted the run"),
    _walker("refused", "check", minute=7, error="V7: knob x is consumed by no node"),
], ids=["failed", "halted", "refused"])
def test_a_run_that_stops_says_nothing_more_here_its_ending_speaks(tmp_path, record):
    narrator = narration.Narrator(_run(tmp_path))
    _said(narrator, [_spine("executing", "design", minute=0)])
    assert _said(narrator, [record]) == []


def test_a_built_modes_steps_narrate_as_themselves_once_and_its_loop_by_round(tmp_path):
    """A built mode is not grouped into the authoring phases, even where its steps share
    their names (`emit`, `report`): a line the first time each step starts, then one line
    each time its loop goes round, never one per step of a round."""
    lines = _said(narration.Narrator(_run(tmp_path, mode="repro_test/write_test")), [
        _walker("executing", "prepare", minute=0),
        _walker("executing", "emit", minute=1),
        _walker("executing", "judge", minute=3),
        _walker("executing", "emit", minute=4),
        _walker("executing", "judge", minute=5),
        _walker("executing", "emit", minute=6),
        _walker("executing", "judge", minute=7),
        _walker("executing", "report", minute=8),
        _walker("done", minute=9),
    ])
    assert lines == ["refactory: started: prepare", "refactory: prepare done (1 min) · now: emit",
                     "refactory: emit done (2 min) · now: judge", "refactory: round 2: back at emit",
                     "refactory: round 3: back at emit", "refactory: judge done (5 min) · now: report"]


def test_the_runs_mode_is_read_once_the_run_is_prepared(tmp_path):
    """A walker main starts narrating before it prepares its run, so the run's mode is
    read when the first record comes, not when the narrator starts."""
    narrator = narration.Narrator(tmp_path)
    _run(tmp_path)
    assert _said(narrator, [_walker("executing", "survey")]) == ["refactory: started: research"]


def test_the_opening_router_is_setup_not_a_finished_design(tmp_path):
    lines = _said(narration.Narrator(_run(tmp_path, mode="default_pack/design")), [
        _spine("executing", "prepare", minute=0),
        _spine("executing", "route_refine_design", minute=1),
        _spine("executing", "research_director", minute=2),
    ])
    assert lines == ["refactory: started: setup", "refactory: setup done (2 min) · now: research"]


@pytest.mark.parametrize(("seconds", "said"), [
    (10, "under a minute"), (240, "4 min"), (3600, "1 h"), (3900, "1 h 5 min")])
def test_elapsed_reads_as_a_person_says_it(seconds, said):
    assert narration.elapsed(seconds) == said


def test_follow_prints_what_the_run_journals_while_it_runs_and_not_its_history(tmp_path):
    """The thread reads the journal as the run writes it; records from before it started
    (a resumed run's history) are not said again."""
    _run(tmp_path)
    live.emit(tmp_path, "graph_state", status="executing", running_nodes=["old_node"])
    out = io.StringIO()
    with narration.follow(tmp_path, stream=out, interval=0.05):
        live.emit(tmp_path, "graph_state", status="executing", running_nodes=["survey"])
        deadline = time.monotonic() + 10
        while "research" not in out.getvalue() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert out.getvalue() == "refactory: started: research\n"
        live.emit(tmp_path, "graph_state", status="executing", running_nodes=["design"])
    # Leaving reads the journal once more, so the last change is said before the ending.
    assert out.getvalue().splitlines() == ["refactory: started: research",
                                           "refactory: research done (under a minute) · now: design"]
    assert "old_node" not in out.getvalue()
    assert not [thread for thread in threading.enumerate() if thread.name == "refactory-narration"]


@pytest.mark.parametrize("shape", [_spine, _walker], ids=["spine", "walker"])
def test_heartbeat_for_a_long_step_shows_phase_and_elapsed(tmp_path, shape):
    """A step running longer than HEARTBEAT_S produces a heartbeat line with the
    phase name and elapsed time; a step that ends stops it."""
    narrator = narration.Narrator(_run(tmp_path), clock=lambda: 1000.0)
    _said(narrator, [shape("executing", "focused_qa", minute=0)])
    t0 = narrator._node_since["focused_qa"]
    first = narrator.heartbeat(t0 + 70)
    assert first == ["  reviews: working — 1 min"]
    second = narrator.heartbeat(t0 + 130)
    assert second == ["  reviews: working — 2 min"]
    _said(narrator, [shape("executing", "report", minute=5)])
    t1 = narrator._node_since["report"]
    assert narrator.heartbeat(t1 + 30) == []


@pytest.mark.parametrize("shape", [_spine, _walker], ids=["spine", "walker"])
def test_no_heartbeat_for_a_short_step(tmp_path, shape):
    """A step that completes in less than HEARTBEAT_S never prints a heartbeat."""
    narrator = narration.Narrator(_run(tmp_path), clock=lambda: 1000.0)
    _said(narrator, [shape("executing", "design", minute=0)])
    t0 = narrator._node_since["design"]
    assert narrator.heartbeat(t0 + 30) == []
    _said(narrator, [shape("executing", "emit", minute=1)])
    assert "design" not in narrator._node_since


@pytest.mark.parametrize("shape", [_spine, _walker], ids=["spine", "walker"])
def test_parallel_steps_in_same_phase_get_one_heartbeat(tmp_path, shape):
    """When multiple nodes in the same phase run in parallel, one heartbeat line
    is printed for the phase, not one per node."""
    narrator = narration.Narrator(_run(tmp_path), clock=lambda: 1000.0)
    _said(narrator, [shape("executing", "check", "code_reviewer", minute=0)])
    t0 = narrator._node_since["check"]
    lines = narrator.heartbeat(t0 + 70)
    assert lines == ["  reviews: working — 1 min"]


def test_router_steps_are_invisible_in_heartbeats(tmp_path):
    """Router gates (ROUTER_MARK in the checkpoint) never produce heartbeat lines."""
    narrator = narration.Narrator(_run(tmp_path), clock=lambda: 1000.0)
    checkpoint = {"graph": {"nodes": {
        "route_design": {"_type": "GateNode", "gate_prompt": "Routes only. stuff"},
        "design": {"_type": "AgentNode"},
    }}}
    (tmp_path / ".refactory" / "spine-checkpoint.json").write_text(json.dumps(checkpoint))
    _said(narrator, [_spine("executing", "route_design", "design", minute=0)])
    t0 = narrator._node_since["design"]
    lines = narrator.heartbeat(t0 + 70)
    assert lines == ["  design: working — 1 min"]


def test_heartbeat_mutation_check_elapsed_increases(tmp_path):
    """Mutation check: the elapsed time in a heartbeat line must increase between
    successive heartbeats for the same step."""
    narrator = narration.Narrator(_run(tmp_path), clock=lambda: 1000.0)
    _said(narrator, [_spine("executing", "focused_qa", minute=0)])
    t0 = narrator._node_since["focused_qa"]
    first = narrator.heartbeat(t0 + 70)
    assert first == ["  reviews: working — 1 min"]
    second = narrator.heartbeat(t0 + 140)
    assert second == ["  reviews: working — 2 min"]


@pytest.mark.parametrize("shape", [_spine, _walker], ids=["spine", "walker"])
def test_no_heartbeat_while_waiting_at_a_gate(tmp_path, shape):
    """While a run waits at a gate, heartbeat must return nothing: the person sees
    'waiting for you', not 'working — 3 min'."""
    narrator = narration.Narrator(_run(tmp_path), clock=lambda: 1000.0)
    _said(narrator, [shape("executing", "design", minute=0)])
    t0 = narrator._node_since["design"]
    assert narrator.heartbeat(t0 + 70) == ["  design: working — 1 min"]
    _said(narrator, [shape("waiting_user", "gate_strategy", minute=5)])
    assert narrator.waiting == "gate_strategy"
    assert narrator.active == []
    assert narrator.heartbeat(t0 + 200) == []


def test_follow_calls_heartbeat(tmp_path):
    """WIRING: `follow` must call `heartbeat` on each tick — removing the call must
    fail this test."""
    _run(tmp_path)
    out = io.StringIO()
    called = []
    real_heartbeat = narration.Narrator.heartbeat

    def spy(self, now):
        called.append(now)
        return real_heartbeat(self, now)

    narration.Narrator.heartbeat = spy
    try:
        with narration.follow(tmp_path, stream=out, interval=0.05):
            deadline = time.monotonic() + 5
            while not called and time.monotonic() < deadline:
                time.sleep(0.05)
        assert called, "heartbeat was never called by follow"
    finally:
        narration.Narrator.heartbeat = real_heartbeat


def test_follow_never_fails_the_run(tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("the journal is unreadable")

    monkeypatch.setattr(narration.Narrator, "poll", broken)
    out = io.StringIO()
    with narration.follow(Path(tmp_path), stream=out, interval=0.01):
        time.sleep(0.05)
    assert out.getvalue() == ""


# ── golden tests: no node ids, no raw JSON, no "advisory:" in human output ──


def test_heartbeat_never_shows_a_node_id(tmp_path):
    """Heartbeats for authoring modes must use the phase name, not the raw node id."""
    narrator = narration.Narrator(_run(tmp_path), clock=lambda: 1000.0)
    for node in ("synthesize_strategy", "emit", "prepare_check", "overwatch", "focused_qa"):
        _said(narrator, [_spine("executing", node)])
        t0 = narrator._node_since[node]
        lines = narrator.heartbeat(t0 + 70)
        for line in lines:
            assert node not in line, f"raw node id {node!r} leaked into heartbeat: {line}"


def test_router_nodes_never_get_their_own_progress_line(tmp_path):
    """Router and repair nodes fold into their phase and are invisible in progress."""
    narrator = narration.Narrator(_run(tmp_path))
    lines = _said(narrator, [
        _spine("executing", "research_director", minute=0),
        _spine("executing", "record_findings", minute=5),
        _spine("executing", "route_perspectives", minute=5),
        _spine("executing", "route_plan", minute=5),
        _spine("executing", "route_design", minute=5),
        _spine("executing", "design", minute=6),
    ])
    for line in lines:
        assert "route_perspectives" not in line
        assert "route_plan" not in line
        assert "route_design" not in line
    assert any("design" in line and "now:" in line for line in lines)


def test_repair_strategy_folds_into_design_phase(tmp_path):
    """repair_strategy is in PHASES under 'design', so it never gets its own line."""
    narrator = narration.Narrator(_run(tmp_path))
    lines = _said(narrator, [
        _spine("executing", "emit", minute=0),
        _spine("executing", "prepare_check", minute=5),
        _spine("executing", "repair_strategy", minute=8),
        _spine("executing", "design", minute=10),
    ])
    for line in lines:
        assert "repair_strategy" not in line


def test_first_line_of_progress_is_the_outcome(tmp_path):
    """The first progress line names what started, not an internal id."""
    narrator = narration.Narrator(_run(tmp_path))
    lines = _said(narrator, [_spine("executing", "prepare", minute=0)])
    assert lines == ["refactory: started: setup"]


# ---- How the person's note at the approval was taken (`design_ops.show_corrections`) ----

SECTION = '- "count in steps of two" — ## Changes, ## Tests'
DESIGN = f"# Counter\n\n## Summary\n\nCounts.\n\n## Corrections at approval\n\n{SECTION}\n"


def _show(workdir: Path, design: str | None, facts: dict | None = None) -> dict:
    from refactory_dsh import nn
    from refactory_dsh.design_ops import show_corrections

    if design is not None:
        (workdir / "design.md").write_text(design)
    return show_corrections(nn.RunContext(workdir, facts=dict(facts or {}), knobs={}))


def _shown(workdir: Path) -> list[dict]:
    return [record for record in live.events(workdir)[0]
            if record.get("kind") == narration.CORRECTIONS_SHOWN]


def test_the_section_apply_corrections_wrote_is_recorded_once_and_printed(tmp_path):
    """After an approval with a note, the section is one journal record (the GUI lists it)
    and the narrator prints it under one heading; the same section is not shown twice."""
    _run(tmp_path)
    facts = _show(tmp_path, DESIGN)
    [record] = _shown(tmp_path)
    assert record["text"] == SECTION and record["node_id"] == "apply_corrections"
    assert "count in steps of two" in record["summary"]
    assert narration.Narrator(tmp_path).poll() == [
        "refactory: how your note at the approval was taken (design.md, ## Corrections at approval):",
        f"  {SECTION}"]
    _show(tmp_path, DESIGN, facts)  # the step again, nothing new: nothing more said
    assert len(_shown(tmp_path)) == 1
    _show(tmp_path, DESIGN + '- "start at one" — ## Changes\n', facts)  # a later note
    assert len(_shown(tmp_path)) == 2


def test_a_design_without_the_section_says_so_in_one_line(tmp_path):
    _run(tmp_path)
    _show(tmp_path, "# Counter\n\n## Summary\n\nCounts.\n")
    [line] = narration.Narrator(tmp_path).poll()
    assert line.startswith("refactory: your note at the approval was applied, but design.md has no")


def test_a_long_section_is_printed_compactly(tmp_path):
    _run(tmp_path)
    bullets = "\n".join(f"- note {n} — ## Changes" for n in range(20))
    _show(tmp_path, f"# C\n\n## Corrections at approval\n\n{bullets}\n\n## Tests\n\n- t\n")
    lines = narration.Narrator(tmp_path).poll()
    assert len(lines) == 1 + narration.CORRECTIONS_LINES + 1
    assert lines[-1] == "  … 8 more lines in design.md"
    assert "## Tests" not in "\n".join(lines)
